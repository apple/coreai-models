// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation
import Metal
import MetalPerformanceShaders
import Synchronization
import Tokenizers
import os

// MARK: - Timing

private func milliseconds(since start: ContinuousClock.Instant) -> Double {
    let duration = ContinuousClock.now - start
    let (secs, attoseconds) = duration.components
    return (Double(secs) + Double(attoseconds) / 1e18) * 1000.0
}

// MARK: - Constants

/// Maximum number of in-flight pipeline stages. Shared by the backpressure gate
/// and all buffer rotation logic to guarantee no two concurrent stages alias
/// the same memory.
private let pipelineDepth = 3
private let averageExpectedPromptSize = 256

/// MPSNDArray enforces 64-byte row-stride alignment on backing buffers.
private let minimumMPSNDArrayBufferSize = 64

// MARK: - Core AI Pipelined Engine (Public Wrapper)

/// GPU-pipelined inference engine using Core AI's encode API.
///
/// Key features:
/// - Non-blocking GPU encoding via `InferenceFunction.encode`
/// - GPU-direct token sampling (argmax/topK) via MPSGraph compute shaders
/// - Pipeline-depth-matched buffer rotation for CPU/GPU overlap
/// - Growing KV cache with pipelined expansion
/// - All tensors are owned MTLBuffers — Core AI never allocates/frees them
final class CoreAIPipelinedEngine: InferenceEngine, ConstrainedGenerationCapable, Sendable {
    typealias ConfigType = ModelConfig

    nonisolated(unsafe) var engine: EngineImpl

    /// Token history for implicit prefix caching. Marked nonisolated(unsafe) because
    /// mutations are serialized by the generation lifecycle: generate() awaits any prior
    /// Task before starting, and the forwarding `async let` only appends tokens while
    /// runCompletion holds the engine lock. No concurrent writes are possible when the
    /// cancel-and-await contract is upheld.
    nonisolated(unsafe) var history = TokenHistory()
    nonisolated(unsafe) private(set) var lastPrefixHitCount: Int = 0

    /// Earlier prompts' state by the exact tokens before it, or nil when off
    /// (``EngineOptions/prefixCacheBytes``). Serialized as ``history`` is.
    nonisolated(unsafe) var prefixTree: PrefixTree?
    /// The tree's nodes for the current history's leading full chunks, in order: what is already
    /// published, and the parent of the next chunk to publish.
    nonisolated(unsafe) var publishedKeys: [PrefixTree.Key] = []
    /// The tree's disk tier, when the options give it a directory and a budget.
    let prefixStore: PrefixCacheStore?

    private let engineInUse = Atomic<Bool>(false)
    let config: ModelConfig

    // Generation lifecycle
    private let _activeToken = Mutex<GenerationToken?>(nil)
    private let _generationTask = Mutex<Task<Void, Never>?>(nil)

    // Cached across calls
    private let constrainedSessions = ConstrainedSessionSlot()

    var isBusy: Bool { _activeToken.withLock { $0 != nil } }

    var processedTokenCount: Int { engine.processedTokenCount }

    var hasRecurrentState: Bool { engine.hasNonTruncatableStates }

    init(
        config: ModelConfig,
        preparedModel: PreparedModel,
        options: EngineOptions = EngineOptions()
    ) async throws {
        // A disk budget with nowhere to go, or no memory cache to go through, is a mistake in the options.
        if options.prefixCacheDiskBytes > 0 {
            guard options.prefixCacheBytes > 0 else {
                throw InferenceRuntimeError.invalidArgument(
                    "prefixCacheDiskBytes needs prefixCacheBytes too: chunks reach disk through the memory cache")
            }
            guard options.prefixCacheDirectory != nil else {
                throw InferenceRuntimeError.invalidArgument("prefixCacheDiskBytes needs prefixCacheDirectory")
            }
        }
        let engine = try await EngineImpl(
            config: config, preparedModel: preparedModel, options: options)
        let unsupported = engine.prefixCacheUnsupportedReason
        let geometry = engine.prefixCacheGeometry(chunkTokens: Self.prefixChunkTokens)
        self.engine = engine
        self.config = config
        if options.prefixCacheBytes > 0 {
            if let unsupported {
                CLILogger.log("prefix cache: off for this model: \(unsupported)")
            } else {
                prefixTree = PrefixTree(
                    chunkTokens: Self.prefixChunkTokens, byteBudget: options.prefixCacheBytes)
            }
        }
        if prefixTree != nil, options.prefixCacheDiskBytes > 0, let directory = options.prefixCacheDirectory {
            prefixStore = PrefixCacheStore(
                directory: directory, byteBudget: options.prefixCacheDiskBytes, geometry: geometry)
        } else {
            // The model can't use the cache at all, which the memory tier has logged.
            prefixStore = nil
        }
    }

    /// Atomically claim exclusive use of `engine`.
    ///
    /// Traps on contention. Callers must guarantee single-ownership.
    private func acquireEngine() {
        let (exchanged, _) = engineInUse.compareExchange(
            expected: false,
            desired: true,
            ordering: .acquiring
        )
        guard exchanged else {
            fatalError("Trying to acquire engine when it's already in use")
        }
    }

    /// Try to claim exclusive use of `engine` without trapping.
    ///
    /// Returns `true` if the caller now holds it (and must call `releaseEngine`), `false` if
    /// another caller holds it.
    func tryAcquireEngine() -> Bool {
        let (exchanged, _) = engineInUse.compareExchange(
            expected: false,
            desired: true,
            ordering: .acquiring
        )
        return exchanged
    }

    func releaseEngine() {
        engineInUse.store(false, ordering: .releasing)
    }

    func generate(
        with input: [TokenId],
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        if inferenceOptions.returnsLogits {
            throw InferenceRuntimeError.requestRefused(
                "CoreAI pipelined engine does not support logits (GPU-side sampling). "
                    + "Use a sequential engine for constrained generation or evaluation."
            )
        }
        if inferenceOptions.forcedContinuation != nil {
            throw InferenceRuntimeError.requestRefused(
                "CoreAI pipelined engine does not support forcedContinuation (GPU-side sampling). "
                    + "Use a sequential engine for evaluation."
            )
        }
        try Self.rejectSeedIfUnsupported(samplingConfiguration)
        try Self.rejectCPUBackend(samplingConfiguration)

        // Serialize: if a prior generation is still winding down (GPU drain),
        // cancel it and wait for the engine slot to be released.
        if let priorTask = _generationTask.withLock({ $0 }) {
            _activeToken.withLock { $0?.cancel() }
            await priorTask.value
        }

        let maxTokens = inferenceOptions.maxTokens
        let stopReasonStore = StopReasonStore()
        let (base, outputContinuation) =
            AsyncThrowingStream<InferenceOutput, any Error>.makeStream()

        let token = GenerationToken()
        _activeToken.withLock { $0 = token }

        let task = Task {
            self.acquireEngine()
            defer {
                self.releaseEngine()
                // Only clear if this generation still owns both slots
                if self._activeToken.withLock({ $0 === token }) {
                    self._activeToken.withLock { $0 = nil }
                    self._generationTask.withLock { $0 = nil }
                }
            }
            var resumeAt: Int?
            do {
                let (tokenStream, tokenContinuation) =
                    AsyncThrowingStream<InferenceEngine.TokenId, any Error>.makeStream()

                outputContinuation.onTermination = { @Sendable _ in
                    tokenContinuation.finish()
                }

                // Whatever this request discards, the prefix cache keeps.
                await self.publishHistory()

                // Implicit prefix caching: resolve input against KV-valid history.
                let resolved = Self.resolvePrefix(
                    input: input,
                    history: &self.history,
                    processedTokenCount: self.engine.processedTokenCount,
                    hasNonTruncatableStates: self.engine.hasNonTruncatableStates,
                    ringCapacity: self.engine.slidingRingCapacity
                )
                // resolvePrefix trimmed the history to the resume cursor.
                self.forgetPublished(beyond: self.history.count)
                self.lastPrefixHitCount = resolved.prefixHitCount

                if let resetTo = resolved.resetTo {
                    if resetTo == 0 {
                        await self.engine.resetWhenIdle()
                    } else {
                        await self.engine.computeStream.currentWorkCompleted()
                        self.engine.processedTokenCount = resetTo
                        self.engine.step = resetTo
                    }
                }

                var newTokens = resolved.newTokens

                // A longer prefix in the cache beats what the history kept.
                if let restored = await self.restoreLongestPrefix(
                    of: input, keeping: input.count - newTokens.count)
                {
                    newTokens = Array(input[restored...])
                    self.lastPrefixHitCount = restored
                }

                self.planSnapshots(for: input)

                async let forwarding: Void = {
                    do {
                        for try await token in tokenStream {
                            self.history.append(token)
                            let result = outputContinuation.yield(InferenceOutput(tokenId: token))
                            if case .terminated = result {
                                tokenContinuation.finish()
                                break
                            }
                        }
                    } catch {
                        outputContinuation.finish(throwing: error)
                    }
                }()

                // Where this request found the engine, so a failure before it ran anything costs no reuse.
                resumeAt = self.engine.processedTokenCount

                // Track prefill tokens BEFORE runCompletion — the forwarding loop
                // concurrently appends generated tokens, so prefill must come first.
                if !newTokens.isEmpty {
                    self.history.append(contentsOf: newTokens[...])
                }

                try await self.engine.runCompletion(
                    prompt: newTokens,
                    sampler: samplingConfiguration,
                    maxTokens: maxTokens,
                    yieldingTo: tokenContinuation
                )

                tokenContinuation.finish()
                await forwarding
                stopReasonStore.setIfUnset(.maxTokens)
                outputContinuation.finish()
                // With the reply out, so the client doesn't wait: a server stopped before its next
                // request still keeps this one on disk.
                await self.publishHistory()
            } catch is CancellationError {
                stopReasonStore.set(.cancelled)
                outputContinuation.finish()
                await self.publishHistory()
            } catch {
                if let resumeAt, self.engine.processedTokenCount == resumeAt {
                    // Refused before any step ran, such as a prompt past the context: what the engine
                    // held before this request is still good.
                    self.history.truncate(to: resumeAt)
                    self.forgetPublished(beyond: resumeAt)
                } else {
                    // A step that failed on the GPU still counts its tokens, so the cache may not hold
                    // what the history says: start over rather than reuse or publish any of it. (A step
                    // refused before its encode, e.g. cancelled at the gate, counts nothing.)
                    await self.engine.resetWhenIdle()
                    self.history.clear()
                    self.forgetPublished(beyond: 0)
                }
                stopReasonStore.set(.error)
                outputContinuation.finish(throwing: error)
            }
        }
        _generationTask.withLock { $0 = task }
        return GenerationSequence(base: base, stopReasonStore: stopReasonStore)
    }

    // MARK: - Constrained Generation (GPU bitmask path)

    /// Generate tokens with grammar-constrained sampling on GPU.
    ///
    /// Unlike `generate()`, this method applies an xgrammar bitmask inside the GPU sampler
    /// each step, enabling constrained decoding without falling back to the sequential engine.
    ///
    /// The loop is semi-pipelined: inference overlaps with bitmask computation, but sampling
    /// waits per token (grammar state is inherently sequential).
    func generateConstrained(
        with input: [TokenId],
        samplingConfiguration: SamplingConfiguration,
        maxTokens: Int,
        session: ConstrainedSessionHandle
    ) async throws -> InferenceTokenSequence {
        try Self.rejectSeedIfUnsupported(samplingConfiguration)
        try Self.rejectCPUBackend(samplingConfiguration)
        // As in `generate`: a prior generation still winding down (its caller stopped reading) is
        // cancelled and waited for, so it is not mistaken for one still in use.
        if let priorTask = _generationTask.withLock({ $0 }) {
            _activeToken.withLock { $0?.cancel() }
            await priorTask.value
        }
        if _generationTask.withLock({ $0 }) != nil || engineInUse.load(ordering: .acquiring) {
            throw InferenceRuntimeError.invalidState(
                "generateConstrained called while a prior generation is still in flight — caller must drain first"
            )
        }

        let (stream, continuation) = AsyncThrowingStream<TokenId, Error>.makeStream()
        let stopReasonStore = StopReasonStore()

        let session = session
        let isCancelled = Atomic<Bool>(false)
        continuation.onTermination = { _ in
            isCancelled.store(true, ordering: .relaxed)
        }

        let token = GenerationToken()
        _activeToken.withLock { $0 = token }

        let task = Task {
            self.acquireEngine()
            defer {
                self.releaseEngine()
                self.storeConstrainedSessionForReuse(session)
                if self._activeToken.withLock({ $0 === token }) {
                    self._activeToken.withLock { $0 = nil }
                    self._generationTask.withLock { $0 = nil }
                }
            }
            await self.publishHistory()
            self.engine.reset()
            self.history.clear()
            self.forgetPublished(beyond: 0)
            do {
                try await self.engine.runConstrainedCompletion(
                    prompt: input,
                    sampler: samplingConfiguration,
                    session: session,
                    maxTokens: maxTokens,
                    isCancelled: isCancelled,
                    yieldingTo: continuation
                )
                continuation.finish()
            } catch is CancellationError {
                // Cancelled from the engine side (a later generation, or `cancel()`): say so, so the
                // reader doesn't take the early end for the grammar's.
                stopReasonStore.setIfUnset(.cancelled)
                continuation.finish()
            } catch {
                stopReasonStore.setIfUnset(.error)
                continuation.finish(throwing: error)
            }
        }
        _generationTask.withLock { $0 = task }

        return InferenceTokenSequence(stream: stream, stopReasonStore: stopReasonStore)
    }

    /// Wait for any in-flight generate() Task to return the engine.
    private func drain() {
        var attempts = 0
        while engineInUse.load(ordering: .acquiring) {
            attempts += 1
            if attempts > 5000 {
                fatalError("Engine not returned after drain() — tokenSequence Task stuck?")
            }
            Thread.sleep(forTimeInterval: 0.001)
        }
    }

    func cancel() async throws {
        let task: Task<Void, Never>? = _generationTask.withLock { task in
            task?.cancel()
            defer { task = nil }
            return task
        }
        _activeToken.withLock {
            $0?.cancel()
            $0 = nil
        }
        await task?.value
    }

    func reset(to tokenIndex: Int) async throws {
        precondition(
            tokenIndex >= 0 && tokenIndex <= processedTokenCount,
            "reset(to: \(tokenIndex)) out of range [0, \(processedTokenCount)]")
        if tokenIndex == 0 {
            // Full reset: cancel + drain + clear everything
            _activeToken.withLock {
                $0?.cancel()
                $0 = nil
            }
            _generationTask.withLock {
                $0?.cancel()
                $0 = nil
            }
            drain()
            await engine.computeStream.currentWorkCompleted()
            guard tryAcquireEngine() else { return }
            defer { releaseEngine() }
            await publishHistory()
            engine.reset()
            history.clear()
            forgetPublished(beyond: 0)
        } else {
            // Partial reset: wait for generation to finish naturally, then rewind counter.
            // Do NOT cancel — cancelling corrupts the pipeline's double-buffer state.
            // The KV cache is valid up to processedTokenCount after natural completion.
            if engine.hasNonTruncatableStates {
                throw InferenceRuntimeError.invalidState(
                    "Partial reset is not supported for hybrid models with recurrent state. "
                        + "Use reset(to: 0) and replay the prefix.")
            }
            drain()
            await engine.computeStream.currentWorkCompleted()
            guard tryAcquireEngine() else { return }
            defer { releaseEngine() }
            guard
                StateHandlerFactory.ringRewindIsSafe(
                    from: engine.processedTokenCount, to: tokenIndex,
                    ringCapacity: engine.slidingRingCapacity)
            else {
                throw InferenceRuntimeError.invalidState(
                    "Partial reset past a wrapped sliding-window ring is not supported. "
                        + "Use reset(to: 0) and replay the prefix.")
            }
            engine.processedTokenCount = tokenIndex
            engine.step = tokenIndex
            history.truncate(to: tokenIndex)
            forgetPublished(beyond: tokenIndex)
        }
    }

    func cleanup() async throws {
        let cleanupSpan = InstrumentsProfiler.beginCleanup(engine: "CoreAI-Pipelined")
        if tryAcquireEngine() {
            let stream = engine.computeStream
            releaseEngine()
            await stream.currentWorkCompleted()
        }
        cleanupSpan.end()
    }

    func validateSamplingStrategy(_ config: SamplingConfiguration) throws {
        // All sampling configurations are now supported by the GPU sampler:
        // greedy, temperature, topK, topP, and minP. A CPU sampler backend is rejected here too, so
        // callers learn before generating.
        try Self.rejectCPUBackend(config)
    }

    /// Reject a request that names a CPU sampler backend.
    ///
    /// The engine samples on the GPU, so it can't honor `.reference` or `.bnns`. Fail loudly
    /// rather than silently sampling with a different implementation.
    static func rejectCPUBackend(_ config: SamplingConfiguration) throws {
        if config.backend != .default {
            throw InferenceRuntimeError.invalidArgument(
                "The '\(config.backend.rawValue)' sampler backend is not supported on the GPU pipelined engine "
                    + "(sampling runs on-GPU). Use a sequential or static-shape engine, or the default backend."
            )
        }
    }

    /// Reject a seeded request that reaches the GPU pipelined engine.
    ///
    /// Sampling runs on-GPU with `Float.random`, so the engine cannot honor
    /// `SamplingConfiguration.seed`. Fail loudly rather than silently ignoring the seed
    /// and returning non-reproducible tokens.
    static func rejectSeedIfUnsupported(_ config: SamplingConfiguration) throws {
        if config.seed != nil {
            throw InferenceRuntimeError.requestRefused(
                "Seeded/reproducible generation is not supported on the GPU pipelined engine "
                    + "(sampling runs on-GPU and cannot honor the seed). "
                    + "Use a sequential or static-shape engine for reproducible generation."
            )
        }
    }

    /// Resolve `input` against `history` and the KV-valid `processedTokenCount`, trimming
    /// `history` to the resume cursor and returning the reset target (`nil` when continuing
    /// in place), the uncached suffix to prefill, and the prefix hit count.
    static func resolvePrefix(
        input: [TokenId],
        history: inout TokenHistory,
        processedTokenCount: Int,
        hasNonTruncatableStates: Bool,
        ringCapacity: Int? = nil
    ) -> (resetTo: Int?, newTokens: [TokenId], prefixHitCount: Int) {
        // Pipelined decode yields the final sampled token without feeding it back into the model,
        // so cap history to the KV-valid range before matching.
        history.truncate(to: processedTokenCount)
        let (commonPrefix, _) = history.resolve(input: input)
        let plan = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: commonPrefix,
            historyCount: history.count,
            processedTokenCount: processedTokenCount,
            inputCount: input.count,
            hasNonTruncatableStates: hasNonTruncatableStates,
            ringCapacity: ringCapacity
        )
        if let resetTo = plan.resetTo {
            if resetTo == 0 {
                history.clear()
            } else {
                history.truncate(to: resetTo)
            }
        }
        let resumeAt = plan.resetTo ?? processedTokenCount
        return (plan.resetTo, Array(input[resumeAt...]), plan.prefixHitCount)
    }

    func warmup(queryLength: Int, sampling: SamplingConfiguration?) async throws {
        acquireEngine()
        defer { releaseEngine() }
        try await engine.performWarmup(queryLength: queryLength, samplingConfig: sampling)
    }
}

// MARK: - Constrained Session Cache

extension CoreAIPipelinedEngine {
    /// Check out a constrained session from the cache, or create a new one.
    /// The cache slot is emptied — concurrent calls get independent sessions.
    func getOrCreateConstrainedSession(
        jsonSchema: String,
        tokenizer: any Tokenizer,
        vocabSize: Int,
        stopTokenIds: [Int32]?,
        maxWhitespaceCount: Int?
    ) throws -> ConstrainedSessionHandle {
        let key = ConstrainedSessionKey(
            schema: jsonSchema, maxWhitespaceCount: maxWhitespaceCount, stopTokenIds: stopTokenIds,
            vocabularySize: vocabSize)
        return try constrainedSessions.checkOut(key) {
            let session = try ConstrainedGenerationSession(
                jsonSchema: jsonSchema,
                tokenizer: tokenizer,
                vocabSize: vocabSize,
                stopTokenIds: stopTokenIds,
                maxWhitespaceCount: maxWhitespaceCount
            )
            return ConstrainedSessionHandle(session: session, tokenizer: tokenizer)
        }
    }

    /// Return a session box to the cache for reuse by the next call.
    func storeConstrainedSessionForReuse(_ box: ConstrainedSessionHandle) {
        constrainedSessions.checkIn(box)
    }
}

// MARK: - Pipeline Depth Gate

/// Bounds in-flight encode calls so MPSGraph's per-encode scratch
/// (sized by the graph's max shape — multiple GB on large models) can't accumulate.
///
/// Without this, the decode loop submits encodes (~220/s) faster than the
/// sampler callback drains them (~70/s); depth grows until
/// `MPSCommandBufferImageCache` fails to allocate another private MTLBuffer.
///
/// Capacity matches `pipelineDepth` — covers {logits encode + sampler commit + optional KV-cache grow};
/// deeper queues only cost memory.
///
/// Class, not actor: `release()` runs synchronously from the Metal callback —
/// an actor would force `Task { await release() }` with ordering ambiguity.
/// `internal` (not `private`) so `PipelineGateTests` can reach it.
final class PipelineGate: Sendable {
    private struct State: Sendable {
        var inFlight: Int = 0
        var waiters: [(id: UInt64, cont: CheckedContinuation<Void, any Error>)] = []
        var nextID: UInt64 = 0
    }

    private let capacity: Int
    private let state = OSAllocatedUnfairLock<State>(initialState: State())

    init(capacity: Int) {
        self.capacity = max(1, capacity)
    }

    /// Take a slot; suspend if all slots are busy.
    ///
    /// Cancellable: a task cancelled while parked throws `CancellationError`
    /// promptly instead of hanging until a slot frees, and does not consume
    /// a slot. A cancelled caller always throws, even if a slot was free.
    func acquire() async throws {
        // Check before taking a slot, so a cancelled task never consumes one.
        try Task.checkCancellation()

        // Fast path: take a slot without suspending.
        let takenImmediately = state.withLock { state -> Bool in
            guard state.inFlight < capacity else { return false }
            state.inFlight += 1
            return true
        }
        if takenImmediately { return }

        let id = state.withLock { state -> UInt64 in
            let id = state.nextID
            state.nextID &+= 1
            return id
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
                // Re-check under the lock: a slot may have opened between the
                // fast path and now, and cancellation may have landed before
                // the waiter was installed (onCancel would find nothing).
                enum Outcome { case cancelled, granted, parked }
                let outcome = state.withLock { state -> Outcome in
                    if Task.isCancelled {
                        return .cancelled
                    }
                    if state.inFlight < capacity {
                        state.inFlight += 1
                        return .granted
                    }
                    state.waiters.append((id, cont))
                    return .parked
                }
                switch outcome {
                case .cancelled:
                    cont.resume(throwing: CancellationError())
                case .granted:
                    cont.resume()
                case .parked:
                    break
                }
            }
        } onCancel: {
            cancelWaiter(id: id)
        }

        // Granted a slot, then cancelled before resuming: hand the slot
        // back rather than encoding a step for a cancelled generation.
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(id: UInt64) {
        let waiter = state.withLock { state -> CheckedContinuation<Void, any Error>? in
            guard let index = state.waiters.firstIndex(where: { $0.id == id }) else {
                return nil
            }
            return state.waiters.remove(at: index).cont
        }
        waiter?.resume(throwing: CancellationError())
    }

    /// Give back a slot. Called from the sampler's GPU-completion callback on a
    /// Metal callback thread; resumes any pending waiter (slot transferred
    /// directly without decrementing `inFlight`) or decrements the count.
    ///
    /// The waiter is resumed *outside* the lock so a rescheduled task can't
    /// re-enter `acquire` while we still hold it.
    func release() {
        let waiter = state.withLock { state -> CheckedContinuation<Void, any Error>? in
            if !state.waiters.isEmpty {
                // Slot transferred to the woken waiter — inFlight count unchanged.
                return state.waiters.removeFirst().cont
            }
            state.inFlight -= 1
            return nil
        }
        waiter?.resume()
    }

    // Test-only introspection. Kept as underscored names to discourage
    // production use; exercised by PipelineGateTests.

    var _inFlightForTesting: Int {
        state.withLock { $0.inFlight }
    }

    var _waitersForTesting: Int {
        state.withLock { $0.waiters.count }
    }

    var _capacityForTesting: Int { capacity }
}

// MARK: - Engine Implementation

struct EngineImpl: ~Copyable {
    var vocabSize: Int { config.vocabSize }

    static let maxJumpForwardTokens = 64

    let config: ModelConfig
    let options: EngineOptions
    let function: InferenceFunction
    let pipelineQueue: MTLCommandQueue
    let gpuErrors: GPUErrorHolder
    let computeStream: ComputeStream
    let device: MTLDevice

    // Prefill chunks run here when the asset has this graph. It produces no logits, so
    // the last prompt token still goes through `function` to seed sampling.
    let prefillFunction: InferenceFunction?
    /// Chunk width used when a prefill graph is present, and the widest query warmup runs
    /// on it: `config.prefillChunkSize` capped at the context. `chunkThreshold` and
    /// `prefillChunkSize` apply only to the fallback path through `function`.
    let prefillMaxQueryLength: Int

    // Descriptor metadata
    let inputIdsName: String
    let positionIdsName: String
    let keyCacheName: String
    let valueCacheName: String
    let logitsOutputName: String
    let keyCacheScalarType: NDArray.ScalarType
    let valueCacheScalarType: NDArray.ScalarType

    // Descriptor layout
    let inputLayout: InputLayout

    /// The `ngram_ids` input's buffers and decode kernel, for a graph that takes it.
    let ngram: NgramPipelinedInputs?

    // Base descriptors for shape resolution (preferredStrides, not contiguous)
    let inputIdsBaseDesc: NDArrayDescriptor
    let positionIdsBaseDesc: NDArrayDescriptor
    let logitsBaseDesc: NDArrayDescriptor

    // Owned MTLBuffers
    var inputTokensBuffer: MTLBuffer
    var cachePositionBuffers: [MTLBuffer]
    var decodeOutputBuffers: [MTLBuffer]
    /// Where a decode step's logits land, rotating by `pipelineDepth` (`RotatingLogitsBuffers.swift`).
    var decodeLogitsBuffers: RotatingLogitsBuffers

    // KV cache — reuses CoreAIKVCache protocol from KVCache+CoreAI.swift
    var kvCache: any CoreAIKVCache

    // Linear attention state bindings for hybrid models (nil for pure transformer models).
    // States 0/1 are KV cache; additional states handled by handler.
    var additionalStates: FixedMTLBufferState?
    var hasNonTruncatableStates: Bool
    /// Whether KV pairs beyond the first live in ``additionalStates``, at full size.
    let hasExtraGrowingStates: Bool
    /// Whether a sliding-window state, other than a ring the KV cache keeps, lives in
    /// ``additionalStates``.
    let hasSlidingStates: Bool

    // Slots in the sliding ring, if any. Guards write-first `main` steps, and prefill chunks
    // break at ring boundaries.
    let slidingRingCapacity: Int?

    // Logits — reuses GrowingLogitsBuffer from TensorStorage+CoreAI.swift
    var logits: GrowingLogitsBuffer

    // GPU sampler — reuses MPSGraphSampler from MPSGraphSamplers.swift
    var cachedSampler: (any MPSGraphSampler)?
    var cachedSamplerConfig: SamplingConfiguration?
    var penaltyState: RepetitionPenaltyGPUState?
    var additivePenaltyState: AdditivePenaltyGPUState?
    // No step using `penaltyState` is in flight; set by the end-of-generation sentinel and reset().
    var penaltyStateIdle = true

    // State
    var processedTokenCount: Int = 0
    var step: Int = 0

    /// Where prefill should stop to snapshot the recurrent state, absolute positions in order.
    /// Set before a prompt runs, for the prefix cache.
    var snapshotPositions: [Int] = []
    /// The recurrent states prefill saved at ``snapshotPositions``, in order.
    var capturedSnapshots: [PendingSnapshot] = []

    // Backpressure gate — see PipelineGate doc-comment for the failure mode it prevents.
    // Capacity matches pipeline depth: {encode logits + sampler commit + optional KV-cache grow} in flight.
    let inFlightGate = PipelineGate(capacity: pipelineDepth)

    // MARK: - Init

    init(
        config: ModelConfig,
        preparedModel: PreparedModel,
        options: EngineOptions = EngineOptions()
    ) async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw InferenceRuntimeError.genericError("Failed to create Metal device")
        }

        let model = preparedModel.model

        // Get function descriptor
        guard let descriptor = model.functionDescriptor(for: config.function) else {
            throw InferenceRuntimeError.genericError(
                "Cannot find function '\(config.function)' in model")
        }

        // Validate: 2 inputs (3 with `ngram_ids`), 1+ output, 2+ states (KV pair + any persistent states)
        let ngramInput = try NgramHasher.resolve(descriptor: descriptor, config: config.ngramHash)
        guard descriptor.inputNames.count == (ngramInput == nil ? 2 : 3) else {
            throw InferenceRuntimeError.invalidInputType(
                "Expected 2 inputs (3 with ngram_ids), got \(descriptor.inputNames.count): \(descriptor.inputNames)")
        }
        guard descriptor.outputNames.count >= 1 else {
            throw InferenceRuntimeError.invalidOutputType(
                "Expected at least 1 output, got \(descriptor.outputNames.count)")
        }
        guard descriptor.stateNames.count >= 2 else {
            throw InferenceRuntimeError.invalidOutputType(
                "Expected at least 2 states, got \(descriptor.stateNames.count): \(descriptor.stateNames)"
            )
        }

        // Classify states using the shared factory logic
        let classified = StateHandlerFactory.classifyStates(
            descriptor: descriptor, stateKinds: config.states, verbose: descriptor.stateNames.count > 2)
        try StateHandlerFactory.validateKinds(classified, descriptor: descriptor)

        // Find the growing KV pair (first two states with .kvCache kind)
        let growingNames = classified.filter { $0.kind == .kvCache }.map(\.name)
        guard growingNames.count >= 2 else {
            throw InferenceRuntimeError.invalidOutputType(
                "Expected at least 2 growing KV cache states, found \(growingNames.count) "
                    + "in: \(classified.map { "\($0.name)=\($0.kind.rawValue)" })")
        }
        let keyCacheName = growingNames[0]
        let valueCacheName = growingNames[1]

        // Fixed states: everything that isn't the primary growing KV pair
        let fixedNames =
            classified
            .filter { $0.kind == .slidingCache || $0.kind == .fixed }
            .map(\.name)
        // Additional growing states beyond the primary pair
        let extraGrowingNames = Array(growingNames.dropFirst(2))

        // Load the prefill graph first: the input layout plans prefill on it only if it is loaded.
        let prefillFn = try loadPrefillGraph(
            from: model, matching: descriptor, mainName: config.function, policy: options.prefillGraphPolicy,
            weightBytes: preparedModel.weightBytes)
        if prefillFn != nil {
            CLILogger.log("Found '\(prefillGraphFunctionName)' graph — prefill skips the LM head")
        }

        // Analyze descriptor for name resolution and shape policy
        let layout = try InputLayout.analyze(
            model: model, functionName: config.function, config: config,
            hasPrefillGraph: prefillFn != nil, useCompactPositionIds: false)
        let inputIdsName = layout.inputIdsName
        let positionIdsName = layout.positionIdsName
        let logitsOutputName = layout.logitsName

        // Extract state descriptors for KV cache shape/type
        guard case .ndArray(let keyCacheDesc) = descriptor.stateDescriptor(of: keyCacheName),
            case .ndArray(let valueCacheDesc) = descriptor.stateDescriptor(of: valueCacheName)
        else {
            throw InferenceRuntimeError.invalidOutputType("Cannot get KV cache state descriptors")
        }

        // Extract input descriptors
        guard case .ndArray(let inputIdsDesc) = descriptor.inputDescriptor(of: inputIdsName) else {
            throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(inputIdsName)'")
        }
        guard case .ndArray(let posIdsDesc) = descriptor.inputDescriptor(of: positionIdsName) else {
            throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(positionIdsName)'")
        }

        // Extract logits descriptor
        guard case .ndArray(let logitsDesc) = descriptor.outputDescriptor(of: logitsOutputName) else {
            throw InferenceRuntimeError.invalidOutputType("Cannot get descriptor for '\(logitsOutputName)'")
        }
        guard logitsDesc.scalarType == .float16 else {
            throw InferenceRuntimeError.unsupportedLogitsType(
                "Only float16 logits supported, got \(logitsDesc.scalarType)")
        }

        // Allocate inputTokens MTLBuffer
        let inputTokensByteCount = config.maxContextLength * inputIdsDesc.scalarType.byteSize
        guard let inputTokensBuf = device.makeBuffer(length: inputTokensByteCount, options: .storageModeShared) else {
            throw InferenceRuntimeError.bufferAllocationFailed("inputTokens (\(inputTokensByteCount) bytes)")
        }

        // Allocate pipeline-depth-matched cache position buffers
        let cachePosSize = config.maxContextLength * posIdsDesc.scalarType.byteSize
        var cachePosBuffers: [MTLBuffer] = []
        for _ in 0..<pipelineDepth {
            guard let buf = device.makeBuffer(length: cachePosSize, options: .storageModeShared) else {
                throw InferenceRuntimeError.bufferAllocationFailed("cachePositions (\(cachePosSize) bytes)")
            }
            cachePosBuffers.append(buf)
        }

        // Pre-populate cache positions with [0, 1, ..., maxCtx-1]
        for buf in cachePosBuffers {
            let ptr = buf.contents().bindMemory(to: Int32.self, capacity: config.maxContextLength)
            for i in 0..<config.maxContextLength {
                ptr[i] = Int32(i)
            }
        }

        // Allocate pipeline-depth-matched decode output buffers (sampler writes next token)
        var decodeOutBuffers: [MTLBuffer] = []
        for _ in 0..<pipelineDepth {
            let decodeOutSize = max(minimumMPSNDArrayBufferSize, MemoryLayout<Int32>.size)
            guard let buf = device.makeBuffer(length: decodeOutSize, options: .storageModeShared) else {
                throw InferenceRuntimeError.bufferAllocationFailed(
                    "decodeOutputBuffer (\(decodeOutSize) bytes)")
            }
            decodeOutBuffers.append(buf)
        }

        // Pipeline-depth-matched decode logits buffers (inference writes logits for decode). One row:
        // this engine advances a single sequence.
        let decodeLogBufs = try RotatingLogitsBuffers(
            device: device, vocabSize: config.vocabSize, depth: pipelineDepth)

        // Create KV cache using factory — pass original descriptors (with -1 dynamic dims intact)
        // so the factory can correctly detect growing vs static support via isDynamicKVCache().
        let kvCacheLocal = try KVCacheFactory.make(
            options: options,
            device: device,
            keyReqs: keyCacheDesc,
            valueReqs: valueCacheDesc,
            maxContextLength: config.maxContextLength
        )

        let resolvedSize = options.resolvedKVCacheSize(maxContextLength: config.maxContextLength)
        CLILogger.log("Created \(options.kvCacheStrategy) KV cache with size \(resolvedSize, default: "nil")")

        // Allocate fixed-size buffers for additional persistent states (sliding caches, hybrid states).
        var additionalStatesLocal: FixedMTLBufferState? = nil
        let allFixedNames = fixedNames + extraGrowingNames  // extra growing get resolved to max size
        if !allFixedNames.isEmpty {
            var extraStates: [(name: String, descriptor: NDArrayDescriptor)] = []
            for name in allFixedNames {
                guard case .ndArray(let desc) = descriptor.stateDescriptor(of: name) else {
                    throw InferenceRuntimeError.invalidOutputType(
                        "Cannot get descriptor for persistent state '\(name)'")
                }
                // Resolve dynamic dims to max for any extra growing states
                let resolved =
                    desc.shape.contains(where: { $0 < 0 })
                    ? desc.resolvingDynamicDimensions(desc.shape.map { $0 < 0 ? config.maxContextLength : $0 })
                    : desc
                extraStates.append((name, resolved))
            }
            additionalStatesLocal = try FixedMTLBufferState(states: extraStates, device: device)
            CLILogger.log(
                "Pipelined additional states: \(allFixedNames.joined(separator: ", "))")
        }

        // Without a prefill graph, prefill runs through `function` exactly as before.
        let prefillMaxQueryLen = prefillQueryLength(
            prefillChunkSize: config.prefillChunkSize, maxContextLength: config.maxContextLength)

        // Create growing logits buffer (reuses TensorStorage+CoreAI.swift).
        // Static-logits bundles (S=1 GDN) must match the fixed dim; dynamic models
        // start at the prompt-size guess and grow.
        let logitsMaxCapacity: Int
        let logitsInitialCapacity: Int
        if case .fixed(let seqLen) = layout.logitsPolicy {
            logitsMaxCapacity = seqLen
            logitsInitialCapacity = seqLen
        } else {
            logitsMaxCapacity = config.maxContextLength
            logitsInitialCapacity = prefillLogitsInitialCapacity(
                hasPrefillGraph: prefillFn != nil, averagePromptSize: averageExpectedPromptSize)
        }
        let logitsRef = try GrowingLogitsBuffer(
            device: device,
            descriptor: descriptor,
            name: logitsOutputName,
            vocabSize: config.vocabSize,
            maxCapacity: logitsMaxCapacity,
            initialCapacity: logitsInitialCapacity
        )

        let ngramInputs = try ngramInput.map {
            try NgramPipelinedInputs(
                device: device, hasher: $0.hasher, descriptor: $0.descriptor,
                maxContextLength: config.maxContextLength)
        }

        // Load inference function
        guard let fn = try model.loadFunction(named: config.function) else {
            throw InferenceRuntimeError.genericError(
                "Cannot load function '\(config.function)'")
        }

        guard let baseQueue = device.makeCommandQueue() else {
            throw InferenceRuntimeError.invalidState(
                "Failed to allocate MTLCommandQueue for CoreAIPipelinedEngine")
        }
        baseQueue.label = "CoreAIPipelinedEngine.queue"
        // Every command buffer on the queue, including the ones Core AI and the samplers make,
        // records a failure in `gpuErrors`.
        let gpuErrors = GPUErrorHolder()
        let pipelineQueue = ErrorRecordingCommandQueue(baseQueue, errors: gpuErrors)
        let computeStream = ComputeStream(commandQueue: pipelineQueue)

        // Assign
        self.config = config
        self.options = options
        self.function = fn
        self.prefillFunction = prefillFn
        self.prefillMaxQueryLength = prefillMaxQueryLen
        self.pipelineQueue = pipelineQueue
        self.gpuErrors = gpuErrors
        self.computeStream = computeStream
        self.device = device
        self.inputIdsName = inputIdsName
        self.positionIdsName = positionIdsName
        self.keyCacheName = keyCacheName
        self.valueCacheName = valueCacheName
        self.logitsOutputName = logitsOutputName
        self.keyCacheScalarType = keyCacheDesc.scalarType
        self.valueCacheScalarType = valueCacheDesc.scalarType
        self.inputLayout = layout
        self.ngram = ngramInputs
        self.inputIdsBaseDesc = inputIdsDesc
        self.positionIdsBaseDesc = posIdsDesc
        self.logitsBaseDesc = logitsDesc
        self.inputTokensBuffer = inputTokensBuf
        self.cachePositionBuffers = cachePosBuffers
        self.decodeOutputBuffers = decodeOutBuffers
        self.decodeLogitsBuffers = decodeLogBufs
        self.kvCache = kvCacheLocal
        self.additionalStates = additionalStatesLocal
        self.hasNonTruncatableStates = classified.contains(where: { $0.kind == .fixed })
        self.hasExtraGrowingStates = !extraGrowingNames.isEmpty
        self.hasSlidingStates = classified.contains(where: { $0.kind == .slidingCache })
        self.slidingRingCapacity = StateHandlerFactory.slidingRingCapacity(
            classified: classified, descriptor: descriptor)
        self.logits = logitsRef
        self.cachedSampler = nil
        self.cachedSamplerConfig = nil
        self.penaltyState = nil
        self.additivePenaltyState = nil

        CLILogger.log("CoreAI pipelined engine initialized — Vocab: \(config.vocabSize)")
    }

    // MARK: - Sampler

    /// Returns the cached sampler when `config` matches the one it was built for, else builds a
    /// new one. Steps already in flight keep the sampler they were given.
    private mutating func getOrCreateSampler(for config: SamplingConfiguration) throws -> any MPSGraphSampler {
        let config = config.normalized()
        if let cachedSampler, cachedSamplerConfig == config {
            return cachedSampler
        }

        // The repetition-penalty stage is compiled into the composite graph only; the argmax
        // sampler has none (it does have the additive frequency/presence/logit-bias stage).
        if config.needsRepetitionPenalty && config.temperature == 0 {
            throw InferenceRuntimeError.invalidArgument(
                "Repetition penalty with greedy sampling is not supported on pipelined engine. "
                    + "Use temperature > 0, or use a sequential engine.")
        }

        let newSampler = try MPSGraphSamplerFactory.makeSampler(
            device: device,
            vocabSize: self.config.vocabSize,
            config: config
        )
        cachedSampler = newSampler
        cachedSamplerConfig = config
        return newSampler
    }

    // MARK: - Core Encode Step

    /// Writes a step's tokens, binds its inputs, the KV cache and its logits output, and encodes the
    /// graph call, holding a slot of `inFlightGate` that the step's sampler releases, or this function
    /// when the encode throws. Returns where the logits went and the byte offset of the row to sample:
    /// a decode step's rotating buffer, or a prompt's last position in the shared growing buffer.
    private mutating func encodeGraphStep(
        tokens: some Collection<Int32>, queryLength: Int, currentStep: Int
    ) async throws -> (logitsBuffer: MTLBuffer, logitsOffset: Int) {
        // Resolve the strides first: they can throw. Before the encode, only queuing the n-gram ids
        // kernel can also throw, and it runs before the gate slot is taken.
        let posLength = processedTokenCount + queryLength
        let tokenShape = [1, queryLength]
        let tokenStrides = try resolvedStrides(descriptor: inputIdsBaseDesc, shape: tokenShape)
        let posShape = [1, posLength]
        let posStrides = try resolvedStrides(descriptor: positionIdsBaseDesc, shape: posShape)
        let logitsShape = [1, queryLength, vocabSize]
        let logitsStrides = try resolvedStrides(descriptor: logitsBaseDesc, shape: logitsShape)
        let ngramStrides = try ngram?.strides(queryLength: queryLength)

        // PrepareStep: write tokens + build views
        let prepareSpan = InstrumentsProfiler.beginPrepareStep(
            step: currentStep, operation: "write+build", engine: "CoreAI-Pipelined")

        // Prefill: write tokens at their natural position so this step's region is disjoint
        // from any prior chunk's region still in-flight on the GPU (encode holds a live
        // MTLBuffer reference; no encodeWriteOperands serialization available in Core AI).
        // Decode: token is in the previous step's decodeOutputBuffer — no CPU write needed.
        let tokenByteOffset = processedTokenCount * MemoryLayout<Int32>.size
        if !tokens.isEmpty {
            let ptr = inputTokensBuffer.contents().bindMemory(
                to: Int32.self, capacity: processedTokenCount + queryLength)
            for (i, token) in tokens.enumerated() {
                ptr[processedTokenCount + i] = token
            }
        }

        // Select cache position buffer for this step (pipeline-depth-matched rotation)
        let cachePosBuffer = cachePositionBuffers[step % pipelineDepth]

        // Build Inputs as AsyncValue (from MTLBuffers)
        let tokenValue: InferenceFunction.AsyncValue
        if tokens.isEmpty {
            // Decode: read input token from previous step's decode output buffer
            tokenValue = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: decodeOutputBuffers[(step + pipelineDepth - 1) % pipelineDepth],
                byteOffset: 0,
                scalarType: .int32,
                shape: tokenShape,
                strides: tokenStrides
            )
        } else {
            // Prefill: read from inputTokensBuffer at natural position
            tokenValue = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: inputTokensBuffer,
                byteOffset: tokenByteOffset,
                scalarType: .int32,
                shape: tokenShape,
                strides: tokenStrides
            )
        }
        let posValue = unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: cachePosBuffer,
            byteOffset: 0,
            scalarType: .int32,
            shape: posShape,
            strides: posStrides
        )

        var asyncInputs: [String: InferenceFunction.AsyncValue] = [
            inputIdsName: tokenValue,
            positionIdsName: posValue,
        ]
        if let ngram, let ngramStrides {
            if tokens.isEmpty {
                // Decode: the token is still on the GPU, in the buffer `tokenValue` reads. The kernel
                // follows the previous step's sampler on the queue and precedes this graph call.
                try ngram.encodeDecodeStep(
                    sampledTokenIn: decodeOutputBuffers[(step + pipelineDepth - 1) % pipelineDepth],
                    at: processedTokenCount, on: pipelineQueue)
            } else {
                ngram.writeIDs(of: tokens, at: processedTokenCount)
            }
            asyncInputs[NgramHasher.inputName] = ngram.value(
                at: processedTokenCount, queryLength: queryLength, strides: ngramStrides)
        }

        // Build States as AsyncMutableValue (KV cache, in-place update)
        let keyBuffer = kvCache.keyBinding.metalBuffer
        let keyShape = kvCache.keyBinding.layout.shape
        let keyStrides = kvCache.keyBinding.layout.strides
        var keyState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: keyBuffer,
            byteOffset: 0,
            scalarType: keyCacheScalarType,
            shape: keyShape,
            strides: keyStrides
        )
        let valBuffer = kvCache.valueBinding.metalBuffer
        let valShape = kvCache.valueBinding.layout.shape
        let valStrides = kvCache.valueBinding.layout.strides
        var valState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: valBuffer,
            byteOffset: 0,
            scalarType: valueCacheScalarType,
            shape: valShape,
            strides: valStrides
        )

        // Build Output as AsyncMutableValue (logits)
        // Decode uses per-step rotating buffer; prefill uses the shared growing buffer.
        let logitsOutputBuffer = tokens.isEmpty ? decodeLogitsBuffers[step] : logits.metalBuffer

        prepareSpan.end()

        // Backpressure: cap outstanding encode calls
        try await inFlightGate.acquire()

        // Encode inference using the public encode() API.
        // This commits + uses runAfterSyncPoint (no stream wait) — enables true pipelining.
        let logitsSpan = InstrumentsProfiler.beginLogitsInference(
            step: currentStep, tokens: queryLength, engine: "CoreAI-Pipelined")

        // Swift 6 lifetime safety: AsyncMutableViews uses @lifetime(self: &mutableValue)
        // on insert(), so all inserts + consume must be in the same scope without branching.
        do {
            try encodeWithStates(
                function: function, inputs: asyncInputs,
                keyState: &keyState, keyCacheName: keyCacheName,
                valState: &valState, valueCacheName: valueCacheName,
                additionalStates: additionalStates,
                logitsBuffer: logitsOutputBuffer, logitsName: logitsOutputName,
                logitsShape: logitsShape, logitsStrides: logitsStrides,
                computeStream: computeStream)
        } catch {
            // No sampler will run for this step to give the slot back.
            inFlightGate.release()
            logitsSpan.end()
            throw error
        }
        logitsSpan.end()

        return (logitsOutputBuffer, (queryLength - 1) * vocabSize * MemoryLayout<UInt16>.size)
    }

    /// Encodes one step: the graph call through ``encodeGraphStep(tokens:queryLength:currentStep:)``,
    /// then GPU sampling into the rotating `decodeOutputBuffers`. The sampler's completion releases the
    /// gate slot and yields the token.
    private mutating func _encodeNextStepGPU(
        tokens: some Collection<Int32>,
        gpuSampler: any MPSGraphSampler,
        yieldingTo continuation: AsyncThrowingStream<InferenceEngine.TokenId, Error>.Continuation
    ) async throws {
        let currentStep = processedTokenCount
        // Count the step only once its graph encode has been submitted. A step
        // cancelled at the gate (or refused before the encode) wrote no KV, so
        // counting it would mark unwritten positions as cached for reuse.
        var encoded = false
        let actualTokenCount = tokens.isEmpty ? 1 : tokens.count
        let queryLength = actualTokenCount

        try StateHandlerFactory.checkWriteFirstStep(
            offset: processedTokenCount, queryLength: queryLength,
            ringCapacity: slidingRingCapacity)

        defer {
            if encoded {
                processedTokenCount += actualTokenCount
                step += 1
            }
        }

        let encodeStepID = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAIPipelinedEncodeNextStep",
            details: "step=\(currentStep) qLen=\(queryLength)"
        )

        let samplerLogitsBuffer: MTLBuffer
        let logitsOffset: Int
        do {
            (samplerLogitsBuffer, logitsOffset) = try await encodeGraphStep(
                tokens: tokens, queryLength: queryLength, currentStep: currentStep)
            encoded = true
        } catch {
            InstrumentsProfiler.endCustomInterval(
                name: "CoreAIPipelinedEncodeNextStep", signpostID: encodeStepID, details: "error")
            throw error
        }

        // GPU sampling via Metal queue
        let localGPUSampler = gpuSampler
        let outputBuffer = decodeOutputBuffers[step % pipelineDepth]
        let samplerStrategy = gpuSampler is MPSGraphArgmaxSampler ? "GPU-argmax" : "GPU-composite"
        let samplerTemperature = cachedSamplerConfig?.temperature ?? 0.0

        let sampleSpan = InstrumentsProfiler.beginSampleEncoding(
            step: currentStep, strategy: samplerStrategy, temperature: samplerTemperature)

        let queue = pipelineQueue
        let localInFlightGate = inFlightGate
        let localPenaltyState = penaltyState
        let localAdditiveState = additivePenaltyState
        let localGPUErrors = gpuErrors
        let completionCallback: (Int32, Error?) -> Void = { nextToken, error in
            // Update penalty/additive state BEFORE releasing the gate.
            localPenaltyState?.recordToken(nextToken)
            localAdditiveState?.recordToken(nextToken)
            // Release the pipeline slot acquired before encode. Happens on
            // Metal's callback thread — PipelineGate.release() is thread-safe.
            localInFlightGate.release()
            InstrumentsProfiler.endCustomInterval(
                name: "CoreAIPipelinedEncodeNextStep",
                signpostID: encodeStepID,
                details: "token=\(nextToken)"
            )
            if let error {
                continuation.finish(throwing: error)
                return
            }
            // A failed command buffer (this step's or an earlier one's) left the logits unwritten.
            localGPUErrors.yield(nextToken, to: continuation)
        }

        do {
            if queryLength == 1, let compositeSampler = localGPUSampler as? MPSGraphCompositeSampler,
                compositeSampler.penaltyEnabled || compositeSampler.additiveEnabled
            {
                // Composite decode with repetition penalty and/or additive delta. Each buffer is
                // fetched only when used, so its slot's queued increments are consumed exactly once.
                let penaltyBuf = compositeSampler.penaltyEnabled ? penaltyState?.buffer(forStep: currentStep) : nil
                let additiveBuf =
                    compositeSampler.additiveEnabled ? additivePenaltyState?.buffer(forStep: currentStep) : nil
                compositeSampler.encode(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    logitsOffset: logitsOffset,
                    penaltyBuffer: penaltyBuf,
                    additiveBuffer: additiveBuf,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            } else if queryLength == 1, let argmaxSampler = localGPUSampler as? MPSGraphArgmaxSampler,
                argmaxSampler.additiveEnabled
            {
                // Greedy decode with an additive delta (frequency/presence penalty + logit bias).
                let additiveBuf = additivePenaltyState?.buffer(forStep: currentStep)
                argmaxSampler.encode(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    logitsOffset: logitsOffset,
                    additiveBuffer: additiveBuf,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            } else if queryLength == 1 {
                try localGPUSampler.encode(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    logitsOffset: logitsOffset,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            } else if let compositeSampler = localGPUSampler as? MPSGraphCompositeSampler,
                compositeSampler.additiveEnabled
            {
                // Prefill's first token with an additive delta (composite path). The multiplicative
                // repetition penalty is intentionally not applied during prefill, matching the
                // existing behavior; the additive delta at this point is just the static bias.
                let additiveBuf = additivePenaltyState?.buffer(forStep: currentStep)
                compositeSampler.encodeWithSlice(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    queryLength: actualTokenCount,
                    additiveBuffer: additiveBuf,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            } else if let argmaxSampler = localGPUSampler as? MPSGraphArgmaxSampler,
                argmaxSampler.additiveEnabled
            {
                // Prefill's first token with an additive delta (greedy path).
                let additiveBuf = additivePenaltyState?.buffer(forStep: currentStep)
                argmaxSampler.encodeWithSlice(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    queryLength: actualTokenCount,
                    additiveBuffer: additiveBuf,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            } else {
                localGPUSampler.encodeWithSlice(
                    to: queue,
                    logitsBuffer: samplerLogitsBuffer,
                    queryLength: actualTokenCount,
                    outputBuffer: outputBuffer,
                    outputOffset: 0,
                    completion: completionCallback
                )
            }
        } catch {
            localInFlightGate.release()
            InstrumentsProfiler.endCustomInterval(
                name: "CoreAIPipelinedEncodeNextStep",
                signpostID: encodeStepID,
                details: "error"
            )
            sampleSpan.end()
            throw error
        }

        sampleSpan.end()
    }

    // MARK: - Token Generation

    private mutating func generateTokenBatch(
        count: Int,
        gpuSampler: any MPSGraphSampler,
        yieldingTo continuation: AsyncThrowingStream<InferenceEngine.TokenId, Error>.Continuation,
        isCancelled: borrowing Atomic<Bool>
    ) async throws {
        for _ in 0..<count {
            guard !isCancelled.load(ordering: .relaxed) else { return }
            try await _encodeNextStepGPU(
                tokens: [],
                gpuSampler: gpuSampler,
                yieldingTo: continuation
            )
        }
    }

    // MARK: - KV Cache Growth

    private mutating func growKVCacheAndRebind(neededCapacity: Int) async throws {
        let cacheSpan = InstrumentsProfiler.beginCacheManagement(
            step: processedTokenCount, operation: "grow", engine: "CoreAI-Pipelined")

        do {
            do {
                let queue = pipelineQueue
                guard let cmdBuf = queue.makeCommandBuffer() else {
                    throw KVCacheError.allocationFailed(0)
                }

                if (try kvCache.encodePipelinedExpansion(
                    forContextLength: neededCapacity,
                    commandBuffer: cmdBuf)) != nil
                {
                    CLILogger.log("KV cache grew (pipelined) to \(kvCache.currentCapacity)")
                } else {
                    throw KVCacheError.capacityExceeded(
                        needed: neededCapacity, available: kvCache.currentCapacity)
                }
            }
        } catch {
            cacheSpan.end()
            throw error
        }
        cacheSpan.end()
    }

    // MARK: - Run Completion

    mutating func runCompletion(
        prompt: [InferenceEngine.TokenId],
        sampler: SamplingConfiguration,
        maxTokens: Int?,
        yieldingTo continuation: AsyncThrowingStream<InferenceEngine.TokenId, Error>.Continuation
    ) async throws {
        let sampler = sampler.normalized()
        let gpuSampler = try getOrCreateSampler(for: sampler)
        gpuErrors.reset()

        let isCancelled = Atomic<Bool>(false)
        continuation.onTermination = { _ in
            isCancelled.store(true, ordering: .relaxed)
        }

        let contextLeftAfterPrompt = config.maxContextLength - processedTokenCount - prompt.count
        guard contextLeftAfterPrompt >= 1 else {
            throw InferenceRuntimeError.contextLengthExceeded(
                processedTokenCount, config.maxContextLength)
        }
        let totalMaxTokens = min(maxTokens ?? Int.max, contextLeftAfterPrompt)

        // Pre-grow KV cache for prompt
        let promptCapacityNeeded = min(
            processedTokenCount + prompt.count + totalMaxTokens, config.maxContextLength)
        if promptCapacityNeeded > kvCache.currentCapacity {
            do {
                let queue = pipelineQueue
                let grew = try kvCache.ensureCapacity(
                    forContextLength: promptCapacityNeeded, queue: queue)
                if grew {
                    CLILogger.log(
                        "KV cache grew to \(kvCache.currentCapacity) for prompt (\(prompt.count) tokens)"
                    )
                }
            }
        }

        // Each generation starts with empty penalty history; the old state is reused only when idle.
        penaltyState = try RepetitionPenaltyGPUState.forGeneration(
            reusing: penaltyState,
            existingIsIdle: penaltyStateIdle,
            device: device,
            vocabSize: config.vocabSize,
            pipelineDepth: pipelineDepth,
            penalty: sampler.needsRepetitionPenalty ? sampler.repetitionPenalty : nil,
            // nil window means "all history" (SamplingConfiguration contract); the GPU ring is
            // fixed-size, so size it to the max possible history to match the CPU path.
            windowSize: sampler.repetitionPenaltyWindow ?? config.maxContextLength
        )
        // Additive penalties keep per-generation history too. The delta baseline carries this
        // request's logit bias, so build it fresh; steps still in flight hold their own reference.
        additivePenaltyState =
            sampler.needsAdditiveLogitProcessing
            ? try AdditivePenaltyGPUState(
                device: device,
                vocabSize: config.vocabSize,
                pipelineDepth: pipelineDepth,
                frequencyPenalty: sampler.frequencyPenalty ?? 0,
                presencePenalty: sampler.presencePenalty ?? 0,
                logitBias: sampler.logitBias,
                windowSize: sampler.repetitionPenaltyWindow ?? config.maxContextLength
            )
            : nil
        penaltyStateIdle = false
        do {
            // Prefill the prompt, then sample from the tokens prefill left behind.
            // Skip it entirely if the prompt is empty (prefix-cached continuation).
            if !prompt.isEmpty {
                let prefillStart = processedTokenCount
                let prefillTokens = try await prefill(prompt: prompt)
                // The next step reads the KV and recurrent state these chunks wrote. Wait for them
                // first, or the step can read state the prefill has not finished writing.
                await awaitPrefillWrites(since: prefillStart)

                // Process the remaining prompt tokens with sampling
                try await _encodeNextStepGPU(
                    tokens: prefillTokens,
                    gpuSampler: gpuSampler,
                    yieldingTo: continuation
                )
            }

            // Generate-Grow-Continue loop
            var remainingTokens = totalMaxTokens - 1

            while remainingTokens > 0 {
                guard !isCancelled.load(ordering: .relaxed) else { break }

                let availableSlots = kvCache.currentCapacity - processedTokenCount
                let tokensThisRound = min(remainingTokens, availableSlots)

                if tokensThisRound > 0 {
                    try await generateTokenBatch(
                        count: tokensThisRound,
                        gpuSampler: gpuSampler,
                        yieldingTo: continuation,
                        isCancelled: isCancelled
                    )
                    remainingTokens -= tokensThisRound
                }

                if remainingTokens > 0 {
                    let neededCapacity = processedTokenCount + remainingTokens
                    try await growKVCacheAndRebind(neededCapacity: neededCapacity)
                }
            }
        } catch is CancellationError {
            // The gate threw before the sentinel below could run. Drain the
            // steps already submitted so cancel() returns only once they have
            // finished, then rethrow. A GPU failure drained here outranks the
            // cancellation: throwing it sends generate() down its reset path
            // instead of keeping a failed step's KV for reuse.
            await drainSentinel()
            if let error = gpuErrors.error { throw error }
            throw CancellationError()
        }

        await drainSentinel()

        // A failure on the last step has no later yield to catch it.
        if let error = gpuErrors.error { throw error }
    }

    /// Sentinel: submit an empty command buffer on the same serial queue.
    /// Its addCompletedHandler fires after all real sampler callbacks (serial
    /// queue FIFO ordering via MTLDispatchListApply), guaranteeing every
    /// continuation.yield has returned before the caller calls finish().
    /// We use a bare command buffer instead of the sampler to avoid the shared
    /// MPSGraphExecutableExecutionDescriptor issue in MPSGraphCompositeSampler.
    private mutating func drainSentinel() async {
        penaltyStateIdle = await withCheckedContinuation { (sentinelCont: CheckedContinuation<Bool, Never>) in
            do {
                let queue = pipelineQueue
                guard let cmdBuf = queue.makeCommandBuffer() else {
                    sentinelCont.resume(returning: false)
                    return
                }
                cmdBuf.addCompletedHandler { _ in sentinelCont.resume(returning: true) }
                cmdBuf.commit()
            }
        }
    }

    // MARK: - Constrained Run Completion

    /// Semi-pipelined constrained generation loop.
    ///
    /// Unlike `runCompletion` which fires steps asynchronously, this awaits each token
    /// before computing the next bitmask (grammar state is sequential).
    mutating func runConstrainedCompletion(
        prompt: [Int32],
        sampler: SamplingConfiguration,
        session: ConstrainedSessionHandle,
        maxTokens: Int,
        isCancelled: borrowing Atomic<Bool>,
        yieldingTo continuation: AsyncThrowingStream<Int32, Error>.Continuation
    ) async throws {
        let gpuSampler = try getOrCreateSampler(for: sampler)

        guard let bitmaskBuffer = try gpuSampler.bitmaskBuffer else {
            throw InferenceRuntimeError.invalidArgument(
                "Constrained generation requires a sampler that supports bitmask application")
        }

        // Pre-grow KV cache
        let totalNeeded = prompt.count + maxTokens
        try kvCache.ensureCapacity(forContextLength: totalNeeded, queue: pipelineQueue)

        // The grammar starts after the prompt, so the prompt prefills as it does in runCompletion.
        let prefillStart = processedTokenCount
        let prefillTokens = Array(try await prefill(prompt: prompt))
        // The sampling step below reads the state those chunks wrote (see runCompletion).
        await awaitPrefillWrites(since: prefillStart)

        // Fill initial bitmask — the first generated token must also be constrained
        // (e.g. JSON schema requires '{' as first character, not '<think>')
        let bitmaskPtr = bitmaskBuffer.contents().assumingMemoryBound(to: Int32.self)
        let initialMask = session.fillBitmask(into: bitmaskPtr)
        if case .terminated = initialMask {
            return  // Grammar already terminated — nothing to generate
        }
        let applyInitialMask = initialMask == .constrained

        // Encode prefill and sample first token
        var lastToken: Int32 = try await withCheckedThrowingContinuation { cont in
            do {
                try _encodeStepForConstrainedGeneration(
                    tokens: prefillTokens,
                    gpuSampler: gpuSampler,
                    applyBitmask: applyInitialMask
                ) { token, error in
                    if let error = error {
                        cont.resume(throwing: error)
                    } else {
                        cont.resume(returning: token)
                    }
                }
            } catch {
                cont.resume(throwing: error)
            }
        }

        // NOTE: `lastToken` is deliberately NOT yielded here. A sampled token is
        // only emitted after the grammar has accepted it (at the top of the loop)
        // and we've confirmed the acceptance did not terminate the grammar.
        // Otherwise the grammar's terminal token (e.g. <|endoftext|>, 151643) would
        // be streamed to the consumer before termination is detected and would leak
        // into the structured output. This mirrors the CPU ConstrainedDecodingStrategy
        // fix in #117, which returns nil instead of emitting the terminal token's text.

        // Constrained decode loop
        var generated = 0
        while generated < maxTokens {
            guard !isCancelled.load(ordering: .relaxed) else { break }
            try Task.checkCancellation()

            // Accept the most recently sampled token in the grammar.
            if !session.acceptToken(lastToken) { break }
            // If accepting it terminated the grammar, `lastToken` is the terminal
            // (stop) token — break WITHOUT emitting it.
            if session.isTerminated { break }

            // `lastToken` is confirmed to be valid structured content — emit it now.
            continuation.yield(lastToken)
            generated += 1
            if generated >= maxTokens { break }

            // Check for jump-forward: deterministic grammar segments that can be
            // batch-encoded without per-token sampling (saves N-1 round-trips)
            if let jumpString = session.findJumpForwardString(),
                let jumpTokens = tokenizeJumpForward(jumpString, session: session)
            {
                // Batch-encode jump-forward tokens + sample next token after them
                let bitmaskPtr = bitmaskBuffer.contents().assumingMemoryBound(to: Int32.self)
                let postJumpMask = session.fillBitmask(into: bitmaskPtr)
                if case .terminated = postJumpMask { break }
                let applyMaskAfterJump = postJumpMask == .constrained

                // Only the last token's logits are sampled, so a step that would evict ring
                // history can prefill the rest first.
                var jumpStep = [lastToken] + jumpTokens
                if let ring = slidingRingCapacity,
                    StateHandlerFactory.writeFirstStepEvicts(
                        offset: processedTokenCount, queryLength: jumpStep.count, ringCapacity: ring)
                {
                    let prefillStart = processedTokenCount
                    jumpStep = Array(try await prefill(prompt: jumpStep))
                    await awaitPrefillWrites(since: prefillStart)
                }

                lastToken = try await withCheckedThrowingContinuation { cont in
                    do {
                        try _encodeStepForConstrainedGeneration(
                            tokens: jumpStep,
                            gpuSampler: gpuSampler,
                            applyBitmask: applyMaskAfterJump
                        ) { token, error in
                            if let error = error {
                                cont.resume(throwing: error)
                            } else {
                                cont.resume(returning: token)
                            }
                        }
                    } catch {
                        cont.resume(throwing: error)
                    }
                }

                // Emit the deterministic jump-forward tokens now. The freshly sampled
                // `lastToken` is deferred to the next iteration's accept/termination
                // check so a terminal token never leaks into the output.
                for jt in jumpTokens {
                    continuation.yield(jt)
                }
                generated += jumpTokens.count
                continue
            }

            // Fill bitmask — may signal unconstrained (all tokens allowed) or terminated
            let bitmaskPtr = bitmaskBuffer.contents().assumingMemoryBound(to: Int32.self)
            let bitmaskResult = session.fillBitmask(into: bitmaskPtr)
            if case .terminated = bitmaskResult { break }
            let applyMask = bitmaskResult == .constrained

            // Encode inference + sampling
            lastToken = try await withCheckedThrowingContinuation { cont in
                do {
                    try _encodeStepForConstrainedGeneration(
                        tokens: [],
                        gpuSampler: gpuSampler,
                        applyBitmask: applyMask
                    ) { token, error in
                        if let error = error {
                            cont.resume(throwing: error)
                        } else {
                            cont.resume(returning: token)
                        }
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }

            // `lastToken` is deferred to the next iteration's accept/termination check.
        }

        // Drain: sentinel command buffer to ensure all GPU work completes
        await withCheckedContinuation { (sentinelCont: CheckedContinuation<Void, Never>) in
            do {
                let queue = pipelineQueue
                guard let cmdBuf = queue.makeCommandBuffer() else {
                    sentinelCont.resume()
                    return
                }
                cmdBuf.addCompletedHandler { _ in sentinelCont.resume() }
                cmdBuf.commit()
            }
        }
    }

    /// Tokenize a jump-forward string and accept each token in the grammar.
    ///
    /// Returns the token IDs if ALL tokens are accepted by the grammar, or nil if
    /// there's a tokenization disagreement (the host tokenizer produces tokens that
    /// cross byte boundaries differently than xgrammar expects). On failure, rolls
    /// back any partially-accepted tokens to restore grammar state.
    private func tokenizeJumpForward(
        _ string: String,
        session: ConstrainedSessionHandle
    ) -> [Int32]? {
        let tokenIds = session.tokenizeForJumpForward(string)
        guard !tokenIds.isEmpty else { return nil }

        // Boundary-safety trim (MLX-style): only keep tokens whose cumulative
        // decoded byte length is strictly less than the FF string's byte length.
        // This prevents tokenization boundary disagreements where multi-byte
        // tokens span grammar-forced character boundaries differently than the
        // model's BPE tokenizer expects.
        let byteLength = string.utf8.count
        var safeCount = 0
        for i in 1...tokenIds.count {
            let prefixDecoded = session.decodeTokens(Array(tokenIds.prefix(i)))
            if prefixDecoded.utf8.count < byteLength {
                safeCount = i
            } else {
                break
            }
        }
        guard safeCount > 0, safeCount <= Self.maxJumpForwardTokens else { return nil }

        let safeTokens = Array(tokenIds.prefix(safeCount))

        // Accept each safe token one-at-a-time; rollback on rejection.
        var accepted = 0
        for tokenId in safeTokens {
            if !session.acceptToken(tokenId) {
                if accepted > 0 {
                    session.rollback(accepted)
                }
                return nil
            }
            accepted += 1
        }

        return safeTokens
    }

    /// Single encode step for constrained generation (prefill or decode).
    /// Calls completion with the sampled token.
    private mutating func _encodeStepForConstrainedGeneration(
        tokens: [Int32],
        gpuSampler: any MPSGraphSampler,
        applyBitmask: Bool,
        completion: @escaping (Int32, Error?) -> Void
    ) throws {
        let actualTokenCount = tokens.isEmpty ? 1 : tokens.count
        let queryLength = actualTokenCount

        try StateHandlerFactory.checkWriteFirstStep(
            offset: processedTokenCount, queryLength: queryLength,
            ringCapacity: slidingRingCapacity)

        defer {
            processedTokenCount += actualTokenCount
            step += 1
        }

        // Write tokens to input buffer
        let tokenByteOffset = processedTokenCount * MemoryLayout<Int32>.size
        if !tokens.isEmpty {
            let ptr = inputTokensBuffer.contents().bindMemory(
                to: Int32.self, capacity: processedTokenCount + queryLength)
            for (i, token) in tokens.enumerated() {
                ptr[processedTokenCount + i] = token
            }
        }

        let cachePosBuffer = cachePositionBuffers[step % pipelineDepth]
        let posLength = processedTokenCount + queryLength

        let tokenShape = [1, queryLength]
        let tokenStrides = try resolvedStrides(descriptor: inputIdsBaseDesc, shape: tokenShape)
        let tokenValue = unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: inputTokensBuffer,
            byteOffset: tokens.isEmpty ? 0 : tokenByteOffset,
            scalarType: .int32,
            shape: tokenShape,
            strides: tokenStrides
        )
        let posShape = [1, posLength]
        let posStrides = try resolvedStrides(descriptor: positionIdsBaseDesc, shape: posShape)
        let posValue = unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: cachePosBuffer,
            byteOffset: 0,
            scalarType: .int32,
            shape: posShape,
            strides: posStrides
        )

        var asyncInputs: [String: InferenceFunction.AsyncValue] = [
            inputIdsName: tokenValue,
            positionIdsName: posValue,
        ]
        if let ngram {
            let ngramStrides = try ngram.strides(queryLength: queryLength)
            if tokens.isEmpty {
                // Decode: the loop waited for the previous step's sample, which its sampler left at the
                // start of the token buffer, where `tokenValue` reads it.
                let sampled = inputTokensBuffer.contents().bindMemory(to: Int32.self, capacity: 1)[0]
                ngram.writeIDs(of: [sampled], at: processedTokenCount)
            } else {
                ngram.writeIDs(of: tokens, at: processedTokenCount)
            }
            asyncInputs[NgramHasher.inputName] = ngram.value(
                at: processedTokenCount, queryLength: queryLength, strides: ngramStrides)
        }

        let keyBuffer = kvCache.keyBinding.metalBuffer
        let keyShape = kvCache.keyBinding.layout.shape
        let keyStrides = kvCache.keyBinding.layout.strides
        var keyState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: keyBuffer, byteOffset: 0,
            scalarType: keyCacheScalarType, shape: keyShape, strides: keyStrides
        )
        let valBuffer = kvCache.valueBinding.metalBuffer
        let valShape = kvCache.valueBinding.layout.shape
        let valStrides = kvCache.valueBinding.layout.strides
        var valState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: valBuffer, byteOffset: 0,
            scalarType: valueCacheScalarType, shape: valShape, strides: valStrides
        )

        var asyncStates = InferenceFunction.AsyncMutableViews()
        asyncStates.insert(&keyState, for: keyCacheName)
        asyncStates.insert(&valState, for: valueCacheName)
        // Non-growing states (e.g. sliding-ring caches) are bound here too, like
        // the plain-decode and prefill paths; nil for standard two-state bundles.
        additionalStates?.bind(into: &asyncStates)

        // Safe: constrained loop awaits each token before encoding the next step, so logits are consumed before overwrite.
        // A jump-forward step writes a logits row for each of its tokens.
        try logits.ensureCapacity(forContextLength: queryLength)
        let logitsBuffer = logits.metalBuffer
        let logitsShape = [1, queryLength, vocabSize]
        let logitsStrides = try resolvedStrides(descriptor: logitsBaseDesc, shape: logitsShape)
        var logitsOutput = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: logitsBuffer, byteOffset: 0,
            scalarType: .float16, shape: logitsShape, strides: logitsStrides
        )

        var asyncOutputs = InferenceFunction.AsyncMutableViews()
        asyncOutputs.insert(&logitsOutput, for: logitsOutputName)

        // Encode inference
        let _ = try function.encode(
            inputs: asyncInputs,
            states: consume asyncStates,
            outputViews: consume asyncOutputs,
            to: computeStream
        )

        // GPU sampling
        let outputBuffer = inputTokensBuffer
        let queue = pipelineQueue

        if queryLength == 1 {
            try gpuSampler.encode(
                to: queue, logitsBuffer: logitsBuffer, logitsOffset: 0,
                outputBuffer: outputBuffer, outputOffset: 0,
                applyBitmask: applyBitmask, completion: completion
            )
        } else {
            if let compositeSampler = gpuSampler as? MPSGraphCompositeSampler {
                compositeSampler.encodeWithSlice(
                    to: queue, logitsBuffer: logitsBuffer, queryLength: actualTokenCount,
                    outputBuffer: outputBuffer, outputOffset: 0,
                    applyBitmask: applyBitmask, completion: completion
                )
            } else if let argmaxSampler = gpuSampler as? MPSGraphArgmaxSampler {
                argmaxSampler.encodeWithSlice(
                    to: queue, logitsBuffer: logitsBuffer, queryLength: actualTokenCount,
                    outputBuffer: outputBuffer, outputOffset: 0,
                    applyBitmask: applyBitmask, completion: completion
                )
            } else {
                gpuSampler.encodeWithSlice(
                    to: queue, logitsBuffer: logitsBuffer, queryLength: actualTokenCount,
                    outputBuffer: outputBuffer, outputOffset: 0,
                    completion: completion
                )
            }
        }
    }

    // MARK: - Chunked Prefill

    /// Prefill the part of the prompt that needs no logits, returning the tokens that do.
    ///
    /// The caller must run the returned slice through `function` to produce
    /// logits and seed the decode loop.
    ///
    /// With a `prefill` graph, everything but the final token goes through it in chunks:
    /// it has no LM head, so it can't seed sampling, and one token has to be held back.
    /// Without one, `function` serves prefill too, chunked only above the layout's
    /// chunk threshold, and the trailing partial chunk carries the logits.
    private mutating func prefill(prompt: [Int32]) async throws -> ArraySlice<Int32> {
        if prefillFunction != nil {
            var head = prompt.dropLast()
            let plan = prefillChunkSizes(
                tokenCount: prompt.count, chunkSize: prefillMaxQueryLength,
                heldBack: prefillHeldBackTokens(hasPrefillGraph: true),
                startOffset: processedTokenCount, ringCapacity: slidingRingCapacity)
            for chunk in splittingAtStops(plan, stepTokens: prefillMaxQueryLength) {
                try await _encodeChunk(tokens: Array(head.prefix(chunk)))
                head = head.dropFirst(chunk)
                await snapshotIfDue()
            }
            return prompt.suffix(1)
        }

        if let ring = slidingRingCapacity {
            // `function` writes the ring before attending: no multi-token step past the ring.
            let plan = mainGraphStepSizes(
                tokenCount: prompt.count, chunkSize: prefillChunkSize,
                startOffset: processedTokenCount, ringCapacity: ring)
            try logits.ensureCapacity(forContextLength: plan.max() ?? 1)
            var remaining = prompt[...]
            for size in plan.dropLast() {
                try await _encodeChunk(tokens: Array(remaining.prefix(size)))
                remaining = remaining.dropFirst(size)
            }
            return remaining
        }

        if case .chunk(let threshold, _) = inputLayout.prefillPolicy,
            prompt.count > threshold
        {
            return try await processChunkedInput(tokens: prompt)
        }

        // One step would carry the whole prompt, but a recurrent model stops where every run of it does.
        var prompt = prompt[...]
        if hasNonTruncatableStates {
            let start = processedTokenCount
            for stop in PrefixSnapshotPlan.stops(
                after: start, before: start + prompt.count, stepTokens: prefillChunkSize)
            {
                let head = stop - processedTokenCount
                try logits.ensureCapacity(forContextLength: head)
                try await _encodeChunk(tokens: Array(prompt.prefix(head)))
                prompt = prompt.dropFirst(head)
                await snapshotIfDue()
            }
        }

        if try logits.ensureCapacity(forContextLength: max(1, prompt.count)) {
            let fmt = ByteCountFormatter()
            fmt.countStyle = .memory
            CLILogger.log(
                "Logits buffer grew to capacity \(logits.currentCapacity) (\(fmt.string(fromByteCount: Int64(logits.currentByteCount))))"
            )
        }
        return prompt
    }

    /// Waits for the prefill chunks encoded since `start`, if any, before a step that reads their state.
    /// A prefill that encoded nothing (one token, or the sampled tail alone) leaves the count unchanged.
    private func awaitPrefillWrites(since start: Int) async {
        guard processedTokenCount != start else { return }
        await computeStream.currentWorkCompleted()
    }

    /// Chunk size for prefill through `function`.
    private var prefillChunkSize: Int {
        if case .chunk(_, let cs) = inputLayout.prefillPolicy { return cs }
        return config.prefillChunkSize
    }

    mutating func processChunkedInput(tokens: [Int32]) async throws -> ArraySlice<Int32> {
        let chunkSize = prefillChunkSize
        var remainingTokens = tokens[...]

        try logits.ensureCapacity(forContextLength: chunkSize)

        // Every chunk but the last is encoded here; the last carries the logits.
        let plan = splittingAtStops(
            prefillChunkSizes(
                tokenCount: tokens.count, chunkSize: chunkSize, heldBack: 0,
                startOffset: processedTokenCount, ringCapacity: slidingRingCapacity),
            stepTokens: chunkSize)
        for size in plan.dropLast() {
            try await _encodeChunk(tokens: Array(remainingTokens.prefix(size)))
            remainingTokens = remainingTokens.dropFirst(size)
            await snapshotIfDue()
        }

        return remainingTokens
    }

    /// Encode one prefill chunk: KV cache writes only, no sampling.
    ///
    /// A chunk needs no logits, so it runs on the prefill graph when the asset has one and
    /// binds no output. Otherwise `function` runs it and its logits go unread.
    private mutating func _encodeChunk(tokens: [Int32]) async throws {
        let queryLength = tokens.count
        let currentStep = processedTokenCount
        let graphName = prefillFunction != nil ? prefillGraphFunctionName : config.function

        let chunkID = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAIPipelinedChunk",
            details: "step=\(currentStep) qLen=\(queryLength) graph=\(graphName)"
        )
        // Ended on every path, a throw included.
        defer { InstrumentsProfiler.endCustomInterval(name: "CoreAIPipelinedChunk", signpostID: chunkID) }

        // Write at the chunk's natural position so each chunk occupies a disjoint
        // region of inputTokensBuffer. Encode holds a live MTLBuffer reference — writing
        // all chunks at offset 0 would race with the GPU reading the previous chunk.
        let ptr = inputTokensBuffer.contents().bindMemory(
            to: Int32.self, capacity: processedTokenCount + queryLength)
        for (i, token) in tokens.enumerated() {
            ptr[processedTokenCount + i] = token
        }

        let cachePosBuffer = cachePositionBuffers[step % pipelineDepth]
        let posLength = processedTokenCount + queryLength

        // Build async values and encode
        let tokenShape = [1, queryLength]
        let tokenStrides = try resolvedStrides(descriptor: inputIdsBaseDesc, shape: tokenShape)
        let posShape = [1, posLength]
        let posStrides = try resolvedStrides(descriptor: positionIdsBaseDesc, shape: posShape)

        let tokenValue = unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: inputTokensBuffer,
            byteOffset: processedTokenCount * MemoryLayout<Int32>.size,
            scalarType: .int32, shape: tokenShape, strides: tokenStrides)
        let posValue = unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: cachePosBuffer, byteOffset: 0,
            scalarType: .int32, shape: posShape, strides: posStrides)

        var asyncInputs: [String: InferenceFunction.AsyncValue] = [
            inputIdsName: tokenValue, positionIdsName: posValue,
        ]
        if let ngram {
            let ngramStrides = try ngram.strides(queryLength: queryLength)
            ngram.writeIDs(of: tokens, at: processedTokenCount)
            asyncInputs[NgramHasher.inputName] = ngram.value(
                at: processedTokenCount, queryLength: queryLength, strides: ngramStrides)
        }

        let keyBuffer = kvCache.keyBinding.metalBuffer
        let keyShape = kvCache.keyBinding.layout.shape
        let keyStrides = kvCache.keyBinding.layout.strides
        let valBuffer = kvCache.valueBinding.metalBuffer
        let valShape = kvCache.valueBinding.layout.shape
        let valStrides = kvCache.valueBinding.layout.strides
        var keyState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: keyBuffer, byteOffset: 0,
            scalarType: keyCacheScalarType, shape: keyShape, strides: keyStrides)
        var valState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: valBuffer, byteOffset: 0,
            scalarType: valueCacheScalarType, shape: valShape, strides: valStrides)
        if let prefillFn = prefillFunction {
            try encodeWithStatesNoOutputs(
                function: prefillFn, inputs: asyncInputs,
                keyState: &keyState, keyCacheName: keyCacheName,
                valState: &valState, valueCacheName: valueCacheName,
                additionalStates: additionalStates,
                computeStream: computeStream)
        } else {
            try StateHandlerFactory.checkWriteFirstStep(
                offset: processedTokenCount, queryLength: queryLength,
                ringCapacity: slidingRingCapacity)
            let logitsShape = [1, queryLength, vocabSize]
            try encodeWithStates(
                function: function, inputs: asyncInputs,
                keyState: &keyState, keyCacheName: keyCacheName,
                valState: &valState, valueCacheName: valueCacheName,
                additionalStates: additionalStates,
                logitsBuffer: logits.metalBuffer, logitsName: logitsOutputName,
                logitsShape: logitsShape,
                logitsStrides: try resolvedStrides(
                    descriptor: logitsBaseDesc, shape: logitsShape),
                computeStream: computeStream)
        }

        processedTokenCount += queryLength
        step += 1
    }

    /// Waits for the work queued on the compute stream, then resets.
    mutating func resetWhenIdle() async {
        await computeStream.currentWorkCompleted()
        reset()
    }

    mutating func reset() {
        let span = InstrumentsProfiler.beginReset(engine: "CoreAI-Pipelined")
        processedTokenCount = 0
        step = 0
        cachedSampler = nil
        cachedSamplerConfig = nil
        // Steps still in flight hold their own reference.
        penaltyState = nil
        penaltyStateIdle = true
        additivePenaltyState = nil
        // Zero SSM states so the next conversation starts from a clean slate.
        additionalStates?.reset()
        snapshotPositions = []
        capturedSnapshots = []
        span.end()
    }

    // MARK: - Warmup

    mutating func performWarmup(queryLength: Int, samplingConfig: SamplingConfiguration?) async throws {
        let warmupStart = ContinuousClock.now
        let warmupSpan = InstrumentsProfiler.beginWarmup()

        // A single warmup at any shape primes the framework's internal caches
        // (reshape, kernel compilation, state pool). Benchmarks show no benefit
        // from warming every bucket shape — the jump from none→any is what matters.
        let defaultWarmupLength = 256

        var shapesToWarm: [Int]
        if queryLength > 0 {
            shapesToWarm = [queryLength]
        } else {
            shapesToWarm = [1, defaultWarmupLength]
        }
        if prefillFunction != nil {
            // Multi-token shapes warm the prefill graph, so `function` needs its own
            // single-token pass.
            shapesToWarm = shapesToWarm.map { $0 > 1 ? min($0, prefillMaxQueryLength) : $0 }
            if !shapesToWarm.contains(1) { shapesToWarm.append(1) }
        }
        if let ring = slidingRingCapacity {
            // A single ring write must not wrap.
            shapesToWarm = shapesToWarm.map { min($0, ring) }
        }

        CLILogger.log("Running warmup for \(shapesToWarm.count) shape(s)")

        let maxShape = shapesToWarm.max() ?? 1
        // `function` only produces prompt-wide logits when there's no prefill graph.
        try logits.ensureCapacity(forContextLength: prefillFunction != nil ? 1 : maxShape)

        do {
            let queue = pipelineQueue
            if try kvCache.ensureCapacity(forContextLength: maxShape, queue: queue) {
                CLILogger.log("KV cache grew to \(kvCache.currentCapacity) for warmup")
            }
        }

        let warmupSampler = try MPSGraphSamplerFactory.makeSampler(
            device: device,
            vocabSize: config.vocabSize,
            temperature: samplingConfig?.temperature ?? 0
        )

        for shape in shapesToWarm {
            // Write dummy tokens
            let ptr = inputTokensBuffer.contents().bindMemory(to: Int32.self, capacity: shape)
            for i in 0..<shape { ptr[i] = 1 }

            let cachePosBuffer = cachePositionBuffers[step % pipelineDepth]
            let posLength = processedTokenCount + shape

            let tShape = [1, shape]
            let tStrides = try resolvedStrides(descriptor: inputIdsBaseDesc, shape: tShape)
            let pShape = [1, posLength]
            let pStrides = try resolvedStrides(descriptor: positionIdsBaseDesc, shape: pShape)

            let tokenValue = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: inputTokensBuffer, byteOffset: 0,
                scalarType: .int32, shape: tShape, strides: tStrides)
            let posValue = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: cachePosBuffer, byteOffset: 0,
                scalarType: .int32, shape: pShape, strides: pStrides)
            var asyncInputs: [String: InferenceFunction.AsyncValue] = [
                inputIdsName: tokenValue, positionIdsName: posValue,
            ]
            if let ngram {
                ngram.writeWarmupIDs(count: shape)
                asyncInputs[NgramHasher.inputName] = ngram.value(
                    at: 0, queryLength: shape, strides: try ngram.strides(queryLength: shape))
            }

            let keyBuffer = kvCache.keyBinding.metalBuffer
            let kShape = kvCache.keyBinding.layout.shape
            let kStrides = kvCache.keyBinding.layout.strides
            let valBuffer = kvCache.valueBinding.metalBuffer
            let vShape = kvCache.valueBinding.layout.shape
            let vStrides = kvCache.valueBinding.layout.strides
            var keyState = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: keyBuffer, byteOffset: 0,
                scalarType: keyCacheScalarType, shape: kShape, strides: kStrides)
            var valState = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: valBuffer, byteOffset: 0,
                scalarType: valueCacheScalarType, shape: vShape, strides: vStrides)
            // Multi-token shapes must run on the prefill graph when there is one. Not just
            // to avoid compiling unused kernels: the logits buffer holds a single row in
            // that case, so a wide warmup on `function` would overrun it.
            if shape > 1, let prefillFn = prefillFunction {
                try encodeWithStatesNoOutputs(
                    function: prefillFn, inputs: asyncInputs,
                    keyState: &keyState, keyCacheName: keyCacheName,
                    valState: &valState, valueCacheName: valueCacheName,
                    additionalStates: additionalStates,
                    computeStream: computeStream)
                step += 1
                continue
            }

            let lShape = [1, shape, vocabSize]
            try encodeWithStates(
                function: function, inputs: asyncInputs,
                keyState: &keyState, keyCacheName: keyCacheName,
                valState: &valState, valueCacheName: valueCacheName,
                additionalStates: additionalStates,
                logitsBuffer: logits.metalBuffer, logitsName: logitsOutputName,
                logitsShape: lShape,
                logitsStrides: try resolvedStrides(descriptor: logitsBaseDesc, shape: lShape),
                computeStream: computeStream)

            // Warm up the argmax kernel on the logits the call above wrote. A wide shape wrote
            // several rows there, more than a one-row decode buffer holds.
            let warmupLogitsBuffer = logits.metalBuffer
            let warmupOutputBuffer = decodeOutputBuffers[step % pipelineDepth]
            let logitsOffset = (shape - 1) * vocabSize * MemoryLayout<UInt16>.size

            do {
                let queue = pipelineQueue
                var error: Error?
                try warmupSampler.encode(
                    to: queue,
                    logitsBuffer: warmupLogitsBuffer,
                    logitsOffset: logitsOffset,
                    outputBuffer: warmupOutputBuffer,
                    outputOffset: 0,
                    completion: { _, e in
                        error = e
                    }
                )
                if let error {
                    throw error
                }
            }

            step += 1
        }

        await resetWhenIdle()

        warmupSpan.end()
        let warmupElapsed = milliseconds(since: warmupStart)
        CLILogger.log(
            "CoreAI pipelined warmup complete (\(shapesToWarm.count) shapes): \(String(format: "%.2f", warmupElapsed))ms"
        )
    }
}

extension CoreAIPipelinedEngine {
    /// Async sequence of `InferenceOutput` produced by `generate()`.
    ///
    /// Unlike the CPU engines, the pipelined engine samples on-device and drives
    /// output from a producer `Task`, so this sequence forwards an underlying
    /// `AsyncThrowingStream`. The producer records the `stopReason` directly.
    public struct GenerationSequence: InferenceOutputSequence {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        let base: AsyncThrowingStream<InferenceOutput, any Error>
        let stopReasonStore: StopReasonStore

        public var stopReason: StopReason? { stopReasonStore.stopReason }

        public func setStopReason(_ reason: StopReason) {
            stopReasonStore.set(reason)
        }

        public func makeAsyncIterator() -> Iterator {
            Iterator(base: base.makeAsyncIterator(), stopReasonStore: stopReasonStore)
        }
    }
}

extension CoreAIPipelinedEngine.GenerationSequence {
    public struct Iterator: AsyncIteratorProtocol {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        var base: AsyncThrowingStream<InferenceOutput, any Error>.AsyncIterator
        let stopReasonStore: StopReasonStore

        public mutating func next() async throws -> InferenceOutput? {
            do {
                return try await base.next()
            } catch is CancellationError {
                // The producer Task is independent and won't observe the
                // consumer's cancellation, so record it from the consumer side.
                stopReasonStore.set(.cancelled)
                throw CancellationError()
            } catch {
                stopReasonStore.set(.error)
                throw error
            }
        }
    }
}
