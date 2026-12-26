// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import CoreAIShared
import Foundation
import Synchronization
import Tokenizers

// MARK: - Server Configuration

struct ServerConfig: Sendable {
    let modelName: String
    let defaultMaxTokens: Int
    let defaultTemperature: Double
    let defaultTopP: Double?
    let defaultTopK: Int?
    let defaultMinP: Double?
    /// Default `reasoning_effort` applied when a request omits it. `nil` leaves the template default.
    /// `--no-thinking` folds into this as `none`, which sets `enable_thinking:false` in the template.
    let defaultReasoningEffort: String?
    let supportsLogprobs: Bool
    let maxContextLength: Int
    let vocabSize: Int?
    let additionalEosTokenIds: Set<Int32>
    let maxQueueDepth: Int
    /// The longest a chat request may hold its slot, from acquiring it; nil for no limit
    /// (`--request-timeout`).
    var requestTimeout: Duration? = nil
    /// Whether a slow non-streamed reply pads with spaces so a hang-up cancels it (`--pad-slow-replies`).
    var padsSlowReplies = false
    /// Whether each tool call block's text and the calls read from it go to stderr (`--log-tool-call-text`).
    var logsToolCallText = false
}

// MARK: - Server Stats

final class ServerStats: @unchecked Sendable {
    private let lock = Mutex<State>(State())

    private struct State {
        var totalRequests: Int = 0
        var totalPromptTokens: Int = 0
        var totalGenTokens: Int = 0
        var totalPromptSeconds: Double = 0
        var totalGenSeconds: Double = 0
        var totalSeconds: Double = 0
        var totalToolCalls: Int = 0
        var lastPrintTime: ContinuousClock.Instant = .now
        var requestsSinceLastPrint: Int = 0
    }

    func record(
        promptTokens: Int, genTokens: Int, promptSeconds: Double, genSeconds: Double, totalSeconds: Double,
        toolCalls: Int = 0
    ) {
        let shouldPrint = lock.withLock { s -> Bool in
            s.totalRequests += 1
            s.totalPromptTokens += promptTokens
            s.totalGenTokens += genTokens
            s.totalPromptSeconds += promptSeconds
            s.totalGenSeconds += genSeconds
            s.totalSeconds += totalSeconds
            s.totalToolCalls += toolCalls
            s.requestsSinceLastPrint += 1

            let elapsed = ContinuousClock.now - s.lastPrintTime
            if elapsed > .seconds(60) && s.requestsSinceLastPrint > 0 {
                s.lastPrintTime = .now
                s.requestsSinceLastPrint = 0
                return true
            }
            return false
        }

        if shouldPrint {
            printSummary()
        }
    }

    func printSummary() {
        let s = lock.withLock { $0 }
        let avgGenTokPerSec = s.totalGenSeconds > 0 ? Double(s.totalGenTokens) / s.totalGenSeconds : 0
        let avgPromptTokPerSec = s.totalPromptSeconds > 0 ? Double(s.totalPromptTokens) / s.totalPromptSeconds : 0
        let overhead = s.totalSeconds - s.totalPromptSeconds - s.totalGenSeconds
        let toolLine = s.totalToolCalls > 0 ? "\nTool calls: \(s.totalToolCalls)" : ""

        print(
            """

            Server Stats (\(s.totalRequests) requests):
            ==================================================
            Prefill:    \(s.totalPromptTokens) tokens, \(String(format: "%.1f", s.totalPromptSeconds))s (\(String(format: "%.1f", avgPromptTokPerSec)) tok/s)
            Generation: \(s.totalGenTokens) tokens, \(String(format: "%.1f", s.totalGenSeconds))s (\(String(format: "%.1f", avgGenTokPerSec)) tok/s)
            Overhead:   \(String(format: "%.1f", overhead))s (\(String(format: "%.1f", overhead / Double(max(1, s.totalRequests))))s/req)\(toolLine)
            ==================================================
            """)
    }

    func buildResponse(
        prefixHitRate: Double, prefixHits: Int, prefixMisses: Int,
        totalToolCalls: Int, topTools: [ToolCallStat]
    ) -> ServerStatsResponse {
        let s = lock.withLock { $0 }
        return ServerStatsResponse(
            totalRequests: s.totalRequests,
            totalPromptTokens: s.totalPromptTokens,
            totalGenTokens: s.totalGenTokens,
            avgPrefillTokPerSec: s.totalPromptSeconds > 0 ? Double(s.totalPromptTokens) / s.totalPromptSeconds : 0,
            avgDecodeTokPerSec: s.totalGenSeconds > 0 ? Double(s.totalGenTokens) / s.totalGenSeconds : 0,
            prefixHitRate: prefixHitRate,
            prefixHits: prefixHits,
            prefixMisses: prefixMisses,
            totalToolCalls: totalToolCalls,
            topTools: topTools.isEmpty ? nil : topTools
        )
    }
}

// MARK: - Server State

final class ServerState: @unchecked Sendable {
    let engine: any InferenceEngine
    let tokenizer: any Tokenizer
    let config: ServerConfig
    let stats = ServerStats()
    let queue: RequestQueue
    let toolCallDetection: ToolCallDetection?
    /// The tool-call open marker's token ID, banned for `tool_choice` "none"; nil when the model has no
    /// single-token marker.
    let toolCallOpenMarkerTokenId: Int32?
    let thinkingFormat: ThinkTagParser.Format
    /// Whether the chat template handles the `developer` role itself (its source mentions it), so a
    /// `developer` message reaches it as `developer` instead of `system`.
    let templateKnowsDeveloperRole: Bool
    /// Stable identifier for the backend configuration, echoed on responses as
    /// `system_fingerprint`. Reproducible outputs (same `seed` + prompt) are only
    /// guaranteed while this value is unchanged; it changes when output-affecting
    /// configuration (model, engine, batch size, context length, sampling defaults) changes. The
    /// batch size is part of it because batched decoding sums in a different order, so the same
    /// seed can give slightly different logits.
    let systemFingerprint: String
    /// The shared engine as a multimodal engine and the model's vision config, nil for a model that
    /// does not accept image input. Requests with images run on it on the `.fallbackBatchOne` lane.
    let vision: (engine: any MultimodalInferenceEngine, config: VisionConfig)?
    /// Scheduler for the batched lane and completions scoring, and the model config for each
    /// `SchedulerSession`. Nil when batched serving is off.
    private let batchServing: (scheduler: BatchScheduler, modelConfig: ModelConfig)?
    private var batchScheduler: BatchScheduler? { batchServing?.scheduler }

    /// What the process holds against the device's recommendation: reported in /ready, and checked
    /// whenever a request is granted its access, so a request that queued before the process went
    /// past the line is refused too.
    private let memoryGuard: DeviceMemoryGuard?
    private let _state = Mutex<InternalState>(InternalState())

    private struct InternalState {
        var lastSessionID: String? = nil
        var lastPromptTokens: [Int32] = []
        var prefixHits: Int = 0
        var prefixMisses: Int = 0
        var toolCallCounts: [String: Int] = [:]
        var totalToolCalls: Int = 0
        // TODO: Keep image embeddings in an in-memory content-addressed store that sessions share.
        /// Embeddings of the images of a session's last completed request.
        var sessionImages: (sessionID: String, embeddings: [ImageKey: InputEmbeddings])? = nil
    }

    init(
        engine: any InferenceEngine,
        tokenizer: any Tokenizer,
        config: ServerConfig,
        visionConfig: VisionConfig? = nil,
        batchServing: (scheduler: BatchScheduler, modelConfig: ModelConfig)? = nil,
        memoryGuard: DeviceMemoryGuard? = nil,
        templateKnowsDeveloperRole: Bool = false
    ) {
        self.memoryGuard = memoryGuard
        self.engine = engine
        if let visionConfig, let multimodal = engine as? any MultimodalInferenceEngine,
            multimodal.acceptsMultimodalInput
        {
            self.vision = (multimodal, visionConfig)
        } else {
            self.vision = nil
        }
        self.tokenizer = tokenizer
        self.config = config
        self.queue = RequestQueue(maxDepth: config.maxQueueDepth)
        let toolCallDetection = detectToolCallFormat(using: tokenizer)
        self.toolCallDetection = toolCallDetection
        self.toolCallOpenMarkerTokenId = toolCallDetection?.openMarkerTokenId(in: tokenizer)
        self.thinkingFormat = detectThinkingFormat(using: tokenizer)
        self.templateKnowsDeveloperRole = templateKnowsDeveloperRole
        self.systemFingerprint = Self.makeSystemFingerprint(
            config: config, engine: engine, batchSize: batchServing?.scheduler.maxConcurrent ?? 1)
        self.batchServing = batchServing
    }

    /// Token ids that end a row in the scheduler: the tokenizer's EOS id and
    /// `config.additionalEosTokenIds`. Stop sequences are not included.
    private var schedulerStopTokenIds: Set<Int32> {
        var ids = Set<Int32>()
        if let eos = tokenizer.eosTokenId { ids.insert(Int32(eos)) }
        ids.formUnion(config.additionalEosTokenIds.map { Int32($0) })
        return ids
    }

    /// Returns the engine for one request on `lane`. Call once per request.
    ///
    /// - `.batched`: a new `SchedulerSession` over the batch scheduler, or the shared engine when
    ///   batched serving is off.
    /// - `.fallbackBatchOne`: the shared engine. With a batch scheduler running, hold the access from
    ///   `acquireAccess(lane:)` while using it.
    func engineForRequest(lane: BatchServingLane) -> any InferenceEngine {
        switch lane {
        case .batched:
            guard let batchServing else { return engine }
            return SchedulerSession(
                sink: batchServing.scheduler, config: batchServing.modelConfig,
                stopTokenIds: schedulerStopTokenIds)
        case .fallbackBatchOne:
            return engine
        }
    }

    /// Waits for and returns the access a request on `lane` holds while it uses the engine.
    ///
    /// - Single-slot permit from `queue`: on every lane except `.batched` with a scheduler that
    ///   supports continuous batching.
    /// - `ExclusiveEngineLease`: on `.fallbackBatchOne` when `batchScheduler` is set. The batch
    ///   does not step while the lease is held.
    ///
    /// Throws `ServerError.queueFull` when the queue is full, `CancellationError` when the task
    /// is cancelled while waiting for the permit, and ``MemoryRefusal`` when the process is past the
    /// device's memory recommendation once the access is granted, having released it.
    ///
    /// Pass the same lane here and to `engineForRequest(lane:)`, and release the access when the
    /// request is done:
    ///
    /// ```swift
    /// let lane = BatchServingRouter.lane(hasResponseSchema: outputSchema != nil, hasImages: hasImages)
    /// let access = try await state.acquireAccess(lane: lane)
    /// defer { access.release() }
    /// let engine = state.engineForRequest(lane: lane)
    /// ```
    func acquireAccess(lane: BatchServingLane) async throws -> RequestAccess {
        let permit = needsServerPermit(lane: lane) ? try await queue.acquire() : nil
        let lease = lane == .fallbackBatchOne ? try await batchScheduler?.acquireExclusiveAccess() : nil
        return try admittedForMemory(RequestAccess(permit: permit, lease: lease))
    }

    /// Scheduler that scores completion prompts in batches, or nil when batched serving is off.
    var scoringScheduler: BatchScheduler? { batchScheduler }

    /// Waits for and returns the single-slot permit for a scoring request, with no engine lease.
    /// Throws `ServerError.queueFull` when the queue is full, `CancellationError` when the task
    /// is cancelled while waiting, and ``MemoryRefusal`` as ``acquireAccess(lane:)`` does.
    func acquireScoringAccess() async throws -> RequestAccess {
        try admittedForMemory(RequestAccess(permit: try await queue.acquire(), lease: nil))
    }

    /// `access`, unless the process is past the device's memory recommendation: then releases it and
    /// throws ``MemoryRefusal``. The engine's prefix cache goes first, since it is only a cache.
    private func admittedForMemory(_ access: RequestAccess) throws -> RequestAccess {
        guard var reason = memoryGuard?.refusalReason() else { return access }
        // A second reading under the line, or a cache that gave memory back, earns a fresh check.
        let excess = memoryGuard?.excess() ?? 0
        if excess == 0 || engine.shedPrefixCache(atLeast: excess) > 0 {
            guard let still = memoryGuard?.refusalReason() else { return access }
            reason = still
        }
        access.release()
        throw MemoryRefusal(reason: reason)
    }

    /// True when a request on `lane` needs the single-slot permit: every lane except `.batched`
    /// with a scheduler that supports continuous batching.
    private func needsServerPermit(lane: BatchServingLane) -> Bool {
        switch lane {
        case .batched:
            return !(batchScheduler?.supportsContinuousBatching ?? false)
        case .fallbackBatchOne:
            return true
        }
    }

    /// Deterministic FNV-1a hash of a canonical config descriptor. Deterministic (not
    /// Swift's per-process-seeded `Hasher`) so two identical launches produce the same
    /// fingerprint and a config change produces a different one.
    private static func makeSystemFingerprint(
        config: ServerConfig, engine: any InferenceEngine, batchSize: Int
    ) -> String {
        let descriptor = [
            config.modelName,
            String(describing: type(of: engine)),
            "batch=\(batchSize)",
            "ctx=\(config.maxContextLength)",
            "t=\(config.defaultTemperature)",
            "k=\(config.defaultTopK.map { "\($0)" } ?? "nil")",
            "p=\(config.defaultTopP.map { "\($0)" } ?? "nil")",
            "mp=\(config.defaultMinP.map { "\($0)" } ?? "nil")",
        ].joined(separator: "|")
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in descriptor.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01b3
        }
        return "fp_" + String(hash, radix: 16)
    }

    var supportsToolCalling: Bool { toolCallDetection != nil }

    /// Input modalities the model accepts besides text.
    var modalities: Modalities { Modalities(vision: vision != nil) }

    /// Whether a reply in `mode` is parsed for tool calls with the model's markers: `mode` is `auto` (at
    /// least one tool, `tool_choice` "auto" or absent) and the model has a tool call format. A forced
    /// `tool_choice` reply is constrained JSON and is read by `forcedToolCalls(in:)` instead. Streaming
    /// or not, so the two return the same calls.
    func parsesToolCalls(in mode: ToolCallMode) -> Bool {
        toolCallDetection != nil && mode.parsesToolCalls
    }

    /// The tool call format that ends a reasoning block in `mode` as well as the close, whenever its
    /// reply is parsed for calls. A reasoning model can write its call before it closes the block, and
    /// only text outside reasoning reaches the tool call parser.
    func reasoningExitMarker(in mode: ToolCallMode) -> ThinkTagParser.ExitMarker? {
        ThinkTagParser.ExitMarker.forToolCalls(toolCallDetection, offered: parsesToolCalls(in: mode))
    }

    /// A tool call parser for a reply in `mode`, or nil when it is not parsed for tool calls. `tools` are the
    /// request's: their parameter schemas decide how an argument the model writes as text is read. With
    /// `--log-tool-call-text`, each block is logged under `requestID`.
    func makeToolCallParser(in mode: ToolCallMode, tools: [ToolDefinition]?, requestID: String) -> ToolCallParser? {
        guard parsesToolCalls(in: mode), let detection = toolCallDetection else { return nil }
        let argumentTypes = ToolArgumentTypes(
            schemas: (tools ?? []).map { tool in
                (name: tool.function.name, parametersJSON: tool.function.parameters.flatMap(Self.encodedSchema))
            })
        var onBlock: (@Sendable (ToolCallParser.Block) -> Void)? = nil
        if config.logsToolCallText {
            onBlock = { @Sendable block in logToolCallBlock(block, requestID: requestID) }
        }
        return ToolCallParser(
            openMarker: detection.openMarker,
            closeMarker: detection.closeMarker,
            format: detection.format,
            argumentTypes: argumentTypes,
            onBlock: onBlock
        )
    }

    /// A tool's `parameters` schema as JSON, or nil when it does not encode.
    private static func encodedSchema(_ schema: JSONValue) -> Data? {
        try? JSONEncoder().encode(schema)
    }

    /// Prepare engine for a new request. Returns the number of prefix tokens reused.
    func prepareForRequest(sessionID: String?, promptTokens: [Int32]) async -> Int {
        // Recurrent-state models (SSM/hybrid) cannot reuse a token prefix: the
        // engine full-resets and replays the whole prompt on any rewind. Skip the
        // prefix-reuse fast path entirely and count it as a miss for honest stats.
        if engine.hasRecurrentState {
            _state.withLock { $0.prefixMisses += 1 }
            return 0
        }

        let action = _state.withLock { s -> PrepareAction in
            guard let sid = sessionID, sid == s.lastSessionID else {
                s.lastSessionID = sessionID
                s.lastPromptTokens = []
                s.prefixMisses += 1
                return .reset
            }

            let cached = s.lastPromptTokens
            var match = 0
            let limit = min(cached.count, promptTokens.count)
            while match < limit && cached[match] == promptTokens[match] {
                match += 1
            }

            if match == 0 {
                s.prefixMisses += 1
                return .reset
            }

            s.prefixHits += 1
            return .reuse(prefixLength: match)
        }

        switch action {
        case .reset:
            return 0
        case .reuse(let prefixLength):
            return prefixLength
        }
    }

    /// Record the tokens that were processed (call after generate completes).
    func recordPromptTokens(_ tokens: [Int32]) {
        _state.withLock { $0.lastPromptTokens = tokens }
    }

    /// Image embeddings cached for `sessionID`; empty for a request with no session ID or of
    /// another session, whose embeddings this drops.
    func cachedImageEmbeddings(sessionID: String?) -> [ImageKey: InputEmbeddings] {
        _state.withLock { s in
            guard let sessionID, s.sessionImages?.sessionID == sessionID else {
                s.sessionImages = nil
                return [:]
            }
            return s.sessionImages?.embeddings ?? [:]
        }
    }

    /// Replaces the cached image embeddings with those of `sessionID`'s completed request.
    func recordImageEmbeddings(_ embeddings: [ImageKey: InputEmbeddings], sessionID: String?) {
        _state.withLock { $0.sessionImages = sessionID.map { ($0, embeddings) } }
    }

    /// Record tool calls made in a response.
    func recordToolCalls(_ names: [String]) {
        _state.withLock { s in
            s.totalToolCalls += names.count
            for name in names {
                s.toolCallCounts[name, default: 0] += 1
            }
        }
    }

    /// Stats snapshot for /v1/stats endpoint.
    func statsSnapshot() -> ServerStatsResponse {
        let s = _state.withLock { s in
            (
                prefixHits: s.prefixHits, prefixMisses: s.prefixMisses,
                toolCallCounts: s.toolCallCounts, totalToolCalls: s.totalToolCalls
            )
        }
        let hitTotal = s.prefixHits + s.prefixMisses
        let hitRate = hitTotal > 0 ? Double(s.prefixHits) / Double(hitTotal) : 0
        let topTools = s.toolCallCounts.sorted { $0.value > $1.value }.prefix(5)
            .map { ToolCallStat(name: $0.key, count: $0.value) }
        return stats.buildResponse(
            prefixHitRate: hitRate, prefixHits: s.prefixHits, prefixMisses: s.prefixMisses,
            totalToolCalls: s.totalToolCalls, topTools: topTools)
    }

    private enum PrepareAction {
        case reset
        case reuse(prefixLength: Int)
    }

    /// Memory held by the single-request and batch sessions, or nil when the engine keeps no session
    /// the server can size.
    private func estimatedMemory() -> ReadyResponse.EstimatedMemory? {
        let single = (engine as? CoreAISequentialEngine)?.estimatedSessionBytes
        let batch = batchScheduler?.estimatedSessionBytes
        guard single != nil || batch != nil else { return nil }
        let megabyte = 1024.0 * 1024.0
        return ReadyResponse.EstimatedMemory(
            kvCacheMB: Double(single?.states ?? 0) / megabyte,
            batchKVCacheMB: batch.map { Double($0.states) / megabyte },
            logitsScratchMB: Double((single?.logitsScratch ?? 0) + (batch?.logitsScratch ?? 0)) / megabyte)
    }

    /// Readiness snapshot for /ready endpoint.
    ///
    /// `status` is `"refusing"` while new requests get 503 for memory, `"ready"` otherwise;
    /// `deviceMemory` reports the figures and the refusal from one measurement.
    func readySnapshot() -> ReadyResponse {
        let memory = memoryGuard?.check()
        let occupancy = batchScheduler?.occupancy
        let busy = queue.isActive || (occupancy?.active ?? 0) > 0
        let usedTokens = engine.processedTokenCount
        let maxTokens = config.maxContextLength
        let utilization = maxTokens > 0 ? Double(usedTokens) / Double(maxTokens) : 0
        return ReadyResponse(
            status: memory?.refusal == nil ? "ready" : "refusing",
            model: config.modelName,
            maxContextLength: maxTokens,
            busy: busy,
            cache: .init(
                usedTokens: usedTokens,
                maxTokens: maxTokens,
                utilization: utilization
            ),
            toolCalling: supportsToolCalling,
            modalities: modalities,
            estimatedMemory: estimatedMemory(),
            deviceMemory: memory.map { memory in
                let megabyte = 1024.0 * 1024.0
                return .init(
                    metalAllocatedMB: Double(memory.snapshot.allocated) / megabyte,
                    recommendedMB: Double(memory.snapshot.recommended) / megabyte,
                    footprintMB: Double(memory.snapshot.footprint) / megabyte,
                    mappedMB: Double(memory.snapshot.mapped) / megabyte,
                    refusing: memory.refusal)
            },
            batching: batchScheduler.map { scheduler in
                .init(
                    concurrentRequests: scheduler.maxConcurrent, active: occupancy?.active ?? 0,
                    queued: occupancy?.queued ?? 0)
            }
        )
    }

    /// Request values over server defaults. Throws `ServerError.badRequest` on the first out-of-range
    /// value; temperature 0 is greedy, which ignores the rest.
    func makeSamplingConfig(
        temperature: Double?,
        topP: Double?,
        topK: Int?,
        minP: Double?,
        seed: UInt64? = nil,
        frequencyPenalty: Double? = nil,
        presencePenalty: Double? = nil,
        logitBias: [Int32: Float]? = nil
    ) throws -> SamplingConfiguration {
        let temp = temperature ?? config.defaultTemperature
        let hasAdditiveProcessing =
            (frequencyPenalty ?? 0) != 0 || (presencePenalty ?? 0) != 0 || !(logitBias?.isEmpty ?? true)
        if temp == 0 {
            // Greedy: additive penalties and the logit bias still shift the argmax, so build a
            // full temperature-0 config carrying them rather than dropping to bare `.greedy`.
            guard hasAdditiveProcessing else { return .greedy }
            if let error = SamplingConfiguration.parameterError(
                0, frequencyPenalty: frequencyPenalty, presencePenalty: presencePenalty)
            {
                throw ServerError.badRequest(error.message(naming: error.parameter.requestField))
            }
            return SamplingConfiguration(
                temperature: 0,
                seed: seed,
                frequencyPenalty: frequencyPenalty,
                presencePenalty: presencePenalty,
                logitBias: logitBias
            )
        }
        let topK = topK ?? config.defaultTopK
        let topP = topP ?? config.defaultTopP
        let minP = minP ?? config.defaultMinP
        if let error = SamplingConfiguration.parameterError(
            temp, topK, topP, minP, frequencyPenalty: frequencyPenalty, presencePenalty: presencePenalty)
        {
            throw ServerError.badRequest(error.message(naming: error.parameter.requestField))
        }
        return SamplingConfiguration(
            temperature: temp,
            topK: topK,
            topP: topP,
            minP: minP,
            seed: seed,
            frequencyPenalty: frequencyPenalty,
            presencePenalty: presencePenalty,
            logitBias: logitBias
        )
    }
}

extension SamplingParameterError.Parameter {
    /// The OpenAI request field that carries this parameter.
    fileprivate var requestField: String {
        switch self {
        case .temperature: "temperature"
        case .topK: "top_k"
        case .topP: "top_p"
        case .minP: "min_p"
        case .repetitionPenalty: "repetition_penalty"
        case .repetitionPenaltyWindow: "repetition_penalty_window"
        case .frequencyPenalty: "frequency_penalty"
        case .presencePenalty: "presence_penalty"
        case .backend: "sampler"
        }
    }
}

// MARK: - Request ID Generator

enum RequestID {
    private static let counter = Mutex<Int>(0)

    static func next() -> String {
        let n = counter.withLock { val -> Int in
            val += 1
            return val
        }
        return "coreai-\(n)"
    }
}

/// Single-slot permit and engine lease a request holds while it uses the engine. Either can be nil.
/// `release()` can be called more than once, and the permit and lease also release on deinit.
/// A request refused because the process is past the device's memory recommendation. The server
/// answers 503 `out_of_memory` with `Retry-After`; the refusal clears once the process is back under.
struct MemoryRefusal: Error, CustomStringConvertible {
    let reason: String
    var description: String { reason }
}

final class RequestAccess: Sendable {
    private let permit: QueuePermit?
    private let lease: ExclusiveEngineLease?

    init(permit: QueuePermit?, lease: ExclusiveEngineLease?) {
        self.permit = permit
        self.lease = lease
    }

    func release() {
        lease?.release()
        permit?.release()
    }
}

/// Writes `block` to stderr as one line of JSON (`--log-tool-call-text`).
private func logToolCallBlock(_ block: ToolCallParser.Block, requestID: String) {
    guard let line = toolCallBlockLogLine(block, requestID: requestID) else { return }
    FileHandle.standardError.write(Data((line + "\n").utf8))
}

/// `block` as a log line: the request, then JSON with the text the model wrote, whether its close marker ended
/// it, and the calls read from it with their arguments.
func toolCallBlockLogLine(_ block: ToolCallParser.Block, requestID: String) -> String? {
    let calls: [[String: String]] = block.calls.compactMap { event in
        switch event {
        case .toolCall(_, let name, let argsJSON): ["name": name, "arguments": argsJSON]
        case .text: nil
        }
    }
    let record: [String: Any] = ["closed": block.isClosed, "text": block.text, "calls": calls]
    guard
        let data = try? JSONSerialization.data(
            withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes]),
        let json = String(data: data, encoding: .utf8)
    else { return nil }
    return "[\(requestID)] tool call block: \(json)"
}
