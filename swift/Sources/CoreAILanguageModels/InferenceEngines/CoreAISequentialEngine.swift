// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import CoreImage
import Foundation

// MARK: - Prefill Strategy

/// Determines the optimal prefill strategy based on prompt size.
enum PrefillStrategy {
    case chunked(chunkSize: Int)
    case wholeBatch
}

// MARK: - Core AI Sequential Engine

/// Sequential Core AI inference engine for text and vision-language models.
///
/// ## Model Contract
///
/// The decoder `.aimodel` has:
/// - **2 inputs**: token IDs (`input_ids`, Int32) or, for a vision-language model, token
///   embeddings (`inputs_embeds` / `in_embeddings`, Float16); plus `position_ids` (Int32). A text
///   decoder may also take `attn_mask` and `ngram_ids` (hashed n-gram row ids, computed from the
///   bundle's `language.ngram_hash` by ``NgramIdsInputHandler``)
/// - **1 output**: `logits` (Float16)
/// - **2+ states**: KV cache pair + optional persistent states (hybrid models), updated in-place
///
/// KV cache NDArrays start small (256 tokens) and grow dynamically with 2× expansion.
/// Passed as `states` on every forward pass; the model graph updates them in-place.
///
/// ## Vision-language models
///
/// Built from a separate-embedding `kind=vlm` bundle, the engine also owns a `VisionFrontEnd`
/// (vision encoder + projector) and an `EmbeddingsInputHandler` that runs `embed_tokens` on every
/// step and, on the multimodal prefill, scatter-merges the image embeddings over the image
/// placeholder tokens.
///
/// A multimodal request reuses the cached prefix up to its first image placeholder and prefills
/// the rest; its embeddings cover every placeholder in its tokens. A text-only request reuses the
/// cached prefix, images included, and throws when its tokens hold an image placeholder past that
/// prefix. A hybrid model with recurrent state replays the prompt from the start instead of
/// rewinding. Without vision components, the multimodal entry points throw.
public final class CoreAISequentialEngine: MultimodalInferenceEngine, IdempotentEngine, BatchedDecodeStep,
    @unchecked Sendable
{
    public typealias ConfigType = ModelConfig

    public var supportsLogits: Bool { true }
    public var vocabSize: Int { config.vocabSize }
    public var hasRecurrentState: Bool { session.hasNonTruncatableStates }
    public let config: ModelConfig

    // Core AI function handle
    private let function: InferenceFunction
    private let functionDescriptor: InferenceFunctionDescriptor

    // Optional prefill graph. Prefill chunks run here when the asset has it. It produces
    // no logits, so the last prompt token still goes through `function`.
    private let prefillFunction: InferenceFunction?

    // Ring capacity when a sliding-window (ring) KV state is present. `function` writes the
    // ring before attending, so a multi-token step past the ring would silently evict history
    // its earlier queries still need; `processTokenBatch` refuses it. Prefill chunks also
    // break at ring boundaries so no single ring write runs past the last slot.
    private let slidingRingCapacity: Int?

    // Whether the single-token fallback past the ring has been logged (see `runMainSteps`).
    private var loggedRingSingleSteps = false

    // I/O names from descriptor
    private let logitsName: String

    // Builds a new input handler for each session, so sessions never share its reusable buffers.
    // When the graph has an `attn_mask` input, the handler fills it as a composite extra. A
    // vision-language decoder gets an `EmbeddingsInputHandler`.
    private let makeInputHandler: () throws -> any SyncInputHandler

    // Vision encoder + projector, present for vision-language models.
    private let visionFrontEnd: VisionFrontEnd?

    // Whether the graph takes `ngram_ids`, which the per-session input handler computes from the
    // tokens it has run. The batched paths build their own inputs and refuse such a graph.
    private let takesNgramIds: Bool

    /// The vision configuration of a vision-language model, `nil` for a text model.
    public var visionConfig: VisionConfig? { visionFrontEnd?.visionConfig }

    /// Whether this engine accepts image and video input (built from a vision-language bundle).
    public var acceptsMultimodalInput: Bool { visionFrontEnd != nil }

    /// Retained to build per-session state handlers in `makeSessionState()`.
    private let options: EngineOptions

    /// Sampling behavior of the decode loop: normalized configurations, no soft cap.
    let samplingPolicy = SamplingPolicy(logitSoftcap: nil, normalizesSampling: true)

    // Per-request mutable state. The `generate()` shim owns one internal session and
    // reuses it across calls, preserving implicit prefix-cache reuse and reset(to:)
    // semantics. Idempotent callers pass their own session instead.
    private let session: GenerationSessionState

    /// Bytes held by the engine's own session: its KV cache and persistent states, and its logits
    /// buffer, estimated from their shapes and element sizes.
    package var estimatedSessionBytes: (states: Int, logitsScratch: Int) {
        (session.estimatedStateBytes, session.estimatedLogitsScratchBytes)
    }

    // The single-row logits buffer lives on each session (`GenerationSessionState.logitsScratch`).
    private let logitsDescriptor: NDArrayDescriptor

    // Ring buffer mode: handled by TokenInputHandler.useCompactPositionIds

    // Track processed tokens for incremental inference (delegated to the shim session).
    public var processedTokenCount: Int { session.processedTokenCount }

    /// The static batch size of the graph, read from the leading dimension of `input_ids`.
    ///
    /// A dynamic-batch graph reports 1 here, while `maxBatchCapacity` reports `Int.max` for it.
    package var declaredBatchSize: Int {
        guard let name = InputLayout.knownInputIdNames.first(where: functionDescriptor.inputNames.contains),
            case .ndArray(let desc) = functionDescriptor.inputDescriptor(of: name),
            let dim0 = desc.shape.first, dim0 > 0
        else { return 1 }
        return dim0
    }

    var maxBatchCapacity: Int {
        guard let name = InputLayout.knownInputIdNames.first(where: functionDescriptor.inputNames.contains),
            case .ndArray(let desc) = functionDescriptor.inputDescriptor(of: name),
            let dim0 = desc.shape.first
        else { return 1 }
        if dim0 > 1 { return dim0 }  // Static batch=N graph.
        if dim0 < 0 { return Int.max }  // Dynamic batch. The runtime enforces the exported maximum.
        return 1  // Single-batch graph.
    }

    /// True when the graph has an attention-mask input and a batch dimension above 1, static or
    /// dynamic, and no `ngram_ids` input (batched forwards refuse it).
    package var supportsBatching: Bool {
        !takesNgramIds
            && functionDescriptor.inputNames.contains(where: InputLayout.knownAttnMaskNames.contains)
            && maxBatchCapacity > 1
    }

    /// The prefix hit count of the most recent generation. With several sessions in use, this is
    /// the count of whichever session ran last.
    public private(set) var lastPrefixHitCount: Int = 0

    /// Whether a generation started by `generate(with:samplingConfiguration:inferenceOptions:)` is
    /// in flight. Generations on caller-supplied sessions are not counted.
    public var isBusy: Bool { session.tokenBox.isBusy }

    // MARK: - Init

    /// The vision and token-embedding assets of a separate-embedding vision-language bundle.
    struct VisionComponents {
        let visionModel: PreparedModel
        let embedModel: PreparedModel
        let visionConfig: VisionConfig
    }

    /// Checks the decoder's state count: a KV cache pair plus any number of persistent states.
    static func validateStateNames(_ stateNames: [String], outputNames: [String] = []) throws {
        guard stateNames.count >= 2 else {
            throw InferenceRuntimeError.invalidOutputType(
                "Expected at least 2 states (KV cache + optional persistent states), got \(stateNames.count): "
                    + "states=\(stateNames), outputs=\(outputNames)")
        }
    }

    init(
        config: ModelConfig,
        preparedModel: PreparedModel,
        options: EngineOptions = EngineOptions(),
        vision: VisionComponents? = nil
    ) async throws {
        self.config = config

        let modelLoadSignpost = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAICleanModelLoading",
            details: "Loading \(config.name) from prepared asset"
        )

        let model = preparedModel.model

        // Get function descriptor
        guard let descriptor = model.functionDescriptor(for: config.function) else {
            throw InferenceRuntimeError.genericError(
                "Cannot find function '\(config.function)' in model")
        }
        self.functionDescriptor = descriptor

        // Validate model architecture: 2 inputs (plus `attn_mask` and `ngram_ids` when present), 1+ output,
        // at least KV cache pair. Hybrid models may declare additional persistent fixed-shape states.
        let hasAttnMask = descriptor.inputNames.contains(where: InputLayout.knownAttnMaskNames.contains)
        let ngram = try NgramHasher.resolve(descriptor: descriptor, config: config.ngramHash)
        let expectedInputCount = 2 + (hasAttnMask ? 1 : 0) + (ngram != nil ? 1 : 0)
        guard descriptor.inputNames.count == expectedInputCount else {
            throw InferenceRuntimeError.invalidInputType(
                "Expected 2 inputs (plus attn_mask and ngram_ids when present), got \(descriptor.inputNames.count): "
                    + "\(descriptor.inputNames)")
        }
        self.takesNgramIds = ngram != nil
        guard descriptor.outputNames.count >= 1 else {
            throw InferenceRuntimeError.invalidOutputType(
                "Expected at least 1 output, got \(descriptor.outputNames.count): \(descriptor.outputNames)")
        }
        try Self.validateStateNames(descriptor.stateNames, outputNames: descriptor.outputNames)

        // Create state handlers from descriptor
        let stateHandlers = try StateHandlerFactory.createSyncHandlers(
            descriptor: descriptor,
            maxContextLength: config.maxContextLength,
            stateKinds: config.states,
            options: options
        )
        self.options = options
        self.slidingRingCapacity = stateHandlers.slidingRingCapacity
        self.session = GenerationSessionState(
            kvCache: stateHandlers.kvCache,
            additionalStates: stateHandlers.additionalStates,
            hasNonTruncatableStates: stateHandlers.hasNonTruncatableStates,
            ringCapacity: stateHandlers.slidingRingCapacity
        )

        // Load the prefill graph first: the input layout plans prefill on it only if it is loaded.
        self.prefillFunction = try loadPrefillGraph(
            from: model, matching: descriptor, mainName: config.function, policy: options.prefillGraphPolicy,
            weightBytes: preparedModel.weightBytes)
        if self.prefillFunction != nil {
            CLILogger.log("Found '\(prefillGraphFunctionName)' graph — prefill skips the LM head")
        }

        let logitsName: String
        if let vision {
            guard ngram == nil else {
                throw InferenceRuntimeError.invalidArgument(
                    "Vision-language decoders with an '\(NgramHasher.inputName)' input are not supported")
            }
            // Vision-language decoder: token embeddings in, from `embed_tokens` plus the image
            // scatter-merge in the input handler.
            // TODO: Support engine-managed sliding rings (compact position_ids, ring-bounded image prefill).
            guard stateHandlers.slidingRingCapacity == nil else {
                throw InferenceRuntimeError.invalidArgument(
                    "Vision-language decoders with an engine-managed sliding-window cache are not supported")
            }
            let names = try InputLayout.resolveEmbeddingsInputs(inputNames: descriptor.inputNames)
            logitsName = InputLayout.resolveLogitsName(from: descriptor.outputNames)

            guard case .ndArray(let embeddingsDesc) = descriptor.inputDescriptor(of: names.embeddings) else {
                throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(names.embeddings)'")
            }
            guard embeddingsDesc.scalarType == .float16 else {
                throw InferenceRuntimeError.invalidInputType(
                    "Only float16 '\(names.embeddings)' supported, got \(embeddingsDesc.scalarType)")
            }
            guard case .ndArray(let posIdsDesc) = descriptor.inputDescriptor(of: names.positionIds) else {
                throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(names.positionIds)'")
            }
            // embed_tokens may be named "main" or "embed_tokens" depending on the asset
            let embedModel = vision.embedModel.model
            let embedFunctionName =
                embedModel.functionDescriptor(for: "embed_tokens") != nil ? "embed_tokens" : "main"
            guard let embedDesc = embedModel.functionDescriptor(for: embedFunctionName) else {
                throw InferenceRuntimeError.functionNotFound("embed_tokens (tried 'embed_tokens' and 'main')")
            }
            guard let embedOutputName = embedDesc.outputNames.first,
                case .ndArray(let embedOutputDesc) = embedDesc.outputDescriptor(of: embedOutputName),
                embedOutputDesc.scalarType == .float16
            else {
                throw InferenceRuntimeError.invalidOutputType("Only float16 \(embedFunctionName) output supported")
            }
            guard let embedFn = try embedModel.loadFunction(named: embedFunctionName) else {
                throw InferenceRuntimeError.functionNotFound(embedFunctionName)
            }

            let imageTokenId = vision.visionConfig.imageTokenId
            self.makeInputHandler = {
                EmbeddingsInputHandler(
                    embeddingsInputName: names.embeddings,
                    positionIdsName: names.positionIds,
                    positionIdsDescriptor: posIdsDesc,
                    imageTokenId: imageTokenId,
                    embedFunction: embedFn,
                    embedFunctionDescriptor: embedDesc
                )
            }
            self.visionFrontEnd = try VisionFrontEnd(
                visionModel: vision.visionModel, visionConfig: vision.visionConfig)
        } else {
            let layout = try InputLayout.analyze(
                model: model, functionName: config.function, config: config,
                hasPrefillGraph: self.prefillFunction != nil,
                useCompactPositionIds: stateHandlers.isAllSlidingCache)

            logitsName = layout.logitsName
            let inputIdsName = layout.inputIdsName
            let positionIdsName = layout.positionIdsName

            // Create input handler from descriptors
            guard case .ndArray(let inputIdsDesc) = descriptor.inputDescriptor(of: inputIdsName) else {
                throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(inputIdsName)'")
            }
            guard case .ndArray(let posIdsDesc) = descriptor.inputDescriptor(of: positionIdsName) else {
                throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(positionIdsName)'")
            }

            // With an `attn_mask` input, the handler fills a single-row causal mask each step.
            // `decodeBatch` builds its own per-row masks and does not use this handler.
            let compactPositions = layout.positionPolicy == .compact
            let attnMaskName = layout.attnMaskName
            self.makeInputHandler = {
                var maskExtras: [CompositeInputHandler<TokenInputHandler>.ExtraInput] = []
                if let maskName = attnMaskName {
                    guard case .ndArray(let maskDesc) = descriptor.inputDescriptor(of: maskName) else {
                        throw InferenceRuntimeError.invalidInputType(
                            "Cannot get descriptor for '\(maskName)'")
                    }
                    maskExtras.append(
                        .init(name: maskName) { context in
                            makeAdditiveCausalMask(context: context, descriptor: maskDesc)
                        })
                }
                let tokenHandler = TokenInputHandler(
                    inputIdsName: inputIdsName,
                    positionIdsName: positionIdsName,
                    inputIdsDescriptor: inputIdsDesc,
                    positionIdsDescriptor: posIdsDesc,
                    useCompactPositionIds: compactPositions
                )
                let handler = CompositeInputHandler(base: tokenHandler, extras: maskExtras)
                guard let ngram else { return handler }
                return NgramIdsInputHandler(base: handler, hasher: ngram.hasher, descriptor: ngram.descriptor)
            }
            self.visionFrontEnd = nil
        }

        // Logits are read back as `LogitsScalarType` (Float16) without conversion. Exports cast
        // logits to float16 with `cast_logits_bfloat16_to_float16`.
        guard case .ndArray(let logitsDesc) = descriptor.outputDescriptor(of: logitsName) else {
            throw InferenceRuntimeError.invalidOutputType("Cannot get descriptor for '\(logitsName)'")
        }
        guard logitsDesc.scalarType == .float16 else {
            throw InferenceRuntimeError.unsupportedLogitsType(
                "Only float16 logits supported, got \(logitsDesc.scalarType). Re-export with logits cast to float16.")
        }
        self.logitsName = logitsName
        self.logitsDescriptor = logitsDesc

        CLILogger.log(
            "KV cache: capacity=\(stateHandlers.kvCache.currentCapacity), states=\(stateHandlers.kvCache.stateNames)"
        )
        if let additional = stateHandlers.additionalStates {
            CLILogger.log(
                "Additional persistent states: \(additional.stateNames.joined(separator: ", "))")
        }

        // Load inference function
        guard let fn = try model.loadFunction(named: config.function) else {
            throw InferenceRuntimeError.genericError(
                "Cannot load function '\(config.function)'")
        }
        self.function = fn

        InstrumentsProfiler.endCustomInterval(
            name: "CoreAICleanModelLoading",
            signpostID: modelLoadSignpost
        )

        CLILogger.log(
            "CoreAI clean engine initialized — inputs: \(descriptor.inputNames), outputs: \(descriptor.outputNames), states: \(descriptor.stateNames)"
        )

        // A session without a handler throws in `processTokenBatch`, so the default session needs one.
        self.session.inputHandler = try makeInputHandler()
    }

    /// Vision-language initializer from separate prepared assets for the vision encoder, the token
    /// embedding, and the embeddings-input decoder.
    ///
    /// - Parameters:
    ///   - config: VLM model configuration (decoder config + vision config)
    ///   - visionModel: Prepared model containing `encode_image` and `project` (or a fused `main`)
    ///   - embedModel: Prepared model containing `embed_tokens` (or `main`)
    ///   - llmModel: Prepared model containing the embeddings-input decoder
    ///   - options: Engine options including KV cache strategy
    @available(*, deprecated, message: "Use EngineFactory.createEngine(bundle:options:) with a kind=vlm bundle")
    public convenience init(
        config: VLMModelConfig,
        visionModel: PreparedModel,
        embedModel: PreparedModel,
        llmModel: PreparedModel,
        options: EngineOptions = EngineOptions()
    ) async throws {
        try await self.init(
            config: config.base,
            preparedModel: llmModel,
            options: options,
            vision: VisionComponents(
                visionModel: visionModel, embedModel: embedModel, visionConfig: config.visionConfig)
        )
    }

    /// Convenience initializer with direct model URL.
    public convenience init(
        config: ModelConfig,
        modelURL: URL,
        options: EngineOptions = EngineOptions()
    ) async throws {
        CLILogger.log("Loading CoreAI model asset from: \(modelURL.lastPathComponent)")
        let preparedModel = try await PreparedModel.prepare(at: modelURL)
        try await self.init(config: config, preparedModel: preparedModel, options: options)
    }

    // MARK: - Prefill Strategy

    private func selectPrefillStrategy(newTokenCount: Int) -> PrefillStrategy {
        // With a prefill graph, chunking is cheaper at any size: every chunk but the last
        // token skips the LM head, so there is no threshold to clear.
        if shouldChunkPrefill(
            tokenCount: newTokenCount,
            hasPrefillGraph: prefillFunction != nil,
            chunkThreshold: config.chunkThreshold)
        {
            return .chunked(chunkSize: config.prefillChunkSize)
        }
        return .wholeBatch
    }

    /// Run a prompt through the forward pass with the given prefill strategy, returning the
    /// logits of its last position.
    ///
    /// `chunked` runs a chunked prefill and returns last-position logits. `batch` runs one
    /// forward pass over a slice.
    static func lastPositionLogits(
        for tokens: ArraySlice<Int32>,
        strategy: PrefillStrategy,
        vocabSize: Int,
        chunked: (ArraySlice<Int32>, Int) async throws -> [LogitsScalarType],
        batch: (ArraySlice<Int32>) async throws -> [LogitsScalarType]
    ) async throws -> [LogitsScalarType] {
        switch strategy {
        case .chunked(let chunkSize):
            return try await chunked(tokens, chunkSize)
        case .wholeBatch:
            let allLogits = try await batch(tokens)
            return lastTokenLogits(from: allLogits, vocabSize: vocabSize)
        }
    }

    // MARK: - Token Batch Processing

    /// Process a batch of tokens in a single forward pass. Returns `[]` for `.none`, `[vocabSize]` for
    /// `.lastPosition`, and `[tokens.count × vocabSize]` for `.allPositions`.
    ///
    /// `imageEmbeddings` are scatter-merged over the batch's image placeholders (multimodal prefill
    /// on a vision-language model only).
    private func processTokenBatch(
        _ tokens: ArraySlice<Int32>, logits: LogitsRequest, imageEmbeddings: NDArray? = nil,
        sessionState: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        let batchSize = tokens.count
        guard batchSize > 0 else {
            throw InferenceRuntimeError.invalidState("Cannot process empty token batch")
        }

        try StateHandlerFactory.checkWriteFirstStep(
            offset: sessionState.processedTokenCount, queryLength: batchSize,
            ringCapacity: slidingRingCapacity)

        _ = try sessionState.kvCache.ensureCapacity(
            forContextLength: sessionState.processedTokenCount + batchSize)

        let batchSignpost = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAIClean Batch",
            details: "\(batchSize) tokens at position \(sessionState.processedTokenCount)"
        )

        let context = InputContext.dynamic(
            tokens: tokens, processedTokenCount: sessionState.processedTokenCount)
        guard var handler = sessionState.inputHandler else {
            throw InferenceRuntimeError.invalidState("session has no input handler")
        }
        let inputs: [String: NDArray]
        if let imageEmbeddings {
            guard var embeddingsHandler = handler as? EmbeddingsInputHandler else {
                throw InferenceRuntimeError.invalidState("image embeddings need an embeddings-input decoder")
            }
            inputs = try await embeddingsHandler.prepare(context, imageEmbeddings: imageEmbeddings)
            handler = embeddingsHandler
        } else {
            inputs = try await handler.prepare(context)
        }
        sessionState.inputHandler = handler  // Value type: store it back to keep its reusable buffers.

        // Reuse this session's logits buffer, and reallocate only when the step's token count changes.
        if sessionState.logitsScratchBatchSize != batchSize || sessionState.logitsScratch == nil {
            let resolvedLogitsDesc = logitsDescriptor.resolvingDynamicDimensions([1, batchSize, config.vocabSize])
            sessionState.logitsScratch = NDArray(descriptor: resolvedLogitsDesc)
            sessionState.logitsScratchBatchSize = batchSize
        }
        var logitsArray = sessionState.logitsScratch!

        // Bind states, build output views, and execute
        try await runWithStates(
            function: function,
            inputs: inputs,
            primary: sessionState.kvCache,
            secondary: sessionState.additionalStates,
            outputArray: &logitsArray,
            outputName: logitsName
        )
        sessionState.logitsScratch = logitsArray  // Store the handle back so the next step reuses it.

        let vocab = config.vocabSize
        let logitBuffer: [LogitsScalarType]
        switch logits {
        case .none:
            logitBuffer = []
        case .lastPosition:
            let lastRow = Self.logitsRows(
                logitsArray, count: 1, rowLength: vocab, firstOffset: (batchSize - 1) * vocab, rowStride: 0)
            logitBuffer = lastRow[0]
        case .allPositions:
            logitBuffer = readNDArray(logitsArray, as: LogitsScalarType.self, count: batchSize * vocab)
        }

        sessionState.processedTokenCount += batchSize

        InstrumentsProfiler.endCustomInterval(
            name: "CoreAIClean Batch",
            signpostID: batchSignpost
        )

        return logitBuffer
    }

    // MARK: - Batched decode

    /// Output of `lockstepBatchedGenerate`. `tokens` is `[N][generated]`, and a row that hit EOS is
    /// shorter and ends with the EOS token. Times are wall-clock seconds.
    package struct BatchedRunResult: Sendable {
        package let tokens: [[Int32]]
        package let prefillSeconds: Double
        package let decodeSeconds: Double
    }

    /// Throws for a vision-language decoder, whose graph takes embeddings, not token IDs, and for a
    /// graph with an `ngram_ids` input, which the batched paths don't build.
    private func requireBatchableDecoder() throws {
        guard visionFrontEnd == nil else {
            throw InferenceRuntimeError.invalidState(
                "Batched decode does not support vision-language models (\(config.name))")
        }
        guard !takesNgramIds else {
            throw InferenceRuntimeError.invalidState(
                "Batched decode does not support graphs with an '\(NgramHasher.inputName)' input (\(config.name))")
        }
    }

    /// Prefills and decodes `N` equal-length prompts in lockstep on a new batch=N session, sampling
    /// each row with its own entry in `configs`.
    ///
    /// A row that samples an EOS token stops collecting tokens but stays in the batch until every
    /// row is done. Pass an empty `eosTokenIds` to always generate `maxNewTokens` per row.
    ///
    /// The prompts are prefilled as one `decodeBatch` step on the decode graph, not through the
    /// chunked prefill path that `prefillPiece` uses. For rows at different cursors, use `prefillPiece`,
    /// `commitRow` and `decodeBatch` directly.
    package func lockstepBatchedGenerate(
        promptRows: [[Int32]],
        configs: [SamplingConfiguration],
        maxNewTokens: Int,
        eosTokenIds: Set<Int32>
    ) async throws -> BatchedRunResult {
        try requireBatchableDecoder()
        precondition(!promptRows.isEmpty && promptRows.count == configs.count)
        let n = promptRows.count
        let promptLen = promptRows[0].count
        precondition(
            promptRows.allSatisfy { $0.count == promptLen }, "lockstep requires equal-length rows")

        let batchSession = try makeSessionState(batchSize: n)
        _ = try batchSession.kvCache.ensureCapacity(forContextLength: promptLen + maxNewTokens)

        var gen = Array(repeating: [Int32](), count: n)
        var live = Array(repeating: true, count: n)

        let prefillStart = SuspendingClock.now
        var perRowLast = try await decodeBatch(
            tokensPerRow: promptRows,
            startPositions: Array(repeating: 0, count: n),
            session: batchSession)
        let prefillSeconds = (SuspendingClock.now - prefillStart).inSeconds

        let decodeStart = SuspendingClock.now
        for s in 0..<maxNewTokens {
            let toks = BatchedSampler.sample(
                rows: perRowLast,
                configurations: configs,
                histories: gen.map { ArraySlice($0) },
                steps: (0..<n).map { gen[$0].count })
            for b in 0..<n where live[b] {
                gen[b].append(toks[b])
                if eosTokenIds.contains(toks[b]) { live[b] = false }
            }
            if !live.contains(true) { break }
            perRowLast = try await decodeBatch(
                tokensPerRow: toks.map { [$0] },
                startPositions: Array(repeating: promptLen + s, count: n),
                session: batchSession)
        }
        let decodeSeconds = (SuspendingClock.now - decodeStart).inSeconds
        return BatchedRunResult(
            tokens: gen, prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds)
    }

    /// See ``BatchedDecodeStep`` for the contract and the admission pattern.
    func decodeBatch(
        tokensPerRow: [[Int32]],
        startPositions: [Int],
        session: GenerationSessionState
    ) async throws -> [[LogitsScalarType]] {
        let out = try await runBatchedForward(
            tokensPerRow: tokensPerRow, startPositions: startPositions, session: session)
        let n = tokensPerRow.count
        let q = tokensPerRow[0].count
        let vocab = config.vocabSize
        return Self.logitsRows(
            out, count: n, rowLength: vocab, firstOffset: (q - 1) * vocab, rowStride: q * vocab)
    }

    func allPositionLogits(
        tokensPerRow: [[Int32]],
        startPosition: Int,
        session: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        let n = tokensPerRow.count
        let out = try await runBatchedForward(
            tokensPerRow: tokensPerRow, startPositions: Array(repeating: startPosition, count: n),
            session: session)
        return readNDArray(out, as: LogitsScalarType.self, count: n * tokensPerRow[0].count * config.vocabSize)
    }

    /// Copies `count` rows of `rowLength` logits out of `array`. Row `b` starts at element
    /// `firstOffset + b * rowStride` in row-major order.
    private static func logitsRows(
        _ array: NDArray, count: Int, rowLength: Int, firstOffset: Int, rowStride: Int
    ) -> [[LogitsScalarType]] {
        let view = array.view(as: LogitsScalarType.self)
        let contiguous = view.withUnsafePointer { _, shape, strides in
            isContiguousRowMajor(shape: shape, strides: strides)
        }
        guard contiguous else {
            let total = firstOffset + (count - 1) * rowStride + rowLength
            let flat = readNDArray(array, as: LogitsScalarType.self, count: total)
            return (0..<count).map { b in
                let start = firstOffset + b * rowStride
                return Array(flat[start..<start + rowLength])
            }
        }
        return view.withUnsafePointer { pointer, _, _ in
            (0..<count).map { b in
                Array(UnsafeBufferPointer(start: pointer + firstOffset + b * rowStride, count: rowLength))
            }
        }
    }

    /// Runs one batched forward step and returns the logits output, `[N, q, vocab]`.
    private func runBatchedForward(
        tokensPerRow: [[Int32]],
        startPositions: [Int],
        session: GenerationSessionState
    ) async throws -> NDArray {
        guard !takesNgramIds else {
            throw InferenceRuntimeError.invalidState(
                "Batched decode does not support graphs with an '\(NgramHasher.inputName)' input (\(config.name))")
        }
        precondition(!tokensPerRow.isEmpty, "a batched forward requires at least one row")
        let n = tokensPerRow.count
        precondition(startPositions.count == n, "one start position per row")
        let q = tokensPerRow[0].count
        precondition(
            tokensPerRow.allSatisfy { $0.count == q }, "lockstep decode requires equal-length rows")
        let isRagged = !startPositions.allSatisfy { $0 == startPositions[0] }
        precondition(
            !isRagged || q == 1, "ragged (per-row) start positions require q == 1 (decode only)")

        let names = functionDescriptor.inputNames
        guard let inputIdsName = InputLayout.knownInputIdNames.first(where: names.contains),
            let positionIdsName = InputLayout.knownPositionIdNames.first(where: names.contains)
        else { throw InferenceRuntimeError.invalidState("missing input_ids/position_ids") }
        let maskName = InputLayout.knownAttnMaskNames.first(where: names.contains)
        guard case .ndArray(let idsDesc) = functionDescriptor.inputDescriptor(of: inputIdsName),
            case .ndArray(let posDesc) = functionDescriptor.inputDescriptor(of: positionIdsName)
        else { throw InferenceRuntimeError.invalidInputType("bad input descriptors") }
        var maskDesc: NDArrayDescriptor?
        if let maskName, case .ndArray(let d) = functionDescriptor.inputDescriptor(of: maskName) {
            maskDesc = d
        }
        if isRagged {
            guard maskName != nil, maskDesc != nil else {
                throw InferenceRuntimeError.invalidState(
                    "ragged decode needs an attn_mask graph input (export with --attention-mask batched)")
            }
            guard session.kvCache is RegionCopyable else {
                throw InferenceRuntimeError.invalidState(
                    "ragged decode requires a RegionCopyable KV cache")
            }
        }

        let vocab = config.vocabSize
        // Every row writes its new token at `writeSlot = max(startPositions)`. After the forward pass,
        // shorter rows are copied down to their own cursors. Equal cursors need no copy.
        let writeSlot = startPositions.max() ?? 0
        let seqLen = writeSlot + q

        // `BatchedInputBuilder` documents the flat buffer layouts. position_ids and the mask span the
        // whole key axis `seqLen`, not just the `q` new tokens.
        let idsFlat = BatchedInputBuilder.tokenIDs(rows: tokensPerRow)
        var ids = NDArray(descriptor: idsDesc.resolvingDynamicDimensions([n, q]))
        fillNDArray(&ids, as: Int32.self, count: n * q) { i in idsFlat[i] }

        let posFlat =
            isRagged
            ? BatchedInputBuilder.raggedDecodePositionIDs(cursors: startPositions)
            : BatchedInputBuilder.positionIDs(rowCount: n, startPos: writeSlot, queryLen: q)
        var pos = NDArray(descriptor: posDesc.resolvingDynamicDimensions([n, seqLen]))
        fillNDArray(&pos, as: Int32.self, count: n * seqLen) { i in posFlat[i] }

        var inputs: [String: NDArray] = [inputIdsName: ids, positionIdsName: pos]
        if let maskName, let maskDesc {
            let maskFlat =
                isRagged
                ? BatchedInputBuilder.raggedDecodeMask(cursors: startPositions)
                : BatchedInputBuilder.additiveCausalMask(
                    rowCount: n, startPos: writeSlot, queryLen: q)
            var mask = NDArray(descriptor: maskDesc.resolvingDynamicDimensions([n, 1, q, seqLen]))
            fillNDArray(&mask, as: Float16.self, count: n * q * seqLen) { i in maskFlat[i] }
            inputs[maskName] = mask
        }

        var out = NDArray(descriptor: logitsDescriptor.resolvingDynamicDimensions([n, q, vocab]))
        // The batch cache starts small, so grow it before the graph writes up to `seqLen`.
        _ = try session.kvCache.ensureCapacity(forContextLength: seqLen)
        try await runWithStates(
            function: function, inputs: inputs,
            primary: session.kvCache, secondary: session.additionalStates,
            outputArray: &out, outputName: logitsName)

        // Move each shorter row's new KV entry from `writeSlot` down to its own cursor.
        if isRagged, let region = session.kvCache as? RegionCopyable {
            for b in 0..<n where startPositions[b] < writeSlot {
                region.copyRegion(row: b, fromSeq: writeSlot, toSeq: startPositions[b])
            }
        }

        return out
    }

    /// Throws if this decoder can't prefill one row of a batch at a time: for vision-language decoders,
    /// assets without a prefill graph, caches that aren't NDArray-backed, and models with additional
    /// state (conv, recurrent or sliding window), which isn't stored per row.
    func requireRowWritableCache(_ session: GenerationSessionState) throws {
        try requireBatchableDecoder()
        guard prefillFunction != nil else {
            throw InferenceRuntimeError.invalidState(
                "batched prefill requires the '\(prefillGraphFunctionName)' graph, which this asset lacks or "
                    + "--prefill-graph did not load")
        }
        guard session.kvCache is GrowingNDArrayState else {
            throw InferenceRuntimeError.invalidState(
                "batched prefill requires an NDArray-backed (GrowingNDArrayState) KV cache")
        }
        if session.additionalStates != nil {
            throw InferenceRuntimeError.invalidState(
                "batched prefill does not yet support models with additional (conv/sliding) states")
        }
    }

    /// Why this engine can't serve requests in batches with prompts prefilled per row, or nil when it
    /// can. See ``requireRowWritableCache(_:)``.
    package var batchedPrefillUnsupportedReason: String? {
        do {
            try requireRowWritableCache(session)
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    /// Prefills `tokens` on the prefill graph, split into the engine's prefill chunks, so the decode
    /// graph keeps its decode shape. One-token chunks run on the decode graph instead: past position 0,
    /// a one-token query on the prefill graph can abort in MPSGraph ("Failed to resolve dynamic
    /// dimensions for memref.alloc"). No logits are read.
    func prefillPiece(_ tokens: ArraySlice<Int32>, scratch: GenerationSessionState) async throws {
        guard let prefillFn = prefillFunction else {
            throw InferenceRuntimeError.invalidState(
                "batched prefill requires the '\(prefillGraphFunctionName)' graph, which this asset lacks or "
                    + "--prefill-graph did not load")
        }
        var remaining = tokens
        for size in prefillChunkSizes(
            tokenCount: tokens.count, chunkSize: config.prefillChunkSize, heldBack: 0,
            startOffset: scratch.processedTokenCount, ringCapacity: slidingRingCapacity)
        {
            let chunk = remaining.prefix(size)
            remaining = remaining.dropFirst(size)
            if chunk.count > 1 {
                try await encodePrefillChunk(chunk, using: prefillFn, sessionState: scratch)
            } else {
                _ = try await processTokenBatch(chunk, logits: .none, sessionState: scratch)
            }
        }
    }

    func commitRow(
        _ row: Int, from scratch: GenerationSessionState, count: Int, session: GenerationSessionState
    ) throws {
        guard let target = session.kvCache as? GrowingNDArrayState,
            let source = scratch.kvCache as? GrowingNDArrayState
        else {
            throw InferenceRuntimeError.invalidState(
                "commitRow requires NDArray-backed (GrowingNDArrayState) KV caches")
        }
        guard count <= scratch.processedTokenCount else {
            throw InferenceRuntimeError.invalidState(
                "commitRow of \(count) positions from a scratch holding \(scratch.processedTokenCount)")
        }
        _ = try target.ensureCapacity(forContextLength: count)
        target.copyRowPrefix(from: source, toRow: row, count: count)
    }

    /// Run one prefill chunk on the prefill graph: KV cache writes only, no logits.
    private func encodePrefillChunk(
        _ tokens: ArraySlice<Int32>, using prefillFn: InferenceFunction,
        sessionState: GenerationSessionState
    ) async throws {
        let batchSize = tokens.count
        _ = try sessionState.kvCache.ensureCapacity(
            forContextLength: sessionState.processedTokenCount + batchSize)

        let context = InputContext.dynamic(
            tokens: tokens, processedTokenCount: sessionState.processedTokenCount)
        guard var handler = sessionState.inputHandler else {
            throw InferenceRuntimeError.invalidState("session has no input handler")
        }
        let inputs = try await handler.prepare(context)
        sessionState.inputHandler = handler  // Value type: store it back to keep its reusable buffers.

        try await runWithStatesNoOutputs(
            function: prefillFn,
            inputs: inputs,
            primary: sessionState.kvCache,
            secondary: sessionState.additionalStates)

        sessionState.processedTokenCount += batchSize
    }

    // MARK: - Chunked Prefill

    private func processChunkedPrompt(
        tokens: ArraySlice<Int32>,
        chunkSize: Int,
        sessionState: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        // The prefill graph produces no logits, so hold the final token back for
        // `function`: it is the one whose logits seed sampling. Without one, nothing is
        // held back and the trailing chunk carries the logits.
        let heldBack = prefillHeldBackTokens(hasPrefillGraph: prefillFunction != nil)

        // Without a prefill graph every chunk runs on write-first `main`; past a sliding ring
        // only single-token steps are correct there.
        if prefillFunction == nil, slidingRingCapacity != nil {
            let logits = try await runMainSteps(
                tokens, chunkSize: chunkSize, keepAllLogits: false, sessionState: sessionState)
            return lastTokenLogits(from: logits, vocabSize: config.vocabSize)
        }

        let chunkSignpost = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAIClean Chunked Prefill",
            details: "\(tokens.count) tokens, chunkSize \(chunkSize)"
        )
        defer {
            InstrumentsProfiler.endCustomInterval(
                name: "CoreAIClean Chunked Prefill",
                signpostID: chunkSignpost
            )
        }

        return try await runChunkedPrefill(
            tokens: tokens,
            chunkSize: chunkSize,
            heldBack: heldBack,
            vocabSize: config.vocabSize,
            startOffset: sessionState.processedTokenCount,
            ringCapacity: slidingRingCapacity
        ) { chunk, isHeldBack in
            // Held-back tail (and every chunk when there is no prefill graph) runs through
            // `main` for logits; earlier chunks fill the KV cache via the prefill graph.
            if !isHeldBack, let prefillFn = self.prefillFunction {
                try await self.encodePrefillChunk(chunk, using: prefillFn, sessionState: sessionState)
                return []
            }
            return try await self.processTokenBatch(chunk, logits: .lastPosition, sessionState: sessionState)
        }
    }

    /// Process tokens in chunks, returning ALL position logits (not just last token).
    /// Used for batched PPL evaluation where every position's logits are needed.
    func processChunkedPromptAllLogits(
        tokens: ArraySlice<Int32>,
        chunkSize: Int,
        sessionState: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        try await runMainSteps(tokens, chunkSize: chunkSize, keepAllLogits: true, sessionState: sessionState)
    }

    /// Run `tokens` through `main` in steps from `mainGraphStepSizes`, returning every
    /// position's logits (`keepAllLogits`) or just the last step's.
    private func runMainSteps(
        _ tokens: ArraySlice<Int32>,
        chunkSize: Int,
        keepAllLogits: Bool,
        sessionState: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        let startOffset = sessionState.processedTokenCount
        if let ring = slidingRingCapacity, chunkSize > 1, startOffset + tokens.count > ring,
            !loggedRingSingleSteps
        {
            loggedRingSingleSteps = true
            CLILogger.log(
                "Sliding-window model: positions past the \(ring)-slot ring run one token per "
                    + "step on 'main' to keep logits correct (slower)")
        }

        var logits: [LogitsScalarType] = []
        var remaining = tokens
        for size in mainGraphStepSizes(
            tokenCount: tokens.count, chunkSize: chunkSize, startOffset: startOffset,
            ringCapacity: slidingRingCapacity)
        {
            let end = remaining.startIndex + size
            let stepLogits = try await processTokenBatch(
                remaining[remaining.startIndex..<end], logits: keepAllLogits ? .allPositions : .lastPosition,
                sessionState: sessionState)
            if keepAllLogits {
                logits.append(contentsOf: stepLogits)
            } else {
                logits = stepLogits
            }
            remaining = remaining[end...]
        }
        return logits
    }

    // MARK: - Multimodal Prefill

    /// Run the multimodal prefill: embed `tokens`, scatter-merge the image embeddings over their
    /// placeholders, and run the decoder, in one forward pass.
    ///
    /// - Parameters:
    ///   - embeddedInput: Image or video embeddings from `encodeImage` / `encodeVideo`
    ///   - tokens: The unprocessed tokens, holding every image placeholder
    /// - Returns: Logits for the last token (shape: [vocabSize])
    private func multimodalPrefill(
        embeddedInput: InputEmbeddings,
        tokens: ArraySlice<Int32>,
        sessionState: GenerationSessionState
    ) async throws -> [LogitsScalarType] {
        let prefillSignpost = InstrumentsProfiler.beginCustomInterval(
            name: "CoreAIVLM Prefill",
            details: "\(tokens.count) tokens"
        )
        defer {
            InstrumentsProfiler.endCustomInterval(
                name: "CoreAIVLM Prefill",
                signpostID: prefillSignpost
            )
        }

        CLILogger.log("VLM prefill: \(tokens.count) tokens")

        return try await processTokenBatch(
            tokens, logits: .lastPosition, imageEmbeddings: embeddedInput.embeddings, sessionState: sessionState)
    }

    // MARK: - Generate (primary API)

    /// Shim over the idempotent generate path: drives generation on the engine's single
    /// internal session, preserving today's implicit prefix-cache reuse and reset(to:)
    /// semantics for existing callers.
    public func generate(
        with input: [TokenId],
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        try await generate(
            with: input,
            sessionState: session,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions
        )
    }

    // MARK: - Multimodal (MultimodalInferenceEngine)

    /// The vision front end, or an error for an engine built without vision components.
    private func requireVisionFrontEnd() throws -> VisionFrontEnd {
        guard let visionFrontEnd else {
            throw InferenceRuntimeError.invalidState(
                "\(config.name) has no vision encoder: image and video input need a vision-language bundle")
        }
        return visionFrontEnd
    }

    /// Encode an image into embeddings for the decoder (see `VisionFrontEnd.encodeImage`).
    ///
    /// The image placeholder positions are resolved at `generate()` time by scanning the tokens
    /// for the image token.
    ///
    /// - Parameter url: URL to the image file (JPEG, PNG, HEIC, etc.)
    public func encodeImage(at url: URL) async throws -> InputEmbeddings {
        _ = try requireVisionFrontEnd()
        return try await encodeImage(cgImage: ImagePreprocessor.loadCGImage(contentsOf: url))
    }

    public func encodeImage(cgImage: CGImage) async throws -> InputEmbeddings {
        try await requireVisionFrontEnd().encodeImage(cgImage: cgImage)
    }

    /// Encode video frames into concatenated embeddings (see `VisionFrontEnd.encodeVideo`).
    public func encodeVideo(_ video: VideoInput) async throws -> InputEmbeddings {
        try await requireVisionFrontEnd().encodeVideo(video)
    }

    /// Generate tokens from a token sequence with embedded image regions, on the engine's
    /// internal session.
    ///
    /// Reuses the cached prefix up to the first image placeholder. The prefill embeds the remaining
    /// tokens, scatter-merges `input` over their image placeholders, and runs the decoder; later steps
    /// decode token by token. `input` holds the embeddings of every image placeholder in `tokens`.
    public func generate(
        with input: InputEmbeddings,
        tokens: [TokenId],
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        try await generate(
            with: input,
            tokens: tokens,
            sessionState: session,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions
        )
    }

    // MARK: - Lifecycle

    public func cancel() async throws {
        session.tokenBox.cancelActive()
    }

    public func reset(to tokenIndex: Int) async throws {
        precondition(
            tokenIndex >= 0 && tokenIndex <= session.processedTokenCount,
            "reset(to: \(tokenIndex)) out of range [0, \(session.processedTokenCount)]")
        if let refusal = Self.resetRefusal(
            to: tokenIndex, processed: session.processedTokenCount,
            hasNonTruncatableStates: session.hasNonTruncatableStates, ringCapacity: slidingRingCapacity)
        {
            throw refusal
        }
        session.tokenBox.cancelActive()
        internalReset(to: tokenIndex, sessionState: session)
    }

    /// Why `reset(to: target)` refuses, or nil when it can rewind there.
    static func resetRefusal(
        to target: Int, processed: Int, hasNonTruncatableStates: Bool, ringCapacity: Int?
    ) -> InferenceRuntimeError? {
        if target != 0 && hasNonTruncatableStates {
            return .invalidState(
                "Partial reset is not supported for hybrid models with recurrent state. "
                    + "Use reset(to: 0) and replay the prefix.")
        }
        if !StateHandlerFactory.ringRewindIsSafe(from: processed, to: target, ringCapacity: ringCapacity) {
            return .invalidState(
                "Partial reset to \(target) would read sliding-ring slots that have been "
                    + "overwritten. Use reset(to: 0) and replay the prefix.")
        }
        return nil
    }

    /// Internal reset without cancelling the active generation token.
    /// Used by `reset(to:)` and the prefix-cache routing in `generate(with:sessionState:)`.
    func internalReset(to tokenIndex: Int, sessionState: GenerationSessionState) {
        let resetSpan = InstrumentsProfiler.beginReset(engine: "CoreAIClean")
        if tokenIndex == 0 {
            sessionState.processedTokenCount = 0
            sessionState.cursor.history.clear()
            sessionState.store.reset()
        } else {
            sessionState.processedTokenCount = tokenIndex
            sessionState.cursor.history.truncate(to: tokenIndex)
        }
        resetSpan.end()
    }

    @available(*, deprecated, message: "No-op: the engine holds nothing that needs cleanup.")
    public func cleanup() {
        let cleanupSpan = InstrumentsProfiler.beginCleanup(engine: "CoreAIClean")
        CLILogger.log("CoreAI clean engine cleanup complete")
        cleanupSpan.end()
    }

    /// Vision-language models run one dummy token through `embed_tokens` and the decoder, then
    /// reset. Text models do nothing.
    public func warmup(queryLength _: Int, sampling _: SamplingConfiguration?) async throws {
        guard visionFrontEnd != nil else { return }
        _ = try await processTokenBatch([Int32(1)][...], logits: .none, sessionState: session)
        internalReset(to: 0, sessionState: session)
    }

    // MARK: - Helpers
}

// MARK: - Idempotent Engine Conformance

extension CoreAISequentialEngine {
    /// Mint a fresh, independent per-request state (fresh KV cache + empty history).
    package func makeSessionState() throws -> GenerationSessionState {
        try makeSessionState(batchSize: 1)
    }

    /// Creates a session whose KV cache has `batchSize` rows. A `batchSize` above 1 needs a graph
    /// with `maxBatchCapacity >= batchSize`.
    func makeSessionState(batchSize: Int) throws -> GenerationSessionState {
        let stateHandlers = try StateHandlerFactory.createSyncHandlers(
            descriptor: functionDescriptor,
            maxContextLength: config.maxContextLength,
            stateKinds: config.states,
            options: options,
            batchSize: batchSize)
        let session = GenerationSessionState(
            kvCache: stateHandlers.kvCache,
            additionalStates: stateHandlers.additionalStates,
            hasNonTruncatableStates: stateHandlers.hasNonTruncatableStates,
            ringCapacity: stateHandlers.slidingRingCapacity)
        session.inputHandler = try makeInputHandler()
        return session
    }

    /// Drive generation over the caller-supplied state instead of engine-owned state.
    package func generate(
        with input: [TokenId],
        sessionState: GenerationSessionState,
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        try startGeneration(
            input: input,
            embeddedInput: nil,
            sessionState: sessionState,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions)
    }

    /// Multimodal generation over the caller-supplied session.
    package func generate(
        with embeddedInput: InputEmbeddings,
        tokens: [TokenId],
        sessionState: GenerationSessionState,
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        _ = try requireVisionFrontEnd()
        return try startGeneration(
            input: tokens,
            embeddedInput: embeddedInput,
            sessionState: sessionState,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions)
    }

    private func startGeneration(
        input: [TokenId],
        embeddedInput: InputEmbeddings?,
        sessionState: GenerationSessionState,
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) throws -> GenerationSequence {
        // Implicit prefix caching against the session history. A fresh session reports a hit count of 0.
        let plan = try Self.generationResetPlan(
            tokens: input,
            commonPrefix: sessionState.cursor.history.resolve(input: input).commonPrefix,
            isMultimodal: embeddedInput != nil,
            embeddedTokenCount: embeddedInput?.tokenCount,
            imageTokenId: visionConfig?.imageTokenId,
            historyCount: sessionState.cursor.history.count,
            historyTokens: sessionState.cursor.history.tokens,
            processedTokenCount: sessionState.processedTokenCount,
            hasNonTruncatableStates: sessionState.hasNonTruncatableStates,
            ringCapacity: slidingRingCapacity)

        // Cancel an earlier generation on this session only. Other sessions keep running.
        sessionState.tokenBox.cancelActive()
        if let resetTo = plan.resetTo {
            internalReset(to: resetTo, sessionState: sessionState)
        }
        sessionState.lastPrefixHitCount = plan.prefixHitCount
        lastPrefixHitCount = plan.prefixHitCount

        let token = GenerationToken()
        sessionState.tokenBox.install(token)
        return GenerationSequence(
            engine: self,
            input: input,
            embeddedInput: embeddedInput,
            sessionState: sessionState,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions,
            generationToken: token
        )
    }

    /// Prefix-cache plan for a request of `tokens` whose first `commonPrefix` match the session
    /// history. `imageTokenId` is `nil` for a text model.
    ///
    /// A vision-language session cuts the match at the first image placeholder for a multimodal
    /// request before running `prefixResetPlan`. A text-only request throws when `tokens` hold
    /// an image placeholder at or past the position it resumes from, since that image is not in
    /// the KV cache. A request also throws when it would resume partway through a cached image, and
    /// a multimodal request throws when its placeholders after the resume point don't match
    /// `embeddedTokenCount`. All checks run before the session is touched.
    static func generationResetPlan(
        tokens: [Int32],
        commonPrefix: Int,
        isMultimodal: Bool,
        embeddedTokenCount: Int? = nil,
        imageTokenId: Int32?,
        historyCount: Int,
        historyTokens: [Int32] = [],
        processedTokenCount: Int,
        hasNonTruncatableStates: Bool,
        ringCapacity: Int? = nil
    ) throws -> (resetTo: Int?, prefixHitCount: Int) {
        var plan: (resetTo: Int?, prefixHitCount: Int) = (nil, 0)
        if historyCount > 0 || processedTokenCount > 0 {
            let effectivePrefix =
                if let imageTokenId, isMultimodal {
                    reusablePrefix(commonPrefix: commonPrefix, tokens: tokens, imageTokenId: imageTokenId)
                } else {
                    commonPrefix
                }
            plan = prefixResetPlan(
                commonPrefix: effectivePrefix, historyCount: historyCount,
                processedTokenCount: processedTokenCount, inputCount: tokens.count,
                hasNonTruncatableStates: hasNonTruncatableStates, ringCapacity: ringCapacity)
        }
        guard let imageTokenId else { return plan }
        let resumeAt = plan.resetTo ?? processedTokenCount
        if resumeAt > 0, resumeAt < historyTokens.count,
            historyTokens[resumeAt - 1] == imageTokenId, historyTokens[resumeAt] == imageTokenId
        {
            throw InferenceRuntimeError.requestRefused(
                "The prompt matches the cached history only partway through an image, at position \(resumeAt). "
                    + "Its image placeholders must match the cached image's.")
        }
        let newPlaceholders = tokens.dropFirst(resumeAt).count(where: { $0 == imageTokenId })
        if !isMultimodal, newPlaceholders > 0 {
            throw InferenceRuntimeError.requestRefused(
                "The prompt has image placeholder tokens from position \(resumeAt) on that are not in the KV cache. "
                    + "Pass the image with generate(with:tokens:samplingConfiguration:inferenceOptions:).")
        }
        if let embeddedTokenCount, newPlaceholders != embeddedTokenCount {
            throw InferenceRuntimeError.requestRefused(
                "The prompt has \(newPlaceholders) image placeholder tokens from position \(resumeAt) on, "
                    + "but the embeddings cover \(embeddedTokenCount).")
        }
        return plan
    }

    // TODO: Share prefix cutting and scatter-merge with StaticShapeEngine+Multimodal.
    /// The length of the history match a multimodal request reuses: `commonPrefix`, cut at the
    /// first image placeholder in `tokens`. Placeholder tokens are the same for every image, so a
    /// match past one says nothing about the image behind it. The request's own embeddings cover
    /// every placeholder from there on.
    static func reusablePrefix(commonPrefix: Int, tokens: [Int32], imageTokenId: Int32) -> Int {
        tokens.prefix(commonPrefix).firstIndex(of: imageTokenId) ?? commonPrefix
    }

    /// Pure decision for the implicit prefix-cache routing in `generate(with:sessionState:)`.
    ///
    /// Given the common-prefix length resolved against the session history and the
    /// current cursor state, decides how far to rewind the KV cache and what to
    /// report as the prefix hit count. `resetTo == nil` means no reset is needed.
    ///
    /// On divergence (`commonPrefix < inputCount` and shorter than the cached
    /// history/cursor), rewinds to `commonPrefix` so the shared prefix stays in the
    /// KV cache, falling back to a full reset (`0`) when `commonPrefix == 0`, the
    /// session has non-truncatable recurrent state, or a sliding-window ring has
    /// wrapped past `commonPrefix`.
    static func prefixResetPlan(
        commonPrefix: Int,
        historyCount: Int,
        processedTokenCount: Int,
        inputCount: Int,
        hasNonTruncatableStates: Bool,
        ringCapacity: Int? = nil
    ) -> (resetTo: Int?, prefixHitCount: Int) {
        guard historyCount > 0 || processedTokenCount > 0 else {
            return (nil, 0)
        }
        if hasNonTruncatableStates {
            // Hybrid model: recurrent state can't be partially rewound.
            // Full reset and replay the entire prompt.
            if commonPrefix < historyCount || commonPrefix < processedTokenCount || processedTokenCount >= inputCount {
                return (0, 0)
            }
            return (nil, 0)
        } else if commonPrefix < inputCount && (commonPrefix < historyCount || commonPrefix < processedTokenCount) {
            // Divergence (or unrecorded trailing steps): rewind to the shared prefix when safe.
            guard commonPrefix > 0,
                StateHandlerFactory.ringRewindIsSafe(
                    from: processedTokenCount, to: commonPrefix, ringCapacity: ringCapacity)
            else {
                return (0, 0)
            }
            return (commonPrefix, commonPrefix)
        } else if processedTokenCount >= inputCount {
            // All input tokens match history: rewind one token so prefill reseeds sampling.
            let target = Swift.max(0, commonPrefix - 1)
            guard
                StateHandlerFactory.ringRewindIsSafe(
                    from: processedTokenCount, to: target, ringCapacity: ringCapacity)
            else {
                // The ring has overwritten slots the rewound position reads: replay.
                return (0, 0)
            }
            return (target, commonPrefix)
        } else {
            return (nil, commonPrefix)
        }
    }
}

extension CoreAISequentialEngine {
    /// Async sequence of `InferenceOutput` produced by `generate()`.
    public struct GenerationSequence: InferenceOutputSequence {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        let engine: CoreAISequentialEngine
        let input: [CoreAISequentialEngine.TokenId]
        let embeddedInput: InputEmbeddings?
        let sessionState: GenerationSessionState
        let samplingConfiguration: SamplingConfiguration
        let inferenceOptions: InferenceOptions
        let generationToken: GenerationToken

        /// Shared with the iterator so the caller can read why generation ended.
        let stopReasonStore = StopReasonStore()

        public var stopReason: StopReason? { stopReasonStore.stopReason }

        public func setStopReason(_ reason: StopReason) {
            stopReasonStore.set(reason)
        }

        public func makeAsyncIterator() -> Iterator {
            Iterator(
                engine: engine,
                input: input,
                embeddedInput: embeddedInput,
                sessionState: sessionState,
                samplingConfiguration: samplingConfiguration,
                inferenceOptions: inferenceOptions,
                stopReasonStore: stopReasonStore,
                generationToken: generationToken
            )
        }
    }
}

extension CoreAISequentialEngine.GenerationSequence {
    public final class Iterator: AsyncIteratorProtocol {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        private let engine: CoreAISequentialEngine
        private let sessionState: GenerationSessionState
        private let generationToken: GenerationToken
        private var loop: DecodeLoop

        // Pre-computed logits for batched forcedContinuation evaluation.
        // When non-nil, next() yields from this buffer instead of running inference.
        private var batchedLogitsBuffer: [[LogitsScalarType]]?

        // Image embeddings to merge on the first step; cleared once used.
        private var embeddedInput: InputEmbeddings?

        init(
            engine: CoreAISequentialEngine,
            input: [CoreAISequentialEngine.TokenId],
            embeddedInput: InputEmbeddings?,
            sessionState: GenerationSessionState,
            samplingConfiguration: SamplingConfiguration,
            inferenceOptions: InferenceOptions,
            stopReasonStore: StopReasonStore,
            generationToken: GenerationToken
        ) {
            self.engine = engine
            self.sessionState = sessionState
            self.generationToken = generationToken
            self.embeddedInput = embeddedInput
            self.loop = DecodeLoop(
                input: input,
                samplingConfiguration: samplingConfiguration,
                samplingPolicy: engine.samplingPolicy,
                inferenceOptions: inferenceOptions,
                maxContextLength: engine.config.maxContextLength,
                stopReasonStore: stopReasonStore,
                generationToken: generationToken,
                release: { [sessionState] in sessionState.tokenBox.clearIfActive(generationToken) }
            )
        }

        deinit {
            sessionState.tokenBox.clearIfActive(generationToken)
        }

        public func next() async throws -> InferenceOutput? {
            guard loop.shouldContinue() else { return nil }

            // Fast path: batched forcedContinuation with logits.
            // All tokens were processed in one prefill; yield pre-computed logits.
            if let buffer = batchedLogitsBuffer {
                let logits = buffer[loop.step]
                let token = loop.forcedContinuation![loop.step]
                loop.step += 1
                if loop.step >= loop.maxTokens {
                    loop.stopReasonStore.setIfUnset(.maxTokens)
                    loop.finish()
                }
                return InferenceOutput(tokenId: token, logits: logits)
            }

            // First call with forcedContinuation + logits: batch-process all tokens at once.
            // Vision-language decoders score one forced token per step instead: a row of their
            // batched prefill can depend on the tokens after it.
            if let forced = loop.forcedContinuation, loop.returnsLogits, loop.step == 0, engine.visionFrontEnd == nil {
                return try await batchedForcedContinuation(forced)
            }

            return try await loop.decodeStep { inputTokens in
                guard sessionState.processedTokenCount < inputTokens.count else {
                    throw InferenceRuntimeError.invalidState("No new tokens to process")
                }

                let oldProcessedCount = sessionState.processedTokenCount
                let newTokens = inputTokens[sessionState.processedTokenCount...]
                let logitBuffer: [LogitsScalarType]
                if let embedded = embeddedInput {
                    // Multimodal prefill in one forward pass. The new tokens hold every image
                    // placeholder: prefix reuse stops at the first one.
                    logitBuffer = try await engine.multimodalPrefill(
                        embeddedInput: embedded, tokens: newTokens, sessionState: sessionState)
                    embeddedInput = nil
                } else {
                    logitBuffer = try await CoreAISequentialEngine.lastPositionLogits(
                        for: newTokens,
                        strategy: engine.selectPrefillStrategy(newTokenCount: newTokens.count),
                        vocabSize: engine.config.vocabSize,
                        chunked: { tokens, chunkSize in
                            try await engine.processChunkedPrompt(
                                tokens: tokens, chunkSize: chunkSize, sessionState: sessionState)
                        },
                        batch: { tokens in
                            try await engine.runMainSteps(
                                tokens, chunkSize: tokens.count, keepAllLogits: false, sessionState: sessionState)
                        }
                    )
                }

                // Update history with newly processed tokens
                let processedSlice = inputTokens[oldProcessedCount..<sessionState.processedTokenCount]
                sessionState.cursor.history.append(contentsOf: processedSlice)
                return logitBuffer
            }
        }

        /// Process the uncached prompt tokens plus every forced token in one prefill, buffer the
        /// logits that predict each forced token, and yield the first.
        private func batchedForcedContinuation(
            _ forced: [CoreAISequentialEngine.TokenId]
        ) async throws -> InferenceOutput {
            let inputTokens = loop.inputTokens
            let cached = sessionState.processedTokenCount
            guard cached < inputTokens.count else {
                throw InferenceRuntimeError.invalidState("No new tokens to process")
            }
            let newTokens = (inputTokens + forced)[cached...]
            let vocabSize = engine.config.vocabSize

            let allLogits: [LogitsScalarType]
            let strategy = engine.selectPrefillStrategy(newTokenCount: newTokens.count)
            switch strategy {
            case .chunked(let chunkSize):
                allLogits = try await engine.processChunkedPromptAllLogits(
                    tokens: newTokens, chunkSize: chunkSize, sessionState: sessionState)
            case .wholeBatch:
                allLogits = try await engine.processChunkedPromptAllLogits(
                    tokens: newTokens, chunkSize: newTokens.count, sessionState: sessionState)
            }

            // Row `r` of `allLogits` predicts the token after position `cached + r`; keep the rows
            // that predict each forced token.
            // TODO: Unit-test the row offset with `cached > 0`; in-tree callers always reset first.
            let firstRow = inputTokens.count - 1 - cached
            var buffer: [[LogitsScalarType]] = []
            for i in 0..<forced.count {
                let offset = (firstRow + i) * vocabSize
                let endOffset = offset + vocabSize
                guard endOffset <= allLogits.count else {
                    throw InferenceRuntimeError.invalidState(
                        "Batched logits underflow at position \(i): need \(endOffset), got \(allLogits.count)")
                }
                buffer.append(Array(allLogits[offset..<endOffset]))
            }
            batchedLogitsBuffer = buffer

            sessionState.cursor.history.append(contentsOf: newTokens)

            // Yield first result
            let logits = buffer[loop.step]
            let token = forced[loop.step]
            loop.step += 1
            return InferenceOutput(tokenId: token, logits: logits)
        }
    }
}
