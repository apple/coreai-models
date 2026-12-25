// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import FoundationModels
import Synchronization
import Tokenizers

/// FoundationModels Adoption for Core AI inference engines.
///
/// Wraps any `InferenceEngine` (pipelined, sequential, or static-shape) and exposes it
/// through the FoundationModels `LanguageModel` protocol. It uses the modern `tokenSequence()`
/// API for efficient streaming token generation.
/// ## Engine Selection
/// The engine type is determined by `EngineFactory` based on model structure:
/// - **Pipelined**: GPU-accelerated with pipeline-depth-matched buffering (fastest for GPU models)
/// - **Sequential**: CPU-based synchronous execution (fallback)
/// - **Static-shape**: Neural Engine optimized for chunked static models
///
/// ## Usage
/// ```swift
/// let model = try await CoreAILanguageModel(resourcesAt: url)  // .lazy by default
/// print(model.estimatedSizeOnDiskBytes ?? 0)
/// try await model.load()                                       // optional; respond auto-loads
/// let session = LanguageModelSession(model: model)
/// // ... generate ...
/// model.unload()
/// ```
public struct CoreAILanguageModel: LanguageModel {
    public enum LoadMode: Sendable {
        case lazy
        case eager
    }

    // MARK: - Properties

    private let url: URL
    private let variant: String?
    private let kvCacheStrategy: KVCacheStrategy
    private let prefillChunkSizeConfig: Int?
    private let prefillChunkThresholdConfig: Int?
    fileprivate let samplingConfig: SamplingConfiguration
    /// A set of optional overrides for sampling options.
    public let samplingOverrides = SamplingOverrides()
    fileprivate let bundle: LanguageModelBundle
    fileprivate let tokenizer: any Tokenizer
    fileprivate let thinkingFormat: ThinkTagParser.Format
    fileprivate let toolCallDetection: ToolCallDetection?
    /// How past tool calls and results reach the template: the requested mode, and what it resolved to.
    fileprivate let toolHistoryMode: ToolHistoryMode
    fileprivate let toolHistory: ToolHistoryRendering
    private let supportsToolCalling: Bool
    fileprivate let supportsReasoning: Bool
    fileprivate let resources: ModelResources
    /// All EOS-like token IDs beyond the tokenizer's main `eosTokenId`, resolved at init: the
    /// turn-ending IDs the tokenizer files mark (e.g. Gemma's `<end_of_turn>`), the bundle's
    /// `eos_token_ids` minus the main `eosTokenId` (e.g. Gemma 4's `<|tool_response>`), and this
    /// model's agentic `<|eot|>` when present. The base-vocab `<|im_end|>` is not stored here;
    /// `runtimeStopTokens` adds it at generation time.
    fileprivate let additionalEosTokenIds: Set<Int32>
    /// Most whitespace characters allowed between two JSON tokens in schema-guided generation from
    /// this model; nil when unlimited.
    fileprivate let maxWhitespaceCount: Int?

    // MARK: - Protocol Requirements

    public typealias Executor = CoreAIExecutor

    public var capabilities: LanguageModelCapabilities {
        var caps: [LanguageModelCapabilities.Capability] = []
        if supportsToolCalling { caps.append(.toolCalling) }
        if supportsReasoning { caps.append(.reasoning) }
        if isGuidedGenerationSupported { caps.append(.guidedGeneration) }
        return LanguageModelCapabilities(caps)
    }

    public var executorConfiguration: CoreAIExecutor.Configuration {
        CoreAIExecutor.Configuration(
            url: url,
            variant: variant,
            kvCacheStrategy: kvCacheStrategy,
            modelIdentifier: bundle.name,
            samplingConfig: samplingConfig,
            vocabSize: bundle.vocabSize,
            prefillChunkSize: prefillChunkSizeConfig,
            prefillChunkThreshold: prefillChunkThresholdConfig,
            toolHistory: toolHistoryMode
        )
    }

    // MARK: - Initialization

    /// Creates a model from a resource bundle on disk.
    ///
    /// ```swift
    /// let model = try await CoreAILanguageModel(resourcesAt: url)             // lazy
    /// let model = try await CoreAILanguageModel(resourcesAt: url, mode: .eager)
    /// ```
    ///
    /// - Parameter url: URL to the model bundle directory.
    /// - Parameter mode: When to load the engine. Defaults to `.lazy`. With
    ///   `.eager`, the tokenizer and engine load concurrently
    /// - Parameter variant: Engine variant override: "coreai-sequential", "coreai-pipelined" or
    ///   "static-shape". Nil for auto-detect from model structure.
    /// - Parameter kvCacheStrategy: KV cache memory strategy. Defaults to
    ///   `.auto` (256-token initial size for dynamic models). Pass
    ///   `.fixedSize` to pre-allocate at full `maxContextLength`.
    /// - Parameter prefillChunkSize: Tokens per prefill chunk, or `nil`
    ///   to use the model metadata or engine default.
    /// - Parameter prefillChunkThreshold: Minimum prompt tokens to trigger
    ///   chunking, or `nil` to use the model metadata or engine default.
    /// - Parameter maxWhitespaceCount: Most whitespace characters the grammar allows between
    ///   two JSON tokens during schema-guided generation. Defaults to
    ///   ``ConstrainedGenerationSession/defaultMaxWhitespaceCount``; `nil` for no limit. The limit
    ///   ends a model that keeps choosing whitespace after the last value, and does not change
    ///   output that stays within it.
    /// - Parameter toolHistory: How past tool calls and results reach the chat template, as `llm-server`'s
    ///   `--tool-history`. Defaults to `.auto`; `.template` leaves the template's own rendering.
    /// - Throws: If the asset bundle is invalid or the tokenizer fails to load.
    ///   With `.eager`, also throws on engine-creation failure.
    public init(
        resourcesAt url: URL,
        mode: LoadMode = .lazy,
        variant: String? = nil,
        kvCacheStrategy: KVCacheStrategy = .auto,
        prefillChunkSize: Int? = nil,
        prefillChunkThreshold: Int? = nil,
        maxWhitespaceCount: Int? = ConstrainedGenerationSession.defaultMaxWhitespaceCount,
        toolHistory: ToolHistoryMode = .auto
    ) async throws {
        let bundle = try LanguageModelBundle(at: url)
        let configuration = CoreAIExecutor.Configuration(
            url: url,
            variant: variant,
            kvCacheStrategy: kvCacheStrategy,
            modelIdentifier: bundle.name,
            samplingConfig: .greedy,
            vocabSize: bundle.vocabSize,
            prefillChunkSize: prefillChunkSize,
            prefillChunkThreshold: prefillChunkThreshold,
            toolHistory: toolHistory
        )
        let resources = ModelResources.shared(for: configuration)

        async let engineLoad: Void = {
            if mode == .eager { try await resources.loadResources() }
        }()

        let tokenizer = try await InstrumentsProfiler.profile(
            InstrumentsProfiler.beginTokenizerLoad(id: bundle.tokenizer)
        ) {
            try await bundle.loadTokenizer()
        }

        try await engineLoad
        self.init(
            configuration: configuration, bundle: bundle, tokenizer: tokenizer,
            resources: resources, maxWhitespaceCount: maxWhitespaceCount)
    }

    /// A model on `resources`. The executor a session builds from ``executorConfiguration`` finds
    /// the resources registered for that configuration, which is how tests run on a mock engine.
    init(
        configuration: CoreAIExecutor.Configuration,
        bundle: LanguageModelBundle,
        tokenizer: any Tokenizer,
        resources: ModelResources,
        maxWhitespaceCount: Int?
    ) {
        let toolCallDetection = detectToolCallFormat(using: tokenizer)
        let toolHistory = ToolHistoryRendering.resolve(
            mode: configuration.toolHistory, tokenizer: tokenizer, detection: toolCallDetection)
        let thinkingFormat = detectThinkingFormat(using: tokenizer)
        self.url = configuration.url
        self.variant = configuration.variant
        self.kvCacheStrategy = configuration.kvCacheStrategy
        self.prefillChunkSizeConfig = configuration.prefillChunkSize
        self.prefillChunkThresholdConfig = configuration.prefillChunkThreshold
        self.samplingConfig = configuration.samplingConfig
        self.bundle = bundle
        self.tokenizer = tokenizer
        self.thinkingFormat = thinkingFormat
        self.toolCallDetection = toolCallDetection
        self.toolHistoryMode = configuration.toolHistory
        self.toolHistory = toolHistory
        self.supportsToolCalling = toolCallDetection != nil
        self.supportsReasoning = Self.reasoningSupported(thinkingFormat, tokenizer: tokenizer)
        self.resources = resources
        // Config-derived turn-end IDs: the tokenizer files' turn-ending IDs and the
        // bundle's eos_token_ids. The base-vocab <|im_end|> baseline is
        // folded in at runtime by runtimeStopTokens.
        var additional = bundle.additionalStopTokenIds(tokenizer: tokenizer)
        // Agentic models stop on <|eot|> so the runner doesn't loop self->user
        // turns. This is text-adapter-specific, so it is folded in here rather
        // than in the shared resolver.
        if let id = agenticEndOfTurnTokenId(thinkingFormat: thinkingFormat, tokenizer: tokenizer) {
            additional.insert(id)
        }
        self.additionalEosTokenIds = additional
        self.maxWhitespaceCount = maxWhitespaceCount
    }

    /// Whether the model has the `.reasoning` capability: the format is agentic, its open marker is one
    /// vocabulary token, or it is the pair the vocabulary probe found (Gemma's open marker is two tokens).
    static func reasoningSupported(_ thinkingFormat: ThinkTagParser.Format, tokenizer: any Tokenizer) -> Bool {
        switch thinkingFormat {
        case .agentic: return true
        case .tagPair(let open, _):
            if tokenizer.vocabContains(open) { return true }
        }
        // The probe returns a `<think>` pair only when `<think>` is a vocabulary token, so a `<think>` pair
        // here is its fallback, which means the vocabulary marks no thinking.
        guard case .tagPair(let detectedOpen, let detectedClose) = detectThinkingFormat(using: tokenizer),
            case .tagPair(let open, let close) = thinkingFormat
        else { return false }
        return detectedOpen == open && detectedClose == close && detectedOpen != "<think>"
    }

    // MARK: - Resource control

    /// Estimated on-disk size of the model's main asset, in bytes.

    public var estimatedSizeOnDiskBytes: Int? {
        guard let assetURL = bundle.modelBundle.modelURL(for: ModelBundle.ComponentKey.main) else { return nil }
        return assetURL.recursiveFileSizeInBytes()
    }

    public func load() async throws {
        try await resources.loadResources()
    }

    public func unload() {
        resources.unloadResources()
    }

    /// Whether guided generation is available for this model. Assumes yes
    /// before an engine is loaded.
    private var isGuidedGenerationSupported: Bool {
        resources.loadedEngineSupportsGuidedGeneration ?? true
    }

    // MARK: - Executor

    public struct CoreAIExecutor: LanguageModelExecutor {
        public typealias Model = CoreAILanguageModel

        public struct Configuration: Hashable, Sendable {
            let url: URL
            let variant: String?
            let kvCacheStrategy: KVCacheStrategy
            let modelIdentifier: String
            let samplingConfig: SamplingConfiguration
            let vocabSize: Int?
            let prefillChunkSize: Int?
            let prefillChunkThreshold: Int?
            /// How past tool calls and results reach the chat template. Prompts only: the engine does not depend on it.
            var toolHistory: ToolHistoryMode = .auto
        }

        // MARK: - Properties

        private let resources: ModelResources

        // MARK: - Initialization

        public init(configuration: Configuration) throws {
            self.resources = ModelResources.shared(for: configuration)
        }

        // MARK: - Prewarm (FoundationModels, synchronous)

        /// Kicks off the engine load in the background.
        public func prewarm(model: CoreAILanguageModel, transcript: Transcript) {
            Task { try? await resources.loadResources() }
        }

        // MARK: - respond(to:model:streamingInto:) — new channel-based API

        public nonisolated(nonsending) func respond(
            to request: LanguageModelExecutorGenerationRequest,
            model: CoreAILanguageModel,
            streamingInto channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            // Tokenization span
            let tokenizationSpan = InstrumentsProfiler.beginTokenization(inputLength: 0)
            // Map FM's reasoning level to a canonical effort string and pass it to makeTokens.
            var reasoningEffort: String? = nil
            if #available(FoundationModels 2.0, *) {
                reasoningEffort = Self.reasoningEffortString(from: request.contextOptions.reasoningLevel)
            }

            let toolPlan = try Self.toolCallingPlan(
                mode: request.generationOptions.toolCallingMode, enabledTools: request.enabledToolDefinitions)

            let promptTokens: [Int]
            do {
                promptTokens = try Self.makeTokens(
                    from: Array(request.transcript),
                    using: model.tokenizer,
                    tools: toolPlan.renderedTools,
                    toolCallDetection: model.toolCallDetection,
                    toolHistory: model.toolHistory,
                    reasoningEffort: reasoningEffort,
                    component: "CoreAIExecutor"
                )

                tokenizationSpan.end()
            } catch {
                tokenizationSpan.end()
                throw error
            }

            guard !promptTokens.isEmpty else {
                throw LanguageModelError.unsupportedTranscriptContent(
                    .init(
                        unsupportedContent: Array(request.transcript),
                        debugDescription: "CoreAI could not tokenize the conversation transcript."
                    )
                )
            }

            CLILogger.log("Tokenized \(promptTokens.count) tokens", component: "CoreAIExecutor")

            let effectiveSamplingConfig = try SamplingConfiguration.resolving(
                request.generationOptions, base: model.samplingConfig, overrides: model.samplingOverrides)
            let defaultMaxTokens = model.supportsReasoning ? 2048 : 512
            let maxTokens = request.generationOptions.maximumResponseTokens ?? defaultMaxTokens

            // Borrow the engine for the whole generation.
            try await resources.withEngine { engine in
                // FoundationModels now threads entry identity itself based on event
                // ordering — we no longer mint an entryID and pass it down.

                // Check if guided generation is requested
                if let schema = request.schema {
                    guard engine.supportsGuidedGeneration else {
                        throw LanguageModelError.unsupportedCapability(
                            .init(
                                capability: .guidedGeneration,
                                debugDescription:
                                    "This model's inference engine does not support guided generation "
                                    + "(constrained decoding requires per-step logits)."
                            )
                        )
                    }
                    try Self.checkContextFits(
                        promptTokenCount: promptTokens.count, maxContextLength: engine.config.maxContextLength)
                    try await respondConstrained(
                        engine: engine,
                        model: model,
                        schema: schema,
                        promptTokens: promptTokens,
                        samplingConfig: effectiveSamplingConfig,
                        maxTokens: maxTokens,
                        channel: channel
                    )
                } else {
                    try Self.checkContextFits(
                        promptTokenCount: promptTokens.count, maxContextLength: engine.config.maxContextLength)
                    try await respondVanilla(
                        engine: engine,
                        model: model,
                        promptTokens: promptTokens,
                        samplingConfig: effectiveSamplingConfig,
                        maxTokens: maxTokens,
                        toolPlan: toolPlan,
                        channel: channel
                    )
                }
            }
        }

        // MARK: - Tool calling mode

        /// What a request's tool calling mode lets the model do.
        struct ToolCallingPlan {
            /// The tools rendered into the prompt.
            var renderedTools: [Transcript.ToolDefinition]
            /// Whether tool call markup in the reply becomes tool calls.
            var parsesToolCalls: Bool
        }

        /// The plan for `GenerationOptions.toolCallingMode`.
        ///
        /// - `nil` and `.allowed`: the enabled tools are offered and tool calls are parsed, as before
        ///   the option existed.
        /// - `.disallowed`: no tool is rendered into the prompt, and tool call markup in the reply stays
        ///   text, so the model cannot call a tool.
        ///
        /// - Throws: `LanguageModelError.unsupportedCapability` for `.required`, which decoding cannot
        ///   enforce (the model may answer without calling a tool), and for a mode this adapter does
        ///   not know.
        static func toolCallingPlan(
            mode: GenerationOptions.ToolCallingMode?, enabledTools: [Transcript.ToolDefinition]
        ) throws(LanguageModelError) -> ToolCallingPlan {
            guard let mode else { return ToolCallingPlan(renderedTools: enabledTools, parsesToolCalls: true) }
            switch mode.kind {
            case .allowed:
                return ToolCallingPlan(renderedTools: enabledTools, parsesToolCalls: true)
            case .disallowed:
                return ToolCallingPlan(renderedTools: [], parsesToolCalls: false)
            case .required:
                throw LanguageModelError.unsupportedCapability(
                    .init(
                        capability: .toolCalling,
                        debugDescription:
                            "toolCallingMode .required is not supported: this model cannot be made to call a tool. "
                            + "Use .allowed and check the response for a tool call."
                    ))
            @unknown default:
                throw LanguageModelError.unsupportedCapability(
                    .init(capability: .toolCalling, debugDescription: "Unknown toolCallingMode \(mode)."))
            }
        }

        /// The parser that turns tool call markup in a reply into tool calls: nil when the model has no
        /// tool call format, or when `plan` does not parse tool calls, so the markup stays text.
        static func toolCallParser(for detection: ToolCallDetection?, plan: ToolCallingPlan) -> ToolCallParser? {
            guard plan.parsesToolCalls, let detection else { return nil }
            return ToolCallParser(
                openMarker: detection.openMarker, closeMarker: detection.closeMarker, format: detection.format)
        }

        /// Throws `contextSizeExceeded` when a prompt of `promptTokenCount` tokens leaves no room for
        /// a generated token within `maxContextLength`. The engines end such a prompt in different
        /// ways (the pipelined engine throws its own error; the sequential and static-shape engines
        /// end the reply before its first token), so the executor checks before generating.
        static func checkContextFits(promptTokenCount: Int, maxContextLength: Int) throws(LanguageModelError) {
            guard promptTokenCount < maxContextLength else {
                throw LanguageModelError.contextSizeExceeded(
                    .init(
                        contextSize: maxContextLength,
                        tokenCount: promptTokenCount,
                        debugDescription:
                            "The prompt is \(promptTokenCount) tokens, which leaves no room for a reply "
                            + "in the model's \(maxContextLength)-token context."
                    )
                )
            }
        }

        // MARK: - Vanilla Generation (no schema)

        /// The reasoning parser for a vanilla reply. When tools are offered, a tool call the model
        /// writes before the close also ends the block, under the server's rule
        /// (``ThinkTagParser/ExitMarker/forToolCalls(_:offered:)``). The session runs each call in
        /// process through the app's tools, with no client to catch a draft, which is why a call the
        /// reasoning drafts and then talks about stays reasoning.
        static func makeThinkParser(
            format: ThinkTagParser.Format, startsInReasoning: Bool, toolCallDetection: ToolCallDetection?,
            offersTools: Bool
        ) -> ThinkTagParser {
            ThinkTagParser(
                format: format, startsInReasoning: startsInReasoning,
                exitMarker: ThinkTagParser.ExitMarker.forToolCalls(toolCallDetection, offered: offersTools))
        }

        private func respondVanilla(
            engine: any InferenceEngine,
            model: CoreAILanguageModel,
            promptTokens: [Int],
            samplingConfig: SamplingConfiguration,
            maxTokens: Int,
            toolPlan: ToolCallingPlan,
            channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            let tokenizer = model.tokenizer
            let offersTools = !toolPlan.renderedTools.isEmpty
            let tokenStream = try await engine.generate(
                with: promptTokens.map(Int32.init),
                samplingConfiguration: samplingConfig,
                inferenceOptions: InferenceOptions(maxTokens: maxTokens)
            )

            let eosTokens = tokenizer.runtimeStopTokens(additional: model.additionalEosTokenIds)
            var textDecoder = StreamingTextDecoder(tokenizer: tokenizer)
            var tokenStep: Int = 0
            // Segments the decoded stream into `.text` and `.reasoning`
            // events on the fly. Reasoning content (model's chain-of-thought
            // emitted inside the configured open/close markers) is routed
            // to a top-level `.reasoning(...)` channel event so it lands as
            // its own `Transcript.Reasoning` entry, not mixed into the
            // user-facing `Transcript.Response`. Markers were resolved at
            // model init from the tokenizer's known token ids. A chat template
            // that writes the open marker itself leaves the prompt inside the
            // block, so the stream starts as reasoning.
            var thinkParser = Self.makeThinkParser(
                format: model.thinkingFormat,
                startsInReasoning: ThinkTagParser.promptOpensReasoning(
                    promptTokens, tokenizer: tokenizer, format: model.thinkingFormat),
                toolCallDetection: model.toolCallDetection, offersTools: offersTools)
            // Routes tool call markup to .toolCalls(...) channel events.
            var toolCallParser = Self.toolCallParser(for: model.toolCallDetection, plan: toolPlan)
            var generatedTokenCount: Int = 0
            var reasoningTokenCount: Int = 0

            for try await output in tokenStream {
                let token = output.tokenId
                if eosTokens.contains(token) {
                    tokenStream.setStopReason(.eos)
                    break
                }

                tokenStep += 1
                generatedTokenCount += 1

                let decodeSpan = InstrumentsProfiler.beginDecode(step: tokenStep)
                let delta = textDecoder.append(token)
                decodeSpan.end()

                guard let delta else {
                    // UTF-8 bytes don't form a clean character yet; a later token completes it.
                    await channel.send(
                        .response(action: .appendText("", tokenCount: 1))
                    )
                    continue
                }

                for event in thinkParser.consume(delta) {
                    if case .reasoning = event { reasoningTokenCount += 1 }
                    await dispatch(event: event, toolCallParser: &toolCallParser, channel: channel)
                }
            }

            // Text held back because it ended in U+FFFD; it goes through the parsers before they flush.
            for event in thinkParser.consume(textDecoder.flush()) {
                if case .reasoning = event { reasoningTokenCount += 1 }
                await dispatch(event: event, toolCallParser: &toolCallParser, channel: channel)
            }

            // Flush parsers — drains any content held back waiting for a marker.
            // Without this, content right at the EOS boundary (or inside an
            // unclosed block) would be lost.
            for event in thinkParser.flush() {
                await dispatch(event: event, toolCallParser: &toolCallParser, channel: channel)
            }
            if var tcp = toolCallParser {
                for event in tcp.flush() {
                    await dispatchToolCall(for: event, channel: channel)
                }
                toolCallParser = tcp
            }

            await channel.send(
                .response(
                    action: .updateUsage(
                        input: .init(totalTokenCount: promptTokens.count, cachedTokenCount: 0),
                        output: .init(
                            totalTokenCount: generatedTokenCount,
                            reasoningTokenCount: reasoningTokenCount
                        )
                    )))

            // Yield to let the engine's tokenSequence Task finish cleanup
            // (putBackEngine, state reset, etc.) before the next respond().
            await Task.yield()
        }

        // MARK: - Event Dispatch

        /// Routes a parser event to the matching FoundationModels channel event.
        /// Text is forwarded to the tool call parser (if present) or emitted as
        /// `.response(...).appendText`. Reasoning becomes a top-level
        /// `.reasoning(...).appendText`. Reasoning is a sibling of
        /// response/tool-calls in the new API (not nested under response)
        /// because at parse time we don't yet know whether the model will
        /// follow the thought block with a response or a tool call.
        ///
        /// We deliberately do not pass `entryID` — FoundationModels threads
        /// entry identity itself based on event ordering.
        private func dispatch(
            event: ThinkTagParser.Event,
            toolCallParser: inout ToolCallParser?,
            channel: LanguageModelExecutorGenerationChannel
        ) async {
            switch event {
            case .reasoning(let text):
                await channel.send(
                    .reasoning(action: .appendText(text, tokenCount: 1))
                )
            case .text(let text):
                if var tcp = toolCallParser {
                    for toolEvent in tcp.consume(text) {
                        await dispatchToolCall(for: toolEvent, channel: channel)
                    }
                    toolCallParser = tcp
                } else if !text.isEmpty {
                    await channel.send(
                        .response(action: .appendText(text, tokenCount: 1))
                    )
                }
            }
        }

        private func dispatchToolCall(
            for event: ToolCallParser.Event,
            channel: LanguageModelExecutorGenerationChannel
        ) async {
            switch event {
            case .text(let text):
                if !text.isEmpty {
                    await channel.send(
                        .response(action: .appendText(text, tokenCount: 1))
                    )
                }
            case .toolCall(let id, let name, let argsJSON):
                CLILogger.log(
                    "ToolCallParser: dispatching tool call id=\(id) name=\(name) args=\(argsJSON)",
                    component: "CoreAIExecutor")
                await channel.send(
                    .toolCalls(
                        action: .toolCall(
                            id: id,
                            name: name,
                            action: .appendArguments(argsJSON, tokenCount: 1)
                        )
                    )
                )
            }
        }

        // MARK: - Constrained Generation (with schema)

        private func respondConstrained(
            engine: any InferenceEngine,
            model: CoreAILanguageModel,
            schema: GenerationSchema,
            promptTokens: [Int],
            samplingConfig: SamplingConfiguration,
            maxTokens: Int,
            channel: LanguageModelExecutorGenerationChannel
        ) async throws {
            // The grammar generates properties in the order the schema lists them, which in
            // GenerationSchema's own encoding changes from one process to the next.
            let jsonSchema = try GrammarSchemaJSON.ordered(schema)

            let strategy: any DecodingStrategy
            if engine is any ConstrainedGenerationCapable {
                strategy = PipelinedConstrainedDecodingStrategy(
                    jsonSchema: jsonSchema, vocabSize: model.bundle.vocabSize,
                    maxWhitespaceCount: model.maxWhitespaceCount)
            } else {
                strategy = ConstrainedDecodingStrategy(
                    jsonSchema: jsonSchema, vocabSize: model.bundle.vocabSize,
                    maxWhitespaceCount: model.maxWhitespaceCount)
            }
            let stopSequences = StopSequences(
                for: model.tokenizer,
                additionalEosTokenIds: model.additionalEosTokenIds
            )

            let stream = try await strategy.decode(
                from: .tokens(promptTokens),
                tokenizer: model.tokenizer,
                inferenceEngine: engine,
                samplingConfiguration: samplingConfig,
                options: InferenceOptions(maxTokens: maxTokens),
                decoderOptions: DecoderOptions(stopSequences: stopSequences)
            )

            // Bridge AsyncThrowingStream -> LanguageModelExecutorGenerationChannel
            var generatedTokenCount = 0
            for try await result in stream {
                generatedTokenCount += 1
                await channel.send(
                    .response(action: .appendText(result.text, tokenCount: 1))
                )
            }
            if let reporting = stream as? any DecodeOutcomeReporting {
                generatedTokenCount = reporting.tokensGenerated
            }

            await channel.send(
                .response(
                    action: .updateUsage(
                        input: .init(totalTokenCount: promptTokens.count, cachedTokenCount: 0),
                        output: .init(
                            totalTokenCount: generatedTokenCount,
                            reasoningTokenCount: 0
                        )
                    )))

            // Yield to let the engine's tokenSequence Task finish cleanup
            // (putBackEngine, state reset, etc.) before the next respond().
            await Task.yield()
        }

        // MARK: - Transcript → Tokens

        /// Extracts plain text from a segment collection, joining with `separator`. Throws
        /// `unsupportedTranscriptContent` for an attachment or a segment kind it cannot read.
        static func textContent(
            of segments: some Collection<Transcript.Segment>,
            in entry: Transcript.Entry,
            separator: String = ""
        ) throws(LanguageModelError) -> String {
            var textContents: [String] = []
            for segment in segments {
                switch segment {
                case .attachment:
                    throw LanguageModelError.unsupportedTranscriptContent(
                        LanguageModelError.UnsupportedTranscriptContent(
                            unsupportedContent: [entry],
                            debugDescription:
                                "CoreAILanguageModel is text-only and cannot read an attachment; "
                                + "use CoreAIVisionLanguageModel for images."
                        )
                    )
                case .structure(let structure):
                    textContents.append(try textContent(of: structure, in: entry))
                case .text(let text):
                    textContents.append(text.content)
                @unknown default:
                    throw LanguageModelError.unsupportedTranscriptContent(
                        LanguageModelError.UnsupportedTranscriptContent(
                            unsupportedContent: [entry],
                            debugDescription: "CoreAILanguageModel cannot read this kind of transcript segment."
                        )
                    )
                }
            }
            return textContents.joined(separator: separator)
        }

        /// Extracts the JSON text from a StructuredSegment, in a deterministic format.
        private static func textContent(
            of segment: Transcript.StructuredSegment,
            in entry: Transcript.Entry
        ) throws(LanguageModelError) -> String {
            let jsonString = segment.content.jsonString
            guard let canonicalJSON = TemplateValues.canonicalJSON(jsonString) else {
                throw LanguageModelError.unsupportedTranscriptContent(
                    LanguageModelError.UnsupportedTranscriptContent(
                        unsupportedContent: [entry],
                        debugDescription: "Unable to parse structured segment '\(segment.schemaName)'."
                    )
                )
            }

            return canonicalJSON
        }

        /// Tool call entry for the assistant message's `tool_calls` array.
        private struct ToolCallEntry: Sendable {
            let id: String
            let name: String
            let arguments: String

            /// The call as a template's `tool_calls` entry. Decoding sorts the arguments' keys, which
            /// also makes them render the same way every time: `GeneratedContent` keeps no order of
            /// its own (its `jsonString` varies from one instance to the next).
            var message: any Sendable {
                TemplateValues.toolCall(id: id, name: name, arguments: arguments)
            }
        }

        /// The chat-template messages for transcript entries: instructions as a system message,
        /// prompts as user turns, responses as assistant turns, tool calls as an assistant turn's
        /// `tool_calls`, and tool output as tool turns. Instructions, prompts and responses with no
        /// text have no message, and prior reasoning is left out.
        static func makeMessages(from entries: [Transcript.Entry]) throws(LanguageModelError) -> [Message] {
            try messagesAndPastCalls(from: entries).messages
        }

        /// `makeMessages(from:)` plus the raw (name, arguments) of each past call, by the index of its
        /// assistant message, for `ToolHistoryRendering.apply`.
        static func messagesAndPastCalls(
            from entries: [Transcript.Entry]
        ) throws(LanguageModelError) -> (messages: [Message], pastCalls: [Int: [(name: String, arguments: String)]]) {
            var messages: [Message] = []
            // The raw (name, arguments) of each past call, by the index of its assistant message.
            var pastCalls: [Int: [(name: String, arguments: String)]] = [:]

            for entry in entries {
                switch entry {
                case .instructions(let instructions):
                    let text = try textContent(of: instructions.segments, in: entry, separator: "\n")
                    if !text.isEmpty { messages.append(["role": "system", "content": text]) }

                case .prompt(let prompt):
                    let text = try textContent(of: prompt.segments, in: entry)
                    if !text.isEmpty { messages.append(["role": "user", "content": text]) }

                case .response(let response):
                    let text = try textContent(of: response.segments, in: entry)
                    if !text.isEmpty { messages.append(["role": "assistant", "content": text]) }

                case .toolCalls(let toolCalls):
                    let calls = toolCalls.map {
                        ToolCallEntry(id: $0.id, name: $0.toolName, arguments: $0.arguments.jsonString)
                    }
                    // The same canonical text the `tool_calls` entry uses, so a transcript renders the same
                    // `<tool_call>` text every turn and its prefix can be reused.
                    pastCalls[messages.count] = calls.map {
                        ($0.name, TemplateValues.canonicalJSON($0.arguments) ?? $0.arguments)
                    }
                    messages.append([
                        "role": "assistant",
                        "content": "" as any Sendable,
                        "tool_calls": calls.map(\.message) as any Sendable,
                    ])

                case .toolOutput(let output):
                    // Tool result turn.
                    let content = try textContent(of: output.segments, in: entry)
                    messages.append([
                        "role": "tool",
                        "tool_call_id": output.id,
                        "name": output.toolName,
                        "content": content,
                    ])

                case .reasoning:
                    // Don't echo the model's prior reasoning back into the prompt.
                    continue

                @unknown default:
                    continue
                }
            }
            return (messages, pastCalls)
        }

        /// Converts transcript entries to tokens using the provided tokenizer.
        ///
        /// Handles all entry types including prior tool calls and tool outputs.
        /// Tool definitions are forwarded to `applyChatTemplate` so the model
        /// sees the available functions in the system prompt.
        static func makeTokens(
            from entries: [Transcript.Entry],
            using tokenizer: any Tokenizer,
            tools: [Transcript.ToolDefinition] = [],
            toolCallDetection: ToolCallDetection? = nil,
            toolHistory: ToolHistoryRendering = .template,
            reasoningEffort: String? = nil,
            component: String = "CoreAIExecutor"
        ) throws(LanguageModelError) -> [Int] {
            let (rendered, pastCalls) = try messagesAndPastCalls(from: entries)
            var messages = rendered
            if messages.isEmpty { return [] }

            messages = toolHistory.apply(messages, calls: pastCalls)

            let toolSpecs: [ToolSpec]? = tools.isEmpty ? nil : tools.compactMap { makeToolSpec(from: $0) }

            // Phi-family templates read tools from a system message's `tools` key, not the
            // top-level `tools` variable. Attach the specs there (synthesizing a system message
            // if none exists) only for that dialect, mirroring the server's ChatHandler. Top-level
            // `tools` is still passed for families such as Qwen3.
            messages = injectToolsIntoSystemMessageIfNeeded(
                messages, toolSpecs: toolSpecs, detection: toolCallDetection)

            do {
                CLILogger.log("Applying chat template via tokenizer", component: component)
                // Reasoning effort is applied as template context (`enable_thinking`), as the
                // server does.
                let extra = reasoningTemplateContext(reasoningEffort)
                return try tokenizer.applyChatTemplate(
                    messages: messages, tools: toolSpecs,
                    additionalContext: extra.isEmpty ? nil : extra)
            } catch {
                // Shown without --verbose, once per kind of failure: the simple encoding below is not
                // what the model was trained on.
                CLILogger.warnOnce(
                    "chat template: \(error)",
                    "Warning: failed to apply chat template: \(error), falling back to simple encoding",
                    component: component)
                let text = messages.compactMap { $0["content"] as? String }.joined(separator: "\n")
                return tokenizer.encode(text: text)
            }
        }

        /// Maps FM's `ContextOptions.ReasoningLevel` to our canonical effort string
        /// (light→low, moderate→medium, deep→high, custom→verbatim).
        @available(FoundationModels 2.0, *)
        static func reasoningEffortString(from level: ContextOptions.ReasoningLevel?) -> String? {
            switch level {
            case .none: return nil
            case .some(.light): return "low"
            case .some(.moderate): return "medium"
            case .some(.deep): return "high"
            case .some(.custom(let s)): return s
            @unknown default: return nil
            }
        }

        /// Maps a canonical effort string to chat-template keyword arguments. Mirrors
        /// `CoreAILMCommon.ReasoningEffort.templateContext`; unifying would require that type in a
        /// module below both CoreAILanguageModels and CoreAILMCommon (for example CoreAIShared).
        static func reasoningTemplateContext(_ effort: String?) -> [String: any Sendable] {
            guard let e = effort?.trimmingCharacters(in: .whitespacesAndNewlines), !e.isEmpty else {
                return [:]
            }
            if e.lowercased() == "none" { return ["enable_thinking": false] }
            return ["reasoning_effort": e, "enable_thinking": true]
        }

        /// Converts a `ToolDefinition` into the `ToolSpec` format expected by
        /// `applyChatTemplate`. Parameters are decoded into a typed `JSONValue`
        /// tree — avoids passing raw `Any` through the codebase.
        private static func makeToolSpec(from definition: Transcript.ToolDefinition) -> ToolSpec? {
            guard
                let schemaData = try? JSONEncoder().encode(definition.parameters),
                let rawObj = try? JSONSerialization.jsonObject(with: schemaData),
                let dict = rawObj as? [String: Any]
            else {
                CLILogger.log(
                    "Failed to encode parameters for tool '\(definition.name)'",
                    component: "CoreAIExecutor")
                return nil
            }
            let function: [String: any Sendable] = [
                "name": definition.name,
                "description": definition.description,
                "parameters": dict.mapValues { JSONValue($0).sendable },
            ]
            return ["type": "function", "function": function]
        }

        /// Typed, `Sendable` representation of an arbitrary JSON value.
        ///
        /// Bridges the `NSObject`-bridged output of `JSONSerialization` into an
        /// explicit Swift enum so nothing untyped escapes into the rest of the code.
        private indirect enum JSONValue: Sendable {
            case string(String)
            case int(Int)
            case double(Double)
            case bool(Bool)
            case array([JSONValue])
            case object([String: JSONValue])
            case null

            init(_ value: Any) {
                switch value {
                case let s as String: self = .string(s)
                case let n as NSNumber where CFGetTypeID(n) == CFBooleanGetTypeID():
                    self = .bool(n.boolValue)
                case let n as NSNumber:
                    let d = n.doubleValue
                    self = (d == d.rounded() && !d.isInfinite) ? .int(n.intValue) : .double(d)
                case let a as [Any]: self = .array(a.map { JSONValue($0) })
                case let o as [String: Any]: self = .object(o.mapValues { JSONValue($0) })
                default: self = .null
                }
            }

            var sendable: any Sendable {
                switch self {
                case .string(let v): return v
                case .int(let v): return v
                case .double(let v): return v
                case .bool(let v): return v
                case .null: return NSNull()
                case .array(let v): return v.map(\.sendable)
                case .object(let v): return v.mapValues(\.sendable)
                }
            }
        }
    }
}
