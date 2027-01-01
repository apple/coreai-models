// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation

/// A factory that creates inference engines from model configurations and assets.
///
/// Use `EngineFactory` to instantiate an `InferenceEngine` from a model bundle on disk. The
/// factory inspects the model's structure and selects a compatible engine variant — sequential,
/// pipelined, static-shape, or vision-language.
///
/// Call ``createEngine(config:modelURL:options:)`` to create the engine, and pass an
/// ``EngineOptions`` value to override the variant or customize the KV cache.
public struct EngineFactory: Sendable {
    /// Creates an inference engine for a model, selecting the variant from the model's structure.
    ///
    /// The factory inspects the configuration to detect vision-language bundles, prepares the
    /// model asset, and instantiates the appropriate engine. When `options.variant` is `nil`, the
    /// factory auto-detects the best variant. Otherwise it validates the override against the
    /// model and throws when the combination isn't supported.
    ///
    /// - Parameters:
    ///   - config: The JSON model configuration as raw data.
    ///   - modelURL: The location of the Core AI model.
    ///   - options: The engine options, including an optional variant override and KV cache
    ///     settings. Defaults to a value with auto-detection enabled and the `.auto` KV cache
    ///     strategy.
    /// - Returns: A configured inference engine.
    public static func createEngine(
        config: Data,
        modelURL: URL,
        options: EngineOptions = EngineOptions()
    ) async throws -> any InferenceEngine {
        // Step 1: Parse config
        let parsedConfig = try parseUnifiedConfig(from: config)

        CLILogger.log("EngineFactory: Creating engine for \(parsedConfig.name)")

        // A streaming mixture-of-experts program with its expert sidecar compiles for its own compute
        // unit and runs on the streaming engine.
        if let engine = try await makeExpertStreamingEngine(config: config, modelURL: modelURL, options: options) {
            return engine
        }
        CLILogger.log("  - variant: \(options.variant ?? "auto")")
        CLILogger.log("  - kvCacheStrategy: \(options.kvCacheStrategy.rawValue)")
        CLILogger.log("  - prefillGraphPolicy: \(options.prefillGraphPolicy.rawValue)")
        if let size = options.kvCacheSize {
            CLILogger.log("  - kvCacheSize: \(size) (override)")
        }

        // Step 2: Prepare model asset via Core AI
        let preparedModel = try await PreparedModel.prepare(at: modelURL)

        CLILogger.log("  - structure: \(preparedModel.structure.description)")

        // Step 3: Resolve variant with structure detection
        let takesAttentionMask =
            preparedModel.model.functionDescriptor(for: parsedConfig.function)?.inputNames
            .contains(where: InputLayout.knownAttnMaskNames.contains) ?? false
        let variant = try resolveVariant(
            override: options.variant,
            detectedStructure: preparedModel.structure,
            takesAttentionMask: takesAttentionMask
        )

        CLILogger.log("  - resolved variant: \(variant.rawValue)")

        // Step 4: Instantiate the appropriate engine
        return try await selectEngine(
            variant: variant,
            config: parsedConfig,
            preparedModel: preparedModel,
            modelURL: modelURL,
            options: options
        )
    }

    // MARK: - Bundle-Aware Construction

    /// Creates an inference engine from a parsed language bundle.
    ///
    /// Handles bundles that ship more than one asset. A vision-language bundle (`kind == .vlm`)
    /// carries a vision component and a `main` decoder, plus an embedding component when
    /// `vision.token_merge` is `separate_embedding`. That field decides the engine:
    /// `CoreAISequentialEngine` for `separate_embedding` (and bundles that predate the field), the
    /// static-shape engine for `decoder_gather`. A variant override must name that engine
    /// (`coreai-sequential` or `static-shape`). Every other kind resolves its `main` asset and hands
    /// off to ``createEngine(config:modelURL:options:)``.
    ///
    /// - Parameters:
    ///   - bundle: The parsed language bundle (LLM or VLM).
    ///   - options: Engine options. The bundle's prefill chunk size and threshold apply where
    ///     `options` leaves them `nil`; values the caller set win.
    /// - Returns: A configured inference engine.
    public static func createEngine(
        bundle: LanguageModelBundle,
        options: EngineOptions = EngineOptions()
    ) async throws -> any InferenceEngine {
        try bundle.modelBundle.validateModelAssets()
        let options = resolvingPrefillChunking(options, language: bundle.language)

        let languageModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.main)

        if bundle.modelBundle.kind == .vlm {
            guard let visionConfig = bundle.visionConfig else {
                throw InferenceRuntimeError.invalidArgument(
                    "VLM bundle missing 'vision' config in metadata.json")
            }
            try validateVLMVariant(options.variant, tokenMerge: visionConfig.tokenMerge)
            switch visionConfig.tokenMerge {
            case .decoderGather:
                return try await makeStaticShapeVLMEngine(
                    bundle: bundle, languageModelURL: languageModelURL, options: options)
            case .separateEmbedding:
                return try await makeVLMEngine(
                    bundle: bundle, languageModelURL: languageModelURL, options: options)
            }
        }

        // The bundle knows its own sidecars; assets passed explicitly still win.
        let engineOptions = options.mergingTensorData(bundle.tensorData)

        // Standard single-asset LLM: build the config and delegate to the asset/URL path.
        let engineConfig = ModelConfig(bundle: bundle)
        let configData = try JSONEncoder().encode(engineConfig)
        return try await createEngine(config: configData, modelURL: languageModelURL, options: engineOptions)
    }

    /// `options` with the bundle's prefill chunk size and threshold (metadata `language.prefill_chunk_size` and
    /// `prefill_chunk_threshold`) filled in where the caller left them `nil`; values the caller set win.
    static func resolvingPrefillChunking(_ options: EngineOptions, language: LanguageConfig) -> EngineOptions {
        var resolved = options
        resolved.prefillChunkSize = options.prefillChunkSize ?? language.prefillChunkSize
        resolved.prefillChunkThreshold = options.prefillChunkThreshold ?? language.prefillChunkThreshold
        return resolved
    }

    /// Assemble the VLM config from a bundle, applying chunking overrides to the base config and the
    /// image strategy override to the vision config.
    ///
    /// Applies chunking overrides for the VLM path the same way `selectEngine` does for the text
    /// path. Split out from `makeVLMEngine` so the config assembly can be unit-tested on its own.
    static func makeVLMConfig(
        bundle: LanguageModelBundle,
        languageModelURL: URL,
        options: EngineOptions
    ) throws -> VLMModelConfig {
        guard var visionConfig = bundle.visionConfig else {
            throw InferenceRuntimeError.invalidArgument(
                "VLM bundle missing 'vision' config in metadata.json")
        }
        guard bundle.language.ngramHash == nil else {
            throw InferenceRuntimeError.invalidArgument(
                "language.ngram_hash (an ngram_ids graph input) is not supported for vision-language bundles")
        }
        var baseConfig = ModelConfig(
            name: bundle.name,
            tokenizer: bundle.tokenizer,
            vocabSize: bundle.vocabSize,
            maxContextLength: bundle.maxContextLength,
            serializedModel: [languageModelURL.path],
            function: bundle.language.functionMap?.name(for: "main") ?? "main"
        )
        baseConfig.states = bundle.language.states
        baseConfig.applyChunkingOverrides(
            prefillChunkSize: options.prefillChunkSize,
            prefillChunkThreshold: options.prefillChunkThreshold
        )
        visionConfig.imageStrategy = options.imageStrategy ?? visionConfig.imageStrategy
        return VLMModelConfig(base: baseConfig, visionConfig: visionConfig)
    }

    /// Build the static-shape engine with a vision encoder, for a ladder VLM whose decoder
    /// embeds tokens itself (no `embedding` component).
    private static func makeStaticShapeVLMEngine(
        bundle: LanguageModelBundle,
        languageModelURL: URL,
        options: EngineOptions
    ) async throws -> any InferenceEngine {
        guard let visionConfig = bundle.visionConfig else {
            throw InferenceRuntimeError.invalidArgument(
                "VLM bundle missing 'vision' config in metadata.json")
        }
        let visionModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.vision)

        CLILogger.log("EngineFactory: Creating static-shape vision-language engine for \(bundle.name)")

        return try await StaticShapeEngine(
            configuration: ModelConfig(bundle: bundle),
            modelURL: languageModelURL,
            tensorData: options.mergingTensorData(bundle.tensorData).tensorData,
            visionModelURL: visionModelURL,
            visionConfig: visionConfig
        )
    }

    /// Build `CoreAISequentialEngine` for a separate-embedding VLM: assemble the config, prepare the three components, and construct the engine with its vision
    /// components. Components are prepared one at a time to keep Core AI specialization stable.
    private static func makeVLMEngine(
        bundle: LanguageModelBundle,
        languageModelURL: URL,
        options: EngineOptions
    ) async throws -> any InferenceEngine {
        let vlmConfig = try makeVLMConfig(
            bundle: bundle, languageModelURL: languageModelURL, options: options)

        let visionModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.vision)
        let embeddingModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.embedding)

        CLILogger.log("EngineFactory: Creating vision-language engine for \(bundle.name)")
        CLILogger.log("  - Image strategy: \(vlmConfig.visionConfig.imageStrategy.rawValue)")

        // Prepare one at a time to keep Core AI specialization stable.
        let visionModel = try await PreparedModel.prepare(at: visionModelURL)
        let embedModel = try await PreparedModel.prepare(at: embeddingModelURL)
        let llmModel = try await PreparedModel.prepare(at: languageModelURL)

        return try await CoreAISequentialEngine(
            config: vlmConfig.base,
            preparedModel: llmModel,
            options: options,
            vision: CoreAISequentialEngine.VisionComponents(
                visionModel: visionModel, embedModel: embedModel, visionConfig: vlmConfig.visionConfig)
        )
    }

    /// Build the GPU-resident `LatentReasoningEngine` for a bundle that declares
    /// `language.latent_reasoning` with `decoder_inputs: ids_or_latent`.
    package static func makeLatentReasoningEngine(
        bundle: LanguageModelBundle,
        options: EngineOptions = EngineOptions()
    ) async throws -> LatentReasoningEngine {
        let (config, languageModelURL) = try latentReasoningModelConfig(bundle: bundle, options: options)
        CLILogger.log("EngineFactory: Creating latent-reasoning engine for \(bundle.name)")
        let llmModel = try await PreparedModel.prepare(at: languageModelURL)
        return try LatentReasoningEngine(config: config, main: llmModel, options: options)
    }

    /// Build the `LatentReasoningPipelinedEngine` for a bundle that declares
    /// `language.latent_reasoning` with `decoder_inputs: ids_or_latent`; its control graph decodes
    /// with `reasoning` (the bundle's settings with any overrides).
    package static func makeLatentReasoningPipelinedEngine(
        bundle: LanguageModelBundle,
        reasoning: LatentReasoningConfig,
        options: EngineOptions = EngineOptions()
    ) async throws -> LatentReasoningPipelinedEngine {
        let (config, languageModelURL) = try latentReasoningModelConfig(bundle: bundle, options: options)
        CLILogger.log("EngineFactory: Creating pipelined latent-reasoning engine for \(bundle.name)")
        let llmModel = try await PreparedModel.prepare(at: languageModelURL)
        return try LatentReasoningPipelinedEngine(
            config: config, main: llmModel, options: options, reasoning: reasoning)
    }

    /// The engine config and `main` asset of a latent-reasoning bundle; throws unless the bundle
    /// declares `language.latent_reasoning` with `ids_or_latent` decoder inputs. The latent engines
    /// are not `Variant`s: an explicit variant other than auto/default throws
    /// `unsupportedEngineVariant`.
    static func latentReasoningModelConfig(
        bundle: LanguageModelBundle,
        options: EngineOptions
    ) throws -> (ModelConfig, URL) {
        guard let reasoning = bundle.language.latentReasoning else {
            throw InferenceRuntimeError.invalidArgument("\(bundle.name) does not declare language.latent_reasoning")
        }
        try reasoning.requireSupportedDecoderInputs()
        guard bundle.language.ngramHash == nil else {
            throw InferenceRuntimeError.invalidArgument(
                "language.ngram_hash (an ngram_ids graph input) is not supported by the latent-reasoning engines")
        }
        switch options.prefillGraphPolicy {
        case .auto, .on: break
        case .off: throw InferenceRuntimeError.invalidArgument("latent reasoning needs the prefill graph")
        }
        if let variant = options.variant, variant != "auto", variant != "default" {
            throw InferenceRuntimeError.unsupportedEngineVariant(
                "Variant '\(variant)' does not run latent-reasoning bundles, which run on the latent-reasoning engines")
        }
        try bundle.modelBundle.validateModelAssets()
        let languageModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.main)
        let chunking = resolvingPrefillChunking(options, language: bundle.language)
        var config = ModelConfig(bundle: bundle)
        config.applyChunkingOverrides(
            prefillChunkSize: chunking.prefillChunkSize,
            prefillChunkThreshold: chunking.prefillChunkThreshold)
        return (config, languageModelURL)
    }

    /// Checks the variant override for a VLM. Each token-merge mode runs on one engine: a
    /// separate-embedding VLM on `coreai-sequential`, a decoder-gather VLM on `static-shape`.
    /// Auto-detection and that engine's variant pass; any other variant throws
    /// `unsupportedEngineVariant`.
    static func validateVLMVariant(_ override: String?, tokenMerge: VisionTokenMerge) throws {
        guard let override, override != "auto", override != "default" else {
            return
        }
        guard let variant = Variant(rawValue: override) else {
            throw InferenceRuntimeError.unsupportedEngineVariant(
                "Unknown variant '\(override)'. Valid: auto, coreai-sequential, coreai-pipelined, static-shape")
        }
        let supported: Variant = tokenMerge == .separateEmbedding ? .sequential : .staticShape
        guard variant == supported else {
            throw InferenceRuntimeError.unsupportedEngineVariant(
                "Variant '\(override)' does not run \(tokenMerge.rawValue) vision-language models; "
                    + "use \(supported.rawValue)")
        }
    }

    // MARK: - Config Parsing

    /// Parsed config container for engine selection.
    private struct UnifiedConfig {
        let name: String
        let vocabSize: Int
        let maxContextLength: Int
        let tokenizer: String
        let function: String
        let modelDefinition: ModelSource.ModelDefinition
        let overrides: LanguageOverrides?
        let states: [String: StateKind]?
        let ngramHash: NgramHashConfig?
    }

    /// Parses config data using the unified config handler.
    private static func parseUnifiedConfig(from data: Data) throws -> UnifiedConfig {
        let config = try ModelConfig(parsing: data)
        return UnifiedConfig(
            name: config.name,
            vocabSize: config.vocabSize,
            maxContextLength: config.maxContextLength,
            tokenizer: config.tokenizer,
            function: config.function,
            modelDefinition: config.resolvedModelDefinition,
            overrides: config.overrides,
            states: config.states,
            ngramHash: config.ngramHash
        )
    }

    // MARK: - Variant Resolution

    /// Resolves the engine variant based on override or auto-detection.
    ///
    /// `takesAttentionMask` is true when the graph has an `attn_mask` input. Auto-detection picks
    /// `.sequential` for a dynamic graph with one. Throws `unsupportedEngineVariant` for an unknown
    /// or incompatible override, including `coreai-pipelined` on a dynamic graph with an `attn_mask`
    /// input.
    // Internal for EngineSupportTests.
    static func resolveVariant(
        override: String?,
        detectedStructure: ModelStructure,
        takesAttentionMask: Bool = false
    ) throws -> Variant {
        // Handle nil, "auto", or "default" as auto-detection
        guard let overrideStr = override,
            overrideStr != "auto",
            overrideStr != "default"
        else {
            return autoDetectVariant(structure: detectedStructure, takesAttentionMask: takesAttentionMask)
        }

        // Parse override string to variant
        guard let variant = Variant(rawValue: overrideStr) else {
            throw InferenceRuntimeError.unsupportedEngineVariant(
                "Unknown variant '\(overrideStr)'. Valid: auto, coreai-sequential, coreai-pipelined, static-shape"
            )
        }

        // Validate compatibility and warn if mismatch
        let (isCompatible, warning) = checkVariantCompatibility(
            variant: variant,
            structure: detectedStructure,
            takesAttentionMask: takesAttentionMask
        )

        if let warning = warning {
            CLILogger.log("⚠️ Warning: \(warning)")
        }

        if !isCompatible {
            throw InferenceRuntimeError.unsupportedEngineVariant(
                "Variant '\(overrideStr)' incompatible with model structure"
                    + (warning.map { ": \($0)" } ?? "")
            )
        }

        return variant
    }

    /// Auto-detects the optimal variant based on model structure.
    private static func autoDetectVariant(
        structure: ModelStructure,
        takesAttentionMask: Bool
    ) -> Variant {
        switch structure {
        case .chunkedStatic:
            return .staticShape
        case .dynamic:
            return takesAttentionMask ? .sequential : .pipelined
        default:
            // EngineFactory drives LLM engines only
            preconditionFailure(
                "EngineFactory only supports chunkedStatic and dynamic model structures."
            )
        }
    }

    /// Checks if a variant override is compatible with the model structure.
    private static func checkVariantCompatibility(
        variant: Variant,
        structure: ModelStructure,
        takesAttentionMask: Bool
    ) -> (compatible: Bool, warning: String?) {
        switch (variant, structure) {
        case (.pipelined, .dynamic) where takesAttentionMask:
            return (false, "Core AI pipelined variant does not take an attn_mask input; use coreai-sequential")
        case (.staticShape, .dynamic):
            return (false, "Static-shape variant requires chunked static model (extend_* functions)")
        case (.pipelined, .chunkedStatic):
            return (false, "Core AI pipelined variant requires dynamic model")
        case (.sequential, .chunkedStatic):
            return (false, "Sequential variant requires dynamic model")
        case (_, .dynamic), (_, .chunkedStatic):
            return (true, nil)
        default:
            // Any other structure isn't an LLM model (e.g. a segmenter asset), so no LLM
            // engine variant can run it.
            return (false, "LLM engine variants are incompatible with this model structure")
        }
    }

    // MARK: - Engine Selection

    /// Instantiates the appropriate engine based on resolved variant.
    ///
    /// Uses `preparedModel` directly for pipelined/sequential engines to avoid
    /// redundant asset loading.
    private static func selectEngine(
        variant: Variant,
        config: UnifiedConfig,
        preparedModel: PreparedModel,
        modelURL: URL,
        options: EngineOptions
    ) async throws -> any InferenceEngine {
        var modelConfig = ModelConfig(
            name: config.name,
            tokenizer: config.tokenizer,
            vocabSize: config.vocabSize,
            maxContextLength: config.maxContextLength,
            source: ModelSource(
                hfModelId: config.name,
                modelDefinition: config.modelDefinition
            ),
            serializedModel: [modelURL.lastPathComponent],
            function: config.function,
            overrides: config.overrides,
            states: config.states,
            ngramHash: config.ngramHash
        )

        modelConfig.applyChunkingOverrides(
            prefillChunkSize: options.prefillChunkSize,
            prefillChunkThreshold: options.prefillChunkThreshold
        )

        switch variant {
        case .staticShape:
            // Model-specific inputs and states are handled inside the engine.
            CLILogger.log("Creating static-shape engine")
            return try await StaticShapeEngine(
                configuration: modelConfig,
                preparedModel: preparedModel,
                tensorData: options.tensorData
            )

        case .sequential:
            CLILogger.log("Creating CoreAI sequential engine (clean, public API)")
            return try await CoreAISequentialEngine(
                config: modelConfig,
                preparedModel: preparedModel,
                options: options
            )

        case .pipelined:
            CLILogger.log("Creating CoreAI pipelined engine (GPU)")
            return try await CoreAIPipelinedEngine(
                config: modelConfig,
                preparedModel: preparedModel,
                options: options
            )
        }
    }
}

/// Options that customize how the factory creates an inference engine and how
/// the engine manages its KV cache.
public struct EngineOptions: Sendable {
    /// A specific engine variant name that overrides auto-detection.
    ///
    /// When `nil`, the factory selects a variant from the model's structure. Set this to
    /// `"coreai-sequential"`, `"coreai-pipelined"`, or `"static-shape"` to bypass auto-detection.
    public var variant: String?

    /// The strategy that determines how the engine sizes the KV cache.
    ///
    /// The default value, `.auto`, balances memory and throughput. It uses a 256-token initial
    /// cache for dynamic-shape models and the full context length for chunked-static models.
    ///
    /// - Important: Avoid `.fixedSize` unless you need a known upper bound. It pre-allocates the
    ///   cache at the full `maxContextLength`, which can consume several gigabytes on long-context
    ///   models and slows each decoding step because every iteration operates on the full-size KV.
    public var kvCacheStrategy: KVCacheStrategy

    /// The KV cache size in tokens that overrides the strategy's default.
    ///
    /// When `nil`, the engine uses `kvCacheStrategy.defaultSize(maxContextLength:)`. The meaning
    /// of this value depends on `kvCacheStrategy`:
    ///
    /// - `.fixedSize`: the total capacity, capped at `maxContextLength`.
    /// - `.growing`: the initial capacity, which grows up to `maxContextLength`.
    /// - `.chunked`: the window size.
    public var kvCacheSize: Int?

    /// Override for the prefill chunk size (tokens per chunk).
    /// When set, takes precedence over model metadata and engine defaults.
    public var prefillChunkSize: Int?

    /// Override for the chunk threshold (minimum prompt tokens to trigger chunking).
    /// When set, takes precedence over model metadata and engine defaults.
    public var prefillChunkThreshold: Int?

    /// Whether to load the asset's `prefill` function (see `PrefillGraphPolicy`).
    public var prefillGraphPolicy: PrefillGraphPolicy

    /// Tensor data the bundle ships alongside the model, for weights too large to bake
    /// into the graph, keyed by the role name under `auxiliary_assets` in `metadata.json` (see
    /// ``TensorDataKey``). A role absent here is data the bundle does not ship.
    public var tensorData: [String: URL]

    /// Bytes the engine may keep of earlier prompts' state, so a later prompt that starts the same way
    /// restores that prefix rather than computing it again; zero turns this off.
    ///
    /// The engine keeps the KV of every full chunk of tokens it has processed, keyed by the exact
    /// tokens before it, and on a model with recurrent state a snapshot of that state at chunk
    /// boundaries, dropping the least recently used when the budget is spent. A second conversation
    /// sharing a system prompt, or a turn that edits an earlier one, then starts from the deepest chunk
    /// it shares. Off by default; ``suggestedPrefixCacheBytes`` suits a server.
    ///
    /// Only the pipelined engine keeps one, and only for a model whose state it can copy (not one with
    /// a sliding-window ring); every other engine ignores this. ``InferenceEngine/prefixCacheEnabled``
    /// says whether an engine took it. On a model with recurrent state, prefill also holds the snapshots
    /// it has taken until the reply is out, up to half this again.
    public var prefixCacheBytes: Int

    /// 1 GiB, what llm-server keeps unless told otherwise.
    public static let suggestedPrefixCacheBytes = 1 << 30

    /// Bytes of disk the prefix cache may also use, in ``prefixCacheDirectory``; zero, the default,
    /// keeps it in memory only.
    ///
    /// Chunks the cache takes in memory are also written to disk, in the background, as far as this
    /// budget allows, and a prompt that runs past what memory holds reads the next chunks back from there. So this may be larger
    /// than ``prefixCacheBytes``, and a restarted engine reuses what an earlier one computed. Needs
    /// ``prefixCacheBytes`` and ``prefixCacheDirectory`` too: chunks reach the KV cache through memory.
    /// Without either, creating the engine throws. Setting this back to zero leaves the files in
    /// ``prefixCacheDirectory`` where they are, for a later engine with a disk budget to use; nothing
    /// deletes them but that engine's own eviction and the system's clearing of its caches directory.
    public var prefixCacheDiskBytes: Int

    /// Where the prefix cache keeps its files: a directory for this model alone, such as
    /// ``defaultPrefixCacheDirectory(forModelAt:)``. Nil keeps the cache in memory only.
    ///
    /// One process at a time: an engine that finds the directory in use by another runs without a disk
    /// tier, and logs it.
    public var prefixCacheDirectory: URL?

    /// Override for how images and video frames are fitted to a vision-language model's input size.
    /// When set, takes precedence over `vision.image_strategy` in the bundle's metadata.
    ///
    /// Only `CoreAISequentialEngine` applies it; the static-shape engine always letterboxes.
    public var imageStrategy: ImageStrategy?

    /// A directory for the prefix cache of the model at `modelURL`, under the user's caches directory.
    ///
    /// Named by the model's folder and a digest of its path and its files' sizes and modification
    /// dates, so a model exported again starts afresh rather than reuse another's state.
    public static func defaultPrefixCacheDirectory(forModelAt modelURL: URL) -> URL? {
        PrefixCacheStore.defaultDirectory(forModelAt: modelURL)
    }

    /// Well-known `assets` roles for tensor data.
    public enum TensorDataKey {
        /// INT8 per-layer embeddings table (`*_ple.safetensors`).
        public static let perLayerEmbeddings = "per_layer_embeddings"
        /// The expert sidecar of a streaming mixture-of-experts program (`experts.safetensors`, with
        /// `experts.json` next to it).
        package static let experts = "experts"
    }

    /// How a streaming mixture-of-experts program keeps and reads its experts.
    package var experts = ExpertStreamingOptions()

    /// Creates an options value with the variant and KV cache settings you specify.
    ///
    /// - Parameters:
    ///   - variant: The name of the engine variant to use, or `nil` to let the factory auto-detect
    ///     from the model. Defaults to `nil`.
    ///   - kvCacheStrategy: The KV cache allocation strategy. Defaults to `.auto`.
    ///   - kvCacheSize: The KV cache size in tokens, or `nil` to use the strategy's default size.
    ///     Defaults to `nil`.
    ///   - prefillChunkSize: Tokens per prefill chunk, or `nil` to use model/engine default.
    ///   - prefillChunkThreshold: Minimum prompt tokens to trigger chunking, or `nil` for default.
    ///   - prefillGraphPolicy: Whether to load the asset's `prefill` function. Defaults to `.auto`.
    ///   - tensorData: Tensor data URLs keyed by `auxiliary_assets` role. Defaults to empty.
    ///   - prefixCacheBytes: Bytes of earlier prompts' state to keep. Defaults to zero, off.
    ///   - prefixCacheDiskBytes: Bytes of disk the prefix cache may also use. Defaults to zero, off.
    ///   - prefixCacheDirectory: Where the prefix cache keeps its files. Defaults to nil, none.
    ///   - imageStrategy: Image preprocessing strategy, or `nil` to use the bundle's. Defaults to `nil`.
    public init(
        variant: String? = nil,
        kvCacheStrategy: KVCacheStrategy = .auto,
        kvCacheSize: Int? = nil,
        prefillChunkSize: Int? = nil,
        prefillChunkThreshold: Int? = nil,
        prefillGraphPolicy: PrefillGraphPolicy = .auto,
        tensorData: [String: URL] = [:],
        prefixCacheBytes: Int = 0,
        prefixCacheDiskBytes: Int = 0,
        prefixCacheDirectory: URL? = nil,
        imageStrategy: ImageStrategy? = nil
    ) {
        self.variant = variant
        self.kvCacheStrategy = kvCacheStrategy
        self.kvCacheSize = kvCacheSize
        self.prefillChunkSize = prefillChunkSize
        self.prefillChunkThreshold = prefillChunkThreshold
        self.prefillGraphPolicy = prefillGraphPolicy
        self.tensorData = tensorData
        self.prefixCacheBytes = prefixCacheBytes
        self.prefixCacheDiskBytes = prefixCacheDiskBytes
        self.prefixCacheDirectory = prefixCacheDirectory
        self.imageStrategy = imageStrategy
    }

    /// Returns the KV cache size in tokens that the engine uses for a given context length.
    ///
    /// When you set `kvCacheSize`, this method returns that value. Otherwise it returns the size
    /// that `kvCacheStrategy` provides for the context length.
    ///
    /// - Parameter maxContextLength: The maximum context length in tokens, from the model
    ///   configuration.
    /// - Returns: The KV cache size in tokens, or `nil` when the strategy is `.auto` and the
    ///   factory resolves the size at engine creation.
    public func resolvedKVCacheSize(maxContextLength: Int) -> Int? {
        if let explicitSize = kvCacheSize {
            return explicitSize
        }
        return kvCacheStrategy.defaultSize(maxContextLength: maxContextLength)
    }

    /// These options over a bundle's own tensor data: an entry given here wins over the bundle's,
    /// and every other option carries over unchanged.
    public func mergingTensorData(_ base: [String: URL]) -> EngineOptions {
        var merged = self
        merged.tensorData = base.merging(tensorData) { _, explicit in explicit }
        return merged
    }
}

extension EngineFactory {
    /// Determines the appropriate engine variant based on model structure.
    enum Variant: String, Sendable, CaseIterable {
        /// Core AI sequential engine (clean public API rewrite)
        case sequential = "coreai-sequential"

        /// Core AI pipelined engine (GPU)
        case pipelined = "coreai-pipelined"

        /// Static-shape engine (chunked static, Neural Engine)
        case staticShape = "static-shape"
    }
}

/// Settings of ``MoEStreamingEngine``: the compute unit its program is compiled for, and how it keeps
/// and reads the experts.
///
/// Package scope while streaming mixture-of-experts is a preview: ``EngineFactory`` picks the streaming
/// engine for a bundle with an expert sidecar on its own, and the tools in this package set these
/// options from their `--expert-*` flags.
package struct ExpertStreamingOptions: Sendable, Equatable {
    /// The compute unit the program is compiled for.
    package enum ComputeUnit: String, Sendable, CaseIterable {
        case neuralEngine = "neural-engine"
        case gpu
        case cpu
    }

    /// Which expert a full host cache evicts.
    package enum Policy: String, Sendable, CaseIterable {
        /// The least recently used.
        case lru
        /// The one with the lowest decaying use count.
        case lfu
    }

    /// How a layer's selected experts map to the block's expert inputs.
    package enum SlotOrder: String, Sendable, CaseIterable {
        /// Input `k` holds the `k`-th ranked expert.
        case routed
        /// An expert selected again keeps its input position; its route weight moves with it.
        case stable
    }

    /// The host cache size the options start with: 1 GiB, the tools' `--expert-cache-mb` default.
    package static let defaultCacheBytes = 1024 << 20

    package var computeUnit: ComputeUnit
    /// Bytes of the host expert cache; 0 for none (experts outside the block inputs are read from
    /// storage each time).
    package var cacheBytes: Int
    package var policy: Policy
    /// Read the experts the next layer's router predicts into the host cache while the current block
    /// runs. Takes effect only with a host cache (``cacheBytes`` above 0).
    package var prefetch: Bool
    package var slotOrder: SlotOrder
    /// Read experts without caching the sidecar's pages, so that the host cache is the only copy
    /// in memory and reads come from storage.
    package var bypassPageCache: Bool
    /// Sets of expert input buffers the layers take turns with (layer `i` uses set `i % inputSets`);
    /// 0 for one set per layer. Each set holds `top_k` experts of every part, so fewer sets free
    /// memory for the host cache, at the cost of the experts a layer's last call left in its inputs.
    package var inputSets: Int
    /// Write the experts the next layer's router predicts to that layer's inputs while the current
    /// block runs, so that between two calls only the mispredicted experts are copied. Takes effect
    /// only with ``prefetch`` and a host cache, for layers whose input set differs from the running
    /// block's (two or more sets); experts are then placed as ``SlotOrder/stable`` places them.
    package var fillAhead: Bool

    /// The defaults match the tools' `--expert-*` defaults: a 1 GiB host cache with prefetch and
    /// fill-ahead, which the cache makes effective.
    package init(
        computeUnit: ComputeUnit = .neuralEngine, cacheBytes: Int = defaultCacheBytes, policy: Policy = .lru,
        prefetch: Bool = true, slotOrder: SlotOrder = .routed, bypassPageCache: Bool = true, inputSets: Int = 2,
        fillAhead: Bool = true
    ) {
        self.computeUnit = computeUnit
        self.cacheBytes = cacheBytes
        self.policy = policy
        self.prefetch = prefetch
        self.slotOrder = slotOrder
        self.bypassPageCache = bypassPageCache
        self.inputSets = inputSets
        self.fillAhead = fillAhead
    }

    /// Throws for a value no engine can use: a negative ``cacheBytes`` or ``inputSets``. The engine
    /// checks its options with it, so it covers every initializer and later changes to the fields.
    package func validate() throws {
        guard cacheBytes >= 0 else {
            throw InferenceRuntimeError.invalidArgument(
                "the expert cache size must not be negative (got \(cacheBytes))")
        }
        guard inputSets >= 0 else {
            throw InferenceRuntimeError.invalidArgument(
                "the number of expert input sets must not be negative (got \(inputSets))")
        }
    }
}

extension EngineFactory {
    /// A ``MoEStreamingEngine`` when `modelURL` is a streaming mixture-of-experts program with an expert
    /// sidecar and no other variant was asked for; nil otherwise.
    static func makeExpertStreamingEngine(
        config: Data, modelURL: URL, options: EngineOptions
    ) async throws -> (any InferenceEngine)? {
        if let variant = options.variant, !["auto", "default"].contains(variant) { return nil }
        guard let sidecar = MoEStreamingEngine.expertSidecarURL(modelURL: modelURL, tensorData: options.tensorData),
            MoEStreamingEngine.isStreamingProgram(at: modelURL)
        else { return nil }
        var modelConfig = try ModelConfig(parsing: config)
        modelConfig.applyChunkingOverrides(
            prefillChunkSize: options.prefillChunkSize, prefillChunkThreshold: options.prefillChunkThreshold)
        CLILogger.log("EngineFactory: streaming MoE program with sidecar \(sidecar.path)")
        return try await MoEStreamingEngine(
            configuration: modelConfig, modelURL: modelURL, sidecarURL: sidecar, options: options)
    }
}
