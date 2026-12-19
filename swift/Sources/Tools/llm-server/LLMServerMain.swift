// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILMCommon
import CoreAILanguageModels
import CoreAIMemoryMeasurement
import CoreAIShared
import Foundation
import Hummingbird
import Metal
import Tokenizers

@main
struct LLMServer: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "llm-server",
        abstract: "Serve a Core AI LLM bundle over the chat-completions and completions HTTP APIs.",
        discussion: """
            A prototype LLM server engine, to be used for evaluations and to serve as an example for \
            integrating Core AI into high-performance agentic workflows. It serves a single exported LLM bundle.

            Build and run:
              uv run coreai.llm.export qwen3-0.6b
              swift run -c release llm-server --model exports/qwen3_0_6b_4bit_dynamic

            Several requests at once: export with --attention-mask batched --dynamic-batch-size 8, then start \
            the server with --concurrent-requests auto. New requests join the batch as rows free up.

            Eval harnesses: point the harness at http://127.0.0.1:8080/v1. Generation uses \
            /v1/chat/completions; log-likelihood scoring uses /v1/completions with echo and logprobs. \
            --replay runs a JSONL file of chat ("request") and scoring ("completion") lines without HTTP.

            Image input: on a vision-language bundle, chat messages take image_url content parts holding \
            base64 data URLs (data:image/png;base64,...). /v1/models lists the "vision" capability and \
            /health and /ready report modalities.vision when the model accepts images.

            Endpoints:
              POST /v1/chat/completions  chat generation: streaming (stream_options.include_usage), tools (tool_choice, parallel_tool_calls), reasoning_effort, image input, return_token_ids
              POST /v1/completions       prompt scoring: echo, logprobs
              GET  /v1/models            the served model and its capabilities (completion, vision)
              GET  /ready                readiness, modalities, KV-cache memory estimates and batch occupancy
              GET  /v1/stats             request and token counters
              GET  /health               liveness and modalities
            """
    )

    @Option(name: .customLong("model"), help: "Path to a model bundle directory")
    var modelPath: String

    @Option(help: "HTTP port to listen on")
    var port: Int = 8080

    @Option(name: .customLong("server-model-name"), help: "Model name in API responses (default: from metadata)")
    var serverModelName: String?

    @Option(help: "Maximum tokens to generate per request")
    var maxTokens: Int = 512

    @Option(help: "Default temperature (0.0 = greedy)")
    var temperature: Double = 0.7

    @Option(name: .customLong("top-k"), help: "Default Top-K sampling")
    var topK: Int?

    @Option(name: .customLong("top-p"), help: "Default Top-P sampling")
    var topP: Double?

    @Option(name: .customLong("min-p"), help: "Default Min-P sampling")
    var minP: Double?

    @Option(
        name: .customLong("replay"),
        help:
            "Process a JSONL request file and exit instead of serving over HTTP; runs the generation core directly. See CoreAILMCommon/ReplayTypes."
    )
    var replayPath: String?

    @Option(name: .customLong("replay-output"), help: "Write replay results JSONL here (default: stdout)")
    var replayOutput: String?

    @Flag(
        name: .customLong("replay-concurrent"),
        help: ArgumentHelp(
            "Run all --replay requests concurrently instead of one at a time. Use with --concurrent-requests N.")
    )
    var replayConcurrent: Bool = false

    @Option(
        name: .customLong("variant"),
        help: "Engine variant: auto, coreai-pipelined, coreai-sequential, static-shape")
    var inferenceEngineVariant: String = "default"

    @Option(name: .customLong("kv-cache-strategy"), help: "KV cache strategy: auto, growing, fixed_size")
    var kvCacheStrategy: KVCacheStrategy = .auto

    @Option(
        name: .customLong("prefill-graph"),
        help:
            "Load the 'prefill' graph: 'auto' (default, only if it fits the GPU working set), 'on' or 'off'."
    )
    var prefillGraphPolicy: PrefillGraphPolicy = .auto

    @Option(name: .customLong("kv-cache-initial-capacity"), help: "Initial KV cache capacity in tokens")
    var kvCacheInitialCapacity: Int?

    @OptionGroup var prefixCache: PrefixCacheOptions

    /// Megabytes of prefix cache the server keeps when `--prefix-cache-mb` isn't given.
    static let defaultPrefixCacheMB = EngineOptions.suggestedPrefixCacheBytes >> 20

    @Option(
        name: .customLong("chunk-size"),
        help: ArgumentHelp(
            "Prefill chunk size in tokens (default: 2048; 4096 on macOS with >=64GB memory)", visibility: .hidden
        )
    )
    var chunkSize: Int?

    @Option(
        name: .customLong("chunk-threshold"),
        help: ArgumentHelp("Minimum prompt tokens to trigger chunking (default: 2x chunk size)", visibility: .hidden)
    )
    var chunkThreshold: Int?

    @Option(
        name: .customLong("max-queue-depth"),
        help: "Max requests queued beyond the concurrent ones before returning 429")
    var maxQueueDepth: Int = 16

    @Option(
        name: .customLong("request-timeout"),
        help: ArgumentHelp(
            "End a chat reply after this many seconds holding the engine (queue time not counted), with the text so far and finish_reason length. Default: no limit.",
            valueName: "seconds"))
    var requestTimeout: Double?

    @Flag(
        name: .customLong("pad-slow-replies"),
        help: ArgumentHelp(
            "Pad a non-streamed reply that is not ready within \(nonStreamedGracePeriod.components.seconds) s "
                + "with spaces, so a client that hangs up "
                + "cancels it. An error after that arrives as a 200 with an error body."
        )
    )
    var padSlowReplies: Bool = false

    @Option(
        name: .customLong("batch-prefill-chunk"),
        help: ArgumentHelp(
            "With --concurrent-requests above 1, the most prompt tokens of a new request to prefill between "
                + "decode steps. Smaller values keep pauses in running streams shorter; larger values give the new "
                + "request its first token sooner. When nothing is decoding, the model's prefill chunk size is used."))
    var batchPrefillChunk: Int = BatchScheduler.defaultPrefillChunk

    @Option(
        name: .customLong("concurrent-requests"),
        help: ArgumentHelp(
            "Max requests decoded together in one batch: a number, or auto for the model's max batch size. "
                + "Values above 1 enable the batch scheduler when the model supports batching, and are ignored "
                + "with a warning otherwise.")
    )
    var concurrentRequests: String = "1"

    @Flag(
        name: .customLong("no-thinking"),
        help: "Disable thinking/reasoning (alias for --default-reasoning-effort none)"
    )
    var noThinking: Bool = false

    @Option(
        name: .customLong("default-reasoning-effort"),
        help: "Default reasoning_effort when a request omits it (none, low, medium, high)."
    )
    var defaultReasoningEffort: String?

    @Flag(
        name: .customLong("clear-coreai-cache"),
        help: "Clear Core AI cached specialization for this model before loading (forces re-specialization)"
    )
    var clearCoreAICache: Bool = false

    @Flag(help: "Enable verbose logging")
    var verbose: Bool = false

    func validate() throws {
        try prefixCache.validate(defaultMB: Self.defaultPrefixCacheMB)
        guard maxQueueDepth >= 0 else {
            throw ValidationError("--max-queue-depth must be >= 0 (got \(maxQueueDepth))")
        }
        // The upper bound keeps the Duration conversion from overflowing.
        if let requestTimeout, !(requestTimeout > 0 && requestTimeout <= 1_000_000) {
            throw ValidationError("--request-timeout must be in (0, 1000000] seconds (got \(requestTimeout))")
        }
        guard batchPrefillChunk >= 1 else {
            throw ValidationError("--batch-prefill-chunk must be >= 1 (got \(batchPrefillChunk))")
        }
        guard ConcurrentRequests(concurrentRequests) != nil else {
            throw ValidationError("--concurrent-requests must be auto or a number >= 1 (got \(concurrentRequests))")
        }
        do {
            _ = try ReasoningEffort.resolveDefault(
                defaultReasoningEffort: defaultReasoningEffort, noThinking: noThinking)
        } catch {
            throw ValidationError("\(error)")
        }
        // The startup defaults run() passes to SamplingConfiguration, which traps on these.
        if let error = SamplingConfiguration.parameterError(temperature, topK, topP, minP) {
            throw ValidationError(error.message(naming: error.parameter.commandLineFlag))
        }
    }

    func run() async throws {
        CLILogger.level = verbose ? 1 : 0

        let resolver = ModelPaths()
        guard let url = resolver.resolve(modelPath) else {
            print("Error: \(resolver.notFoundError(for: modelPath))")
            throw ExitCode.failure
        }

        let bundle = try LanguageModelBundle(from: url.path)
        try bundle.modelBundle.validateModelAssets()

        if clearCoreAICache {
            let cleared = try PreparedModel.clearCache(at: bundle.bundlePath)
            print("Cleared specialization cache for \(bundle.name) (\(cleared.count) component(s))")
        }

        // Resolve chunking config with CLI flags taking precedence over metadata.json.
        // A nil result preserves the lower layers (deprecated env var, memory-based default).
        let resolvedChunkSize = chunkSize ?? bundle.language.prefillChunkSize
        let resolvedChunkThreshold = chunkThreshold ?? bundle.language.prefillChunkThreshold

        let engineOptions = EngineOptions(
            variant: inferenceEngineVariant,
            kvCacheStrategy: kvCacheStrategy,
            kvCacheSize: kvCacheInitialCapacity,
            prefillChunkSize: resolvedChunkSize,
            prefillChunkThreshold: resolvedChunkThreshold,
            prefillGraphPolicy: prefillGraphPolicy,
            tensorData: bundle.tensorData,
            prefixCacheBytes: prefixCache.memoryBytes(defaultMB: Self.defaultPrefixCacheMB),
            prefixCacheDiskBytes: prefixCache.diskBytes,
            prefixCacheDirectory: prefixCache.diskBytes > 0
                ? EngineOptions.defaultPrefixCacheDirectory(forModelAt: bundle.bundlePath) : nil
        )

        let modelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.main)

        let cacheHit = PreparedModel.isCached(at: modelURL)

        if !verbose && replayPath == nil {
            print("\n⏳ Preparing AI asset from \(modelURL.lastPathComponent)...", terminator: "")
            fflush(stdout)
        }

        let modelLoadSpan = InstrumentsProfiler.beginModelLoad(name: bundle.name)

        let engineConfig = ModelConfig(bundle: bundle)
        // A vision-language bundle builds an engine that also takes images.
        let engine = try await EngineFactory.createEngine(bundle: bundle, options: engineOptions)
        if let warning = prefixCache.ignoredWarning(cacheEnabled: engine.prefixCacheEnabled) { print(warning) }

        let tokenizer = try await bundle.loadTokenizer()

        // Additional stop token IDs: from the tokenizer files, the bundle's eos_token_ids, and, for
        // agentic models, <|eot|>. Shared with llm-runner so both tools stop on the same tokens.
        let additionalEosTokenIds = RunnerPrompting.additionalStopTokenIds(bundle: bundle, tokenizer: tokenizer)

        let samplingConfig = SamplingConfiguration(
            temperature: temperature,
            topK: topK,
            topP: topP,
            minP: minP
        )
        try await engine.warmup(queryLength: 1, sampling: samplingConfig)

        modelLoadSpan.end()
        await Task.yield()

        let modelName = serverModelName ?? bundle.name
        let supportsLogprobs = engine.supportsLogits

        if !verbose && replayPath == nil {
            let prepareElapsed = await PerformanceMetrics.shared.modelLoadTime
            let cacheSuffix = cacheHit ? " (cache hit)" : ""
            print(" done in \(String(format: "%.3f", prepareElapsed))s\(cacheSuffix)\n")
        }

        let resolvedReasoningDefault = try ReasoningEffort.resolveDefault(
            defaultReasoningEffort: defaultReasoningEffort, noThinking: noThinking)

        let config = ServerConfig(
            modelName: modelName,
            defaultMaxTokens: maxTokens,
            defaultTemperature: temperature,
            defaultTopP: topP,
            defaultTopK: topK,
            defaultMinP: minP,
            defaultReasoningEffort: resolvedReasoningDefault,
            supportsLogprobs: supportsLogprobs,
            maxContextLength: bundle.maxContextLength,
            vocabSize: bundle.vocabSize,
            additionalEosTokenIds: additionalEosTokenIds,
            maxQueueDepth: maxQueueDepth,
            requestTimeout: requestTimeout.map { .seconds($0) },
            padsSlowReplies: padSlowReplies
        )

        // The scheduler holds up to --concurrent-requests plus --max-queue-depth requests, then rejects.
        var batchScheduler: BatchScheduler? = nil
        // Refuses new requests while the process is past the device's memory recommendation.
        let memoryGuard = MTLCreateSystemDefaultDevice().map { DeviceMemoryGuard(device: $0) }
        let requested = ConcurrentRequests(concurrentRequests) ?? .count(1)
        let sequentialEngine = engine as? CoreAISequentialEngine
        let supportsBatching = sequentialEngine?.supportsBatching ?? false
        let rows: Int
        do {
            rows = try requested.resolve(supportsBatching: supportsBatching, maxBatchSize: bundle.maxBatchSize)
        } catch {
            switch error {
            case .exceedsMaxBatchSize(let count, let maxBatchSize):
                throw ValidationError(
                    "--concurrent-requests \(count) exceeds the asset's max batch size \(maxBatchSize). "
                        + "Re-export with --dynamic-batch-size \(count) or higher, or lower --concurrent-requests."
                )
            }
        }
        if rows > 1, let sequentialEngine {
            if let reason = sequentialEngine.batchedPrefillUnsupportedReason {
                print("⚠️  --concurrent-requests \(concurrentRequests): serving one request at a time: \(reason)")
            } else {
                batchScheduler = try BatchScheduler(
                    engine: sequentialEngine, maxConcurrent: rows, maxQueued: maxQueueDepth,
                    prefillChunk: batchPrefillChunk)
                print("Batched serving: \(rows) concurrent requests (asset max batch \(bundle.maxBatchSize))")
            }
        } else if requested != .count(1), !supportsBatching {
            let reason =
                bundle.language.ngramHash != nil
                ? "Batched serving does not support n-gram bundles (language.ngram_hash)."
                : "Batched serving needs the coreai-sequential engine and an asset exported with --attention-mask batched."
            print("⚠️  --concurrent-requests \(concurrentRequests): serving one request at a time. \(reason)")
        }

        let state = ServerState(
            engine: engine,
            tokenizer: tokenizer,
            config: config,
            visionConfig: bundle.visionConfig,
            batchServing: batchScheduler.map { (scheduler: $0, modelConfig: engineConfig) },
            memoryGuard: memoryGuard,
            // A tokenizer loaded from the Hub instead of the bundle keeps mapping `developer` to `system`.
            templateKnowsDeveloperRole: bundle.tokenizerPath.flatMap(LanguageConfig.chatTemplateSource(in:))?
                .contains("developer") ?? false
        )
        // Loaded and warmed, with the batch session allocated: where the process stands from here on.
        memoryGuard?.report(
            after: "load",
            advice: "Lower --concurrent-requests, --kv-cache-initial-capacity or --chunk-size to give memory back.")
        memoryGuard?.arm()

        if let replayPath {
            try await ReplayRunner.run(
                inputPath: replayPath, outputPath: replayOutput, state: state,
                concurrent: replayConcurrent)
            return
        }

        if verbose {
            print("Model: \(modelName)")
            print("  Engine: \(type(of: engine))")
            print("  Logprobs: \(supportsLogprobs ? "supported" : "not supported (use --variant coreai-sequential)")")
            print("  Context: \(bundle.maxContextLength) tokens")
            print("  Image input: \(state.vision != nil ? "supported" : "not supported")")
            print("  Default reasoning effort: \(config.defaultReasoningEffort ?? "template default")")
            print("  Max queue depth: \(maxQueueDepth)")
            if let requestTimeout { print("  Request timeout: \(requestTimeout) s") }
            if padSlowReplies { print("  Slow non-streamed replies: padded") }
            let topKStr = topK.map { "\($0)" } ?? "nil"
            let topPStr = topP.map { "\($0)" } ?? "nil"
            print("  Sampling: temperature=\(temperature), topK=\(topKStr), topP=\(topPStr)")
        }

        print("Serving \(modelName) on http://127.0.0.1:\(port)")
        if verbose {
            print("  POST /v1/chat/completions   (generate_until)")
            if supportsLogprobs {
                print("  POST /v1/completions        (loglikelihood)")
            }
            print("  GET  /v1/models")
            print("  GET  /v1/stats")
            print("  GET  /health")
            print("  GET  /ready")
        }
        print("")

        try await startServer(state: state, port: port)
    }
}

extension SamplingParameterError.Parameter {
    /// The `llm-server` flag that sets this startup default. The server takes only the four
    /// sampling defaults below, so `validate()` never reports the others.
    fileprivate var commandLineFlag: String {
        switch self {
        case .temperature: "--temperature"
        case .topK: "--top-k"
        case .topP: "--top-p"
        case .minP: "--min-p"
        case .repetitionPenalty: "--repetition-penalty"
        case .repetitionPenaltyWindow: "--repetition-penalty-window"
        case .frequencyPenalty: "--frequency-penalty"
        case .presencePenalty: "--presence-penalty"
        case .backend: "--sampler"
        }
    }
}
