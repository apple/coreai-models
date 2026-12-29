// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

// Based on mlx-lm benchmark (https://github.com/ml-explore/mlx-lm)

import ArgumentParser
import CoreAI
import CoreAILanguageModels
import CoreAIMemoryMeasurement
import CoreAIShared
import Foundation
import Metal

@main
struct Main {
    static func main() async throws {
        #if os(macOS)
        let arguments = CommandLine.arguments
        if arguments.count == 3, arguments[1] == RootMemoryHelper.argument, let clientPid = pid_t(arguments[2]) {
            RootMemoryHelper.run(clientPid: clientPid)
            return
        }
        if arguments.count > 3, arguments[1] == RootMemoryHelper.terminalArgument {
            RootMemoryHelper.runOnTerminal(arguments[2], command: Array(arguments[3...]))
        }
        #endif
        await LLMBenchmark.main()
    }
}

struct LLMBenchmark: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "llm-benchmark",
        abstract: "LLM inference benchmark for CoreAI models"
    )

    @Option(name: .customLong("model"), help: "Path to a model bundle directory")
    var model: String

    @Option(name: [.customShort("p"), .customLong("prompt-tokens")], help: "Length of prompt")
    var promptTokens: Int = 512

    @Option(name: [.customShort("g"), .customLong("generation-tokens")], help: "Length of completion")
    var generationTokens: Int = 1024

    @Option(name: [.customShort("n"), .customLong("num-trials")], help: "Number of timing trials")
    var numTrials: Int = 5

    @Option(name: .long, help: "Random seed for synthetic prompt")
    var seed: UInt64 = 0

    @Option(
        name: [.customShort("c"), .customLong("concurrency")],
        help:
            "Requests in flight at once through the continuous-batching scheduler, each with its own prompt. Up to the model's max batch size decode together; the rest queue for a free row, as on llm-server. Above 1, needs the coreai-sequential engine and a model exported with --attention-mask batched."
    )
    var concurrency: Int = 1

    @Option(name: .customLong("kv-cache-initial-capacity"), help: "Initial KV cache capacity in tokens")
    var kvCacheInitialCapacity: Int?

    @Option(
        name: .customLong("prefill-graph"),
        help:
            "Load the 'prefill' graph: 'auto' (default, only if it fits the GPU working set), 'on' or 'off'."
    )
    var prefillGraphPolicy: PrefillGraphPolicy = .auto

    @Option(name: .customLong("output-json"), help: "Write summary JSON to file")
    var outputJson: String?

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

    @Flag(
        name: .customLong("clear-coreai-cache"),
        help: "Clear Core AI cached specialization for this model before loading (forces re-specialization)"
    )
    var clearCoreAICache: Bool = false

    @Option(
        name: .customLong("inference-engine-variant"),
        help: "Engine variant. The default picks one from the model: coreai-sequential when it has an attn_mask input.")
    var inferenceEngineVariant: String = "default"

    @Option(
        name: .customLong("batch-size"),
        help:
            "Number of requests to run as one batch. Defaults to the graph's static batch dimension. A dynamic-batch graph reports 1, so set this explicitly. Above 1, needs a model exported with --attention-mask batched."
    )
    var batchSize: Int?

    @OptionGroup var memoryOptions: MemoryOptions

    @OptionGroup var expertStreaming: ExpertStreamingArguments

    func validate() throws {
        if promptTokens < 1 { throw ValidationError("--prompt-tokens must be >= 1") }
        if generationTokens < 1 { throw ValidationError("--generation-tokens must be >= 1") }
        if numTrials < 1 { throw ValidationError("--num-trials must be >= 1") }
        if let b = batchSize, b < 1 { throw ValidationError("--batch-size must be >= 1") }
        if concurrency < 1 { throw ValidationError("--concurrency must be >= 1") }
        if concurrency > 1, let b = batchSize, b > 1 {
            throw ValidationError(
                "--batch-size steps identical rows in lockstep and --concurrency runs separate requests; pick one")
        }
        if !FileManager.default.fileExists(atPath: model) {
            throw ValidationError("Model path not found: \(model)")
        }
    }

    func run() async throws {
        #if DEBUG
        print("Note: built in Debug mode. For more reliable results, build with -c release.")
        #endif

        let bundle = try LanguageModelBundle(from: model)
        try bundle.modelBundle.validateModelAssets()
        // Refused before the cache is cleared or memory measurement starts.
        if bundle.language.latentReasoning != nil, let problem = latentReasoningProblem {
            throw ValidationError(problem)
        }
        let vocabSize = bundle.vocabSize

        let modelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.main)

        if clearCoreAICache {
            let cleared = try PreparedModel.clearCache(at: bundle.bundlePath)
            print("\n🗑️  Cleared specialization cache for \(bundle.name) (\(cleared.count) component(s))")
        }

        // Detect an existing cached specialization before loading so we can annotate the load
        // time below. This only inspects the cache; it never triggers specialization.
        let cacheHit = PreparedModel.isCached(at: modelURL)

        // Initialize memory measurement, if activated by memoryOptions flag(s)
        // Do this before starting "Preparing..."
        let measurement = MemoryMeasurement(
            options: memoryOptions, modelPath: bundle.bundlePath.path, runPhase: "trials")

        let engineConfig = ModelConfig(bundle: bundle)
        let configData = try JSONEncoder().encode(engineConfig)
        print("\n⏳ Preparing AI asset from \(modelURL.lastPathComponent)...", terminator: "")
        fflush(stdout)
        // Resolve chunking config with CLI flags taking precedence over metadata.json.
        // A nil result preserves the lower layers (deprecated env var, memory-based default).
        let resolvedChunkSize = chunkSize ?? bundle.language.prefillChunkSize
        let resolvedChunkThreshold = chunkThreshold ?? bundle.language.prefillChunkThreshold
        var engineOptions = EngineOptions(
            variant: inferenceEngineVariant,
            kvCacheSize: kvCacheInitialCapacity,
            prefillChunkSize: resolvedChunkSize,
            prefillChunkThreshold: resolvedChunkThreshold,
            prefillGraphPolicy: prefillGraphPolicy,
            tensorData: bundle.tensorData,
            // Every trial prefills the same prompt; a cache would time the restore, not the prefill.
            prefixCacheBytes: 0
        )
        engineOptions.experts = expertStreaming.options

        if let reasoning = bundle.language.latentReasoning {
            try await runLatentReasoning(
                bundle: bundle, reasoning: reasoning, options: engineOptions, cacheHit: cacheHit,
                measurement: measurement)
            return
        }

        measurement?.begin("prepare")
        let prepareStart = SuspendingClock.now
        let engine = try await EngineFactory.createEngine(
            config: configData,
            modelURL: modelURL,
            options: engineOptions
        )
        let prepareSeconds = (SuspendingClock.now - prepareStart).inSeconds
        print(" done in \(fmt(prepareSeconds))s")

        if concurrency > 1 {
            guard let seq = engine as? CoreAISequentialEngine, seq.supportsBatching else {
                throw ValidationError(
                    "--concurrency \(concurrency) needs the coreai-sequential engine and a model exported "
                        + "with --attention-mask batched --dynamic-batch-size N")
            }
            try await runConcurrent(
                engine: seq, bundle: bundle, prepareSeconds: prepareSeconds, cacheHit: cacheHit,
                measurement: measurement)
            return
        }

        let prompt = randomPrompt(vocabSize: vocabSize, count: promptTokens, seed: seed)
        let sampling = SamplingConfiguration(temperature: 0)

        // A dynamic-batch graph's batch dimension is symbolic and detects as 1, so it needs an
        // explicit --batch-size.
        let detectedBatch = (engine as? CoreAISequentialEngine)?.declaredBatchSize ?? 1
        let effectiveBatch = batchSize ?? detectedBatch
        if effectiveBatch > bundle.maxBatchSize {
            throw ValidationError(
                "--batch-size \(effectiveBatch) exceeds the asset's max batch size \(bundle.maxBatchSize). "
                    + "Re-export with --dynamic-batch-size >= \(effectiveBatch), or lower --batch-size.")
        }
        if effectiveBatch > 1 {
            guard engine is CoreAISequentialEngine else {
                throw ValidationError(
                    "batched benchmarking with batch size \(effectiveBatch) needs the coreai-sequential engine "
                        + "and a model exported with --attention-mask batched")
            }
            let source = batchSize != nil ? "requested" : "auto-detected from model"
            print("🧵 Batch size: \(effectiveBatch) (\(source); benchmarking \(effectiveBatch) rows together)")
        }

        func oneTrial() async throws -> TrialResult {
            if effectiveBatch > 1, let seq = engine as? CoreAISequentialEngine {
                return try await runBatchedTrial(engine: seq, prompt: prompt, batchSize: effectiveBatch)
            }
            return try await runTrial(engine: engine, prompt: prompt, sampling: sampling)
        }

        let streaming = engine as? any ExpertStreamingEngine
        // Counts over the warmup and every trial. The memory check's revisit run comes after them, so
        // the report is taken before it starts.
        var expertReport: [String]?
        try await measure(
            bundle: bundle, prepareSeconds: prepareSeconds, cacheHit: cacheHit, batchSize: effectiveBatch,
            measurement: measurement, oneTrial: oneTrial
        ) {
            expertReport = streaming?.expertStreamingReport
            _ = try await runTrial(engine: engine, prompt: prompt, sampling: sampling, maxTokens: 16)
        }
        if let lines = expertReport ?? streaming?.expertStreamingReport {
            print("\n🧩 Expert streaming:")
            for line in lines { print("   " + line) }
        }
    }

    /// Why a latent-reasoning bundle cannot run with these options, or nil: it runs one request on
    /// the pipelined latent-reasoning engine.
    var latentReasoningProblem: String? {
        if inferenceEngineVariant != "default" {
            return "--inference-engine-variant does not apply to a latent-reasoning bundle, which runs on the "
                + "pipelined latent-reasoning engine"
        }
        if let b = batchSize, b > 1 {
            return "--batch-size above 1 is not supported for a latent-reasoning bundle"
        }
        if concurrency > 1 {
            return "--concurrency above 1 is not supported for a latent-reasoning bundle"
        }
        if !expertStreaming.givenFlags.isEmpty {
            return "\(expertStreaming.givenFlags.joined(separator: ", ")) apply to a streaming mixture-of-experts "
                + "model, not to a latent-reasoning bundle"
        }
        return nil
    }

    /// A bundle that declares `language.latent_reasoning` runs on the pipelined latent-reasoning
    /// engine: the prompt is prefilled, then exactly `generationTokens` single-position steps run,
    /// with EOS and tool calls ignored. The model's control graph decides each step, so some steps
    /// are latent (the previous `latent_next` fed back) rather than sampled text; both are one
    /// q = 1 forward of `main`.
    private func runLatentReasoning(
        bundle: LanguageModelBundle, reasoning base: LatentReasoningConfig, options: EngineOptions,
        cacheHit: Bool, measurement: MemoryMeasurement?
    ) async throws {
        var reasoning = base
        // One uniform draw per step of the fixed-length decode.
        reasoning.maxResponseTokens = generationTokens
        measurement?.begin("prepare")
        let prepareStart = SuspendingClock.now
        let engine = try await EngineFactory.makeLatentReasoningPipelinedEngine(
            bundle: bundle, reasoning: reasoning, options: options)
        let prepareSeconds = (SuspendingClock.now - prepareStart).inSeconds
        print(" done in \(fmt(prepareSeconds))s")
        print(
            "🧠 Latent reasoning: pipelined latent engine, \(generationTokens) decode steps per trial ignoring EOS "
                + "and tool calls; the model takes latent steps where it chooses (counted per trial)")

        let prompt = randomPrompt(vocabSize: bundle.vocabSize, count: promptTokens, seed: seed)
        let presence = try LatentPresenceBuffer(
            device: engine.commandQueue.device, vocabSize: engine.vocabSize,
            penalty: Float(reasoning.repetitionPenalty))
        presence.add(prompt)
        var rng = SeededRandomNumberGenerator(seed: seed)
        let randoms = (0..<generationTokens).map { _ in Float.random(in: 0..<1, using: &rng) }

        func oneTrial(maxSteps: Int) async throws -> TrialResult {
            try await runLatentTrial(
                engine: engine, prompt: prompt, presence: presence, randoms: randoms, maxSteps: maxSteps)
        }
        try await measure(
            bundle: bundle, prepareSeconds: prepareSeconds, cacheHit: cacheHit, batchSize: 1,
            measurement: measurement,
            oneTrial: { try await oneTrial(maxSteps: generationTokens) },
            revisit: { _ = try await oneTrial(maxSteps: 16) })
    }

    /// Runs the warmup and the timed trials, then the memory check (`revisit`: a short untimed run
    /// after the mapped model files are dropped), prints the summary and writes the JSON report.
    private func measure(
        bundle: LanguageModelBundle, prepareSeconds: Double, cacheHit: Bool, batchSize effectiveBatch: Int,
        measurement: MemoryMeasurement?, oneTrial: () async throws -> TrialResult,
        revisit: () async throws -> Void
    ) async throws {
        // Warmup
        measurement?.begin("warmup")
        print("\n⚙️  Warming up engine...", terminator: "")
        fflush(stdout)
        let warmupStart = SuspendingClock.now
        _ = try await oneTrial()
        let warmupSeconds = (SuspendingClock.now - warmupStart).inSeconds
        print(" done in \(fmt(warmupSeconds))s")

        // Timed trials
        print("\n🔄 Benchmarking with \(promptTokens) prompt tokens, \(generationTokens) generation tokens\n")
        var trials: [TrialResult] = []

        for i in 0..<numTrials {
            measurement?.begin("trial \(i + 1)")
            let r = try await oneTrial()
            trials.append(r)
            if i > 0 { print() }
            print("🧪 Trial \(i + 1)")
            print("⚡ Prompt:     \(fmt(r.promptTps)) tokens/sec")
            print("🏃 Generation: \(fmt(r.genTps)) tokens/sec")
            if let latentSteps = r.latentSteps {
                print("🧠 Latent:     \(latentSteps) of \(generationTokens) steps")
            }
        }

        // A short untimed run after the memory check drops the mapped model files, to see which the model needs.
        // It prefills the trials' full prompt so it touches the same weights they did, such as every expert an
        // MoE model routed to, and the same prefill functions; a few generated tokens cover decode.
        let memory = try await measurement?.finish(generate: revisit)

        let n = Double(trials.count)
        let avgPrompt = trials.map(\.promptTps).reduce(0, +) / n
        let avgGen = trials.map(\.genTps).reduce(0, +) / n
        print("\n📊 Benchmark Summary:")
        print(String(repeating: "=", count: 50))
        let cacheSuffix = cacheHit ? " (cache hit)" : ""
        print("Prepare:     \(fmt(prepareSeconds))s\(cacheSuffix)")
        print("Warmup:      \(fmt(warmupSeconds))s")
        if effectiveBatch > 1 {
            print("Batch:       \(effectiveBatch) rows (the prompt and generation rates below are totals across rows)")
        }
        print("Prompt:      \(fmt(avgPrompt)) tokens/sec")
        print("Generation:  \(fmt(avgGen)) tokens/sec")
        if let memory {
            for line in memory.summaryLines() { print(line) }
        }
        print(String(repeating: "=", count: 50))

        if let memory { measurement?.chart(memory: memory, cacheHit: cacheHit) }
        try measurement?.writeCSVIfRequested()

        if let path = outputJson {
            let report = BenchmarkReport(
                model: bundle.name,
                promptTokens: promptTokens,
                generationTokens: generationTokens,
                numTrials: numTrials,
                batchSize: effectiveBatch,
                prepareSeconds: prepareSeconds,
                cacheHit: cacheHit,
                warmupSeconds: warmupSeconds,
                trials: trials,
                averages: BenchmarkReport.Averages(
                    promptTps: avgPrompt, generationTps: avgGen),
                peakMemory: memory?.json
            )
            try writeJSON(report: report, path: path)
        }
    }

    // MARK: - Trial

    private func runTrial(
        engine: any InferenceEngine,
        prompt: [Int32],
        sampling: SamplingConfiguration,
        maxTokens: Int? = nil
    ) async throws -> TrialResult {
        // Brief pause for engine to finish prior async work before reset
        try? await Task.sleep(for: .milliseconds(50))
        try await engine.reset()

        let options = InferenceOptions.extend(maxTokens: maxTokens ?? generationTokens)
        let start = SuspendingClock.now
        let stream = try await engine.generate(
            with: prompt, samplingConfiguration: sampling, inferenceOptions: options
        )

        var promptTime: Double = 0
        var genStart = SuspendingClock.now
        var count = 0

        for try await _ in stream {
            if promptTime == 0 {
                let now = SuspendingClock.now
                promptTime = seconds(from: start, to: now)
                genStart = now
            }
            count += 1
        }

        let genTime = seconds(from: genStart, to: .now)
        let promptTps = promptTime > 0 ? Double(prompt.count) / promptTime : 0
        let decodeCount = max(0, count - 1)
        let genTps = genTime > 0 ? Double(decodeCount) / genTime : 0

        return TrialResult(promptTps: promptTps, genTps: genTps)
    }

    /// Runs `batchSize` copies of the prompt as one batch. Rates are totals across rows. No EOS is
    /// set, so every row generates `generationTokens` tokens.
    private func runBatchedTrial(
        engine: CoreAISequentialEngine,
        prompt: [Int32],
        batchSize: Int
    ) async throws -> TrialResult {
        try? await Task.sleep(for: .milliseconds(50))
        let rows = Array(repeating: prompt, count: batchSize)
        let configs = Array(repeating: SamplingConfiguration(temperature: 0), count: batchSize)
        let r = try await engine.lockstepBatchedGenerate(
            promptRows: rows, configs: configs, maxNewTokens: generationTokens, eosTokenIds: [])
        let generatedPerRow = r.tokens.first?.count ?? 0
        let promptTps = r.prefillSeconds > 0 ? Double(batchSize * promptTokens) / r.prefillSeconds : 0
        let genTps = r.decodeSeconds > 0 ? Double(batchSize * generatedPerRow) / r.decodeSeconds : 0
        return TrialResult(promptTps: promptTps, genTps: genTps)
    }

    /// One latent-reasoning trial: prefill tok/s is the prompt over the time to the first step's
    /// report (the last prompt token's forward and its decision), and decode tok/s is the engine's
    /// step rate between the first and the last step's completion, so both match `runTrial`.
    private func runLatentTrial(
        engine: LatentReasoningPipelinedEngine, prompt: [Int32], presence: LatentPresenceBuffer, randoms: [Float],
        maxSteps: Int
    ) async throws -> TrialResult {
        try await engine.resetTrajectory(randoms: randoms)
        let state = LatentStepState(latent: false, inThink: false, latentSteps: 0, textSteps: 0)
        let start = SuspendingClock.now
        var promptTime: Double = 0
        var latentSteps = 0
        let timing = try await engine.run(
            feeding: prompt, from: state, presence: presence, maxSteps: maxSteps
        ) { report in
            if promptTime == 0 { promptTime = seconds(from: start, to: .now) }
            if report.event == .latent { latentSteps += 1 }
            return true
        }
        let promptTps = promptTime > 0 ? Double(prompt.count) / promptTime : 0
        let genTps = timing.seconds > 0 ? Double(timing.steps) / timing.seconds : 0
        return TrialResult(promptTps: promptTps, genTps: genTps, latentSteps: latentSteps)
    }

    // MARK: - Helpers

    func randomPrompt(vocabSize: Int, count: Int, seed: UInt64) -> [Int32] {
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        var out = [Int32]()
        out.reserveCapacity(count)
        let v = UInt64(vocabSize)
        for _ in 0..<count {
            state = state &+ 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            out.append(Int32(z % v))
        }
        return out
    }

    private func seconds(from start: SuspendingClock.Instant, to end: SuspendingClock.Instant) -> Double {
        (end - start).inSeconds
    }

    func fmt(_ v: Double) -> String {
        String(format: "%.3f", v)
    }

    // MARK: - JSON output

    func writeJSON(report: BenchmarkReport, path: String) throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        let url = URL(fileURLWithPath: NSString(string: path).expandingTildeInPath)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
        print("Wrote: \(path)")
    }
}

// MARK: - Codable Report

/// One trial. The optional fields are left out of the JSON when unset: `perRequestGenTps`,
/// `endToEndTps` and `meanTtftSeconds` are a `--concurrency` run's, `latentSteps` a
/// latent-reasoning bundle's.
struct TrialResult: Codable {
    let promptTps: Double
    let genTps: Double
    var perRequestGenTps: Double?
    var endToEndTps: Double?
    var meanTtftSeconds: Double?
    /// Latent-reasoning bundles: steps that fed `latent_next` back instead of a token.
    var latentSteps: Int?
}

struct BenchmarkReport: Codable {
    let model: String
    let promptTokens: Int
    let generationTokens: Int
    let numTrials: Int
    /// Rows decoded in lockstep (`--batch-size`); 1 for a `--concurrency` run, which has none.
    let batchSize: Int
    /// Requests in flight at once, for a `--concurrency` run.
    var concurrency: Int?
    /// Of `concurrency`, how many the scheduler decodes at once; the rest queue.
    var residentRows: Int?
    let prepareSeconds: Double
    let cacheHit: Bool
    let warmupSeconds: Double
    let trials: [TrialResult]
    let averages: Averages
    /// nil, and left out of the JSON, unless memory is measured.
    let peakMemory: PeakMemoryJSON?

    /// With several requests at once, `promptTps` and `generationTps` are totals across them, as
    /// for `--batch-size`; `perRequestGenerationTps` is what one of them sees. See `TrialResult`.
    struct Averages: Codable {
        let promptTps: Double
        let generationTps: Double
        var perRequestGenerationTps: Double?
        var endToEndTps: Double?
        var meanTtftSeconds: Double?
    }
}

extension PrefillGraphPolicy: ExpressibleByArgument {}
