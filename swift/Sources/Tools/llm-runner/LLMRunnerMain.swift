// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAI
import CoreAILanguageModels
import CoreAIMemoryMeasurement
import CoreAIShared
import CoreImage
import Darwin
import Foundation
import Tokenizers

extension SamplingConfiguration.Backend: ExpressibleByArgument {}

/// Warmup mode for inference engines.
///
/// - `default`: engine-specific default behavior
///   - Core AI pipelined: warm decode shape [1] + prefill shape [256] (<1s)
///   - Core AI static-shape: bank warmup all bucket shapes (~2.6s)
/// - `off` / `none`: skip warmup entirely
/// - `exact`: warm a specific shape (requires `--warmup-length N`)
enum WarmupMode: ExpressibleByArgument, Equatable {
    case defaultMode
    case off
    case exact

    init?(argument: String) {
        switch argument.lowercased() {
        case "default": self = .defaultMode
        case "off", "none": self = .off
        case "exact": self = .exact
        default: return nil
        }
    }

    var defaultValueDescription: String {
        switch self {
        case .defaultMode: return "default"
        case .off: return "off"
        case .exact: return "exact"
        }
    }
}

extension ImageStrategy: ExpressibleByArgument {}

enum ImageInfoMode: String, ExpressibleByArgument, Sendable {
    case on
    case off
    case auto
}

extension FrameSamplingStrategy: ExpressibleByArgument {
    public init?(argument: String) {
        switch argument.lowercased() {
        case "uniform": self = .uniform(count: defaultVideoFrameCount)
        case "fps": self = .fps(rate: 1.0, maxFrames: defaultVideoFrameCount)
        default: return nil
        }
    }
}

@main
struct Main {
    static func main() async throws {
        #if os(macOS)
        // llm-runner relaunches itself under sudo as the helper that reads the Neural Engine services' memory.
        let arguments = CommandLine.arguments
        if arguments.count == 3, arguments[1] == RootMemoryHelper.argument, let clientPid = pid_t(arguments[2]) {
            RootMemoryHelper.run(clientPid: clientPid)
            return
        }
        if arguments.count > 3, arguments[1] == RootMemoryHelper.terminalArgument {
            RootMemoryHelper.runOnTerminal(arguments[2], command: Array(arguments[3...]))
        }
        #endif
        await LLMRunner.main()
    }
}

struct LLMRunner: AsyncParsableCommand, Sendable {
    static let configuration = CommandConfiguration(
        commandName: "llm-runner",
        abstract: "Run LLM models using CoreAI inference engines"
    )

    @Option(
        name: .customLong("model"),
        help: "Path to a model bundle directory"
    )
    var model: String?

    @Option(help: "Input text prompt for generation (default: 'Hello, how are you?')")
    var prompt: String?

    @Option(name: .customLong("prompt-file"), help: "Read prompt text from file (UTF-8 text file)")
    var promptFile: String?

    @Option(
        name: .customLong("raw-tokens"),
        help:
            "JSON file with pre-tokenized tokens to use as the context: {\"tokens\": [...]}. Generates from them; to score a forced continuation instead, add --raw-continuation"
    )
    var rawTokens: String?

    @Option(
        name: .customLong("raw-continuation"),
        help:
            "JSON file with token ids to score as a forced continuation of --raw-tokens: {\"tokens\": [...]} (requires --print-logits or --save-logits)"
    )
    var rawContinuation: String?

    /// Defaults of `--max-tokens` and `--temperature`. The options are optional so a
    /// latent-reasoning run can tell a given value from the default.
    static let defaultMaxTokens = 50
    static let defaultTemperature = 0.7

    @Option(name: .customLong("max-tokens"), help: "Maximum number of tokens to generate (default: 50)")
    var maxTokensOption: Int?
    var maxTokens: Int { maxTokensOption ?? Self.defaultMaxTokens }

    @Option(
        name: .customLong("temperature"),
        help:
            "Temperature for sampling (0.0 = greedy, higher = more random; default: 0.7). On a latent-reasoning bundle: overrides the bundle's temperature."
    )
    var temperatureOption: Double?
    var temperature: Double { temperatureOption ?? Self.defaultTemperature }

    @Option(
        name: .customLong("top-k"),
        help:
            "Top-K sampling: only consider K most likely tokens (e.g., 50). On a latent-reasoning bundle: overrides the bundle's top_k."
    )
    var topK: Int?

    @Option(
        name: .customLong("top-p"),
        help:
            "Top-P (nucleus) sampling: consider tokens in top P probability mass (e.g., 0.9). On a latent-reasoning bundle: overrides the bundle's top_p."
    )
    var topP: Double?

    @Option(
        name: .customLong("min-p"),
        help: "Min-P sampling: keep tokens with probability >= minP × max probability (e.g., 0.05)")
    var minP: Double?

    @Option(
        name: .customLong("repetition-penalty"),
        help:
            "Repetition penalty factor (>= 1.0). Penalizes tokens that appeared in recent generation (e.g., 1.2). On a latent-reasoning bundle: overrides the bundle's repetition_penalty (applied over the whole context)."
    )
    var repetitionPenalty: Double?

    @Option(
        name: .customLong("repetition-penalty-window"),
        help: "Number of recent tokens to consider for repetition penalty (default: all; GPU engine caps at 256)")
    var repetitionPenaltyWindow: Int?

    @Option(
        name: .customLong("sampling-strategy"),
        help:
            "Sampling strategy. Options: 'temperature' (default), 'greedy'. On a latent-reasoning bundle, 'greedy' means temperature 0."
    )
    var samplingStrategyOption: String?
    var samplingStrategy: String { samplingStrategyOption ?? "temperature" }

    @Option(
        name: .customLong("sampler"),
        help:
            "Sampler backend: 'default' (the best known sampler; today 'reference'), 'reference', or 'bnns' (BNNSGraph, the same distribution; not with --seed). The GPU pipelined engine accepts only 'default'."
    )
    var sampler: SamplingConfiguration.Backend = .default

    @Flag(help: "Use synchronous sampling (disabled by default). Useful for isolating inference bottlenecks")
    var synchronousSampling: Bool = false

    @Option(
        name: .customLong("json-schema"),
        help:
            "Constrain output to match a JSON schema. Accepts a JSON schema string or a file path. Example: '{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}},\"required\":[\"name\"]}'"
    )
    var jsonSchema: String?

    @Option(
        name: .customLong("json-max-whitespace"),
        help:
            "With --json-schema: most whitespace characters allowed between two JSON tokens (default: 32; 0 for no limit). Ends a model that keeps emitting whitespace after the last value; output that stays within the limit is unchanged."
    )
    var jsonMaxWhitespace: Int = ConstrainedGenerationSession.defaultMaxWhitespaceCount

    /// The whitespace limit named by `--json-max-whitespace`; nil for no limit.
    private var maxWhitespaceCount: Int? { jsonMaxWhitespace > 0 ? jsonMaxWhitespace : nil }

    @Flag(
        name: .customLong("speculative"),
        help:
            "Self-speculative decoding with the bundle's draft head (the 'drafter' component of metadata.json, added by models/gemma4/export_drafter.py --bundle). The head drafts from the target's hidden states and shared K/V, so --model must be exported with --emit-hidden-states. Combines with --prompt-lookup and, under greedy decoding, --json-schema."
    )
    var speculative: Bool = false

    @Option(
        name: .customLong("drafter-top-k"),
        help:
            "With --speculative: centroids whose candidates the draft head's scan scores (default: \(DraftScan.defaultTopK))."
    )
    var drafterTopK: Int?

    @Option(
        name: .customLong("draft-head-pack"),
        help:
            "With --speculative: run the draft head on the CPU from this pack (draft_head.safetensors from models/gemma4/export_draft_pack.py) instead of the bundle's draft head program, which the bundle then need not ship. The target still needs --emit-hidden-states."
    )
    var draftHeadPack: String?

    @Option(
        name: .customLong("grammar-proposal-max"),
        help:
            "With --json-schema and speculative decoding: most tokens the grammar may propose in one verify block when it fully determines the next span (0 disables; default \(GrammarConstraint.defaultForcedRunLimit), at most \(GrammarConstraint.maxForcedRunLimit), the grammar's rollback budget less the anchor)."
    )
    var grammarProposalMax: Int?

    @Option(
        name: .customLong("inference-engine-variant"), help: "Model inference engine variant. Defaults to 'default'")
    var inferenceEngineVariantOption: String?
    var inferenceEngineVariant: String { inferenceEngineVariantOption ?? "default" }

    @Option(
        name: .customLong("kv-cache-strategy"),
        help:
            "KV cache memory strategy: 'auto' (default), 'growing', 'chunked', or 'fixed_size'. Auto selects 'growing' for compatible models, 'fixed_size' for legacy models."
    )
    var kvCacheStrategy: KVCacheStrategy = .auto

    @Option(
        name: .customLong("prefill-graph"),
        help:
            "Load the 'prefill' graph: 'auto' (default, only if it fits the GPU working set), 'on' or 'off'."
    )
    var prefillGraphPolicy: PrefillGraphPolicy = .auto

    @Option(
        name: .customLong("kv-cache-initial-capacity"),
        help:
            "Initial KV cache capacity in tokens. For 'growing' strategy defaults to 256, for 'fixed_size' defaults to maxContextLength"
    )
    var kvCacheInitialCapacity: Int?

    @Option(
        name: .customLong("stop-tokens"),
        help: "Additional stop tokens that will halt generation. Can be specified multiple times."
    )
    var stopTokens: [String] = []

    @Flag(
        name: .customLong("ignore-eos"),
        help:
            "Disable all stop sequences (incl. EOS / end-of-turn) so generation always runs the full --max-tokens. For benchmarking decode throughput."
    )
    var ignoreEos: Bool = false

    @Option(help: "Save logits to JSON file (path to output file)")
    var saveLogits: String?

    @Option(
        name: .customLong("save-logits-length"),
        help: "Number of top K tokens to save (1-20), or 'full' for complete logits (default: 5)"
    )
    var saveLogitsLength: LogitsLength = .count(5)

    @Option(
        name: .customLong("apply-chat-template"),
        help: "Applies default chat template from model configuration"
    )
    var applyChatTemplate: Bool = true

    @Option(
        name: .customLong("continuation"),
        help:
            "Expected continuation text for evaluation (requires --apply-chat-template=false and --print-logits or --save-logits)"
    )
    var continuation: String?

    @Flag(help: "Print top-5 token probabilities to console during generation")
    var printLogits: Bool = false

    @Option(
        name: .long,
        help: "Warmup mode: 'default' (engine-specific), 'off' (skip), or 'exact' (requires --warmup-length)")
    var warmup: WarmupMode = .defaultMode

    @Option(
        name: .customLong("warmup-length"),
        help: ArgumentHelp("Exact warmup query length (requires --warmup exact)", visibility: .hidden)
    )
    var warmupLength: Int?

    @Option(
        name: .customLong("bucket-size"),
        help: ArgumentHelp(
            "Query length bucket granularity for CoreAI (0 to disable, default: 64)", visibility: .hidden)
    )
    var bucketSize: Int?

    @OptionGroup var prefixCache: PrefixCacheOptions

    @Option(
        name: .customLong("chunk-size"),
        help: ArgumentHelp(
            "Prefill chunk size in tokens (default: 2048; 4096 on macOS with >=64GB memory)",
            visibility: .hidden)
    )
    var chunkSize: Int?

    @Option(
        name: .customLong("chunk-threshold"),
        help: ArgumentHelp(
            "Minimum prompt tokens to trigger chunking (default: 2x chunk size)",
            visibility: .hidden)
    )
    var chunkThreshold: Int?

    @Option(name: .customLong("image"), help: "Path to an image file for vision-language models")
    var imagePath: String?

    @Option(
        name: .customLong("image-strategy"),
        help: "Image preprocessing: stretch, center_crop, or pad (default: from model metadata)")
    var imageStrategy: ImageStrategy?

    @Option(
        name: .customLong("image-info"),
        help: "Include original image resolution in prompt: on, off, auto (default: auto)")
    var imageInfo: ImageInfoMode = .auto

    @Option(name: .customLong("video"), help: "Path to a video file for vision-language models")
    var videoPath: String?

    @Option(
        name: .customLong("video-frames"),
        help: "Number of frames to extract from video (default: \(defaultVideoFrameCount))")
    var videoFrames: Int = defaultVideoFrameCount

    @Option(
        name: .customLong("video-sampling"),
        help: "Video frame sampling: uniform (default) or fps")
    var videoSampling: FrameSamplingStrategy = .uniform(count: defaultVideoFrameCount)

    @Flag(
        name: .customLong("clear-coreai-cache"),
        help: "Clear Core AI cached specialization for this model before loading (forces re-specialization)"
    )
    var clearCoreAICache: Bool = false

    @Flag(help: "Enable verbose logging")
    var verbose: Bool = false

    @Option(name: .customLong("verbose-level"), help: "Verbosity level (default: 1, implies --verbose)")
    var verboseLevel: Int?

    @Option(
        name: .customLong("batch-prototype"),
        help:
            "Diagnostic: run the prompt as a batch of N identical rows through lockstep batched decode. Row 0 is greedy and the other rows sample with temperature. Needs a model exported with --attention-mask batched --dynamic-batch-size N or more."
    )
    var batchPrototypeRows: Int?

    @Option(
        name: .customLong("prompt-list"),
        help:
            "Run each non-blank line of this file as its own prompt, several at once through the continuous-batching scheduler, and report per-request and aggregate tokens/sec. Needs the coreai-sequential engine and a model exported with --attention-mask batched --dynamic-batch-size N."
    )
    var promptList: String?

    @Option(
        name: .customLong("concurrent-requests"),
        help:
            "With --prompt-list: rows that decode at once, a number up to the model's max batch size (default: every prompt, up to that size; unlike llm-server's, no 'auto'). The other prompts wait for a free row."
    )
    var concurrentRequests: Int?

    @Option(
        name: .customLong("draft-model"),
        help:
            "Path to a draft model bundle to enable speculative decoding. Must share the tokenizer/vocabulary with --model. The static-shape engine verifies and drafts."
    )
    var draftModel: String?

    @Option(
        name: .customLong("num-draft-tokens"),
        help:
            "Tokens the draft proposes per speculative step, 1 to \(SpeculativeDefaults.maxDraftTokens) (default: \(SpeculativeDefaults.numDraftTokens))."
    )
    var numDraftTokens: Int?

    @Option(
        name: .customLong("seed"),
        help:
            "Speculative decoding with temperature sampling, and latent reasoning: seed the random number generator so a run is reproducible (default: the system generator; latent reasoning: 0)."
    )
    var seed: UInt64?

    @Flag(
        name: .customLong("adaptive-draft-count"),
        help: "Speculative decoding: adapt the draft count to acceptance.")
    var adaptiveDraftCount: Bool = false

    @Flag(
        name: .customLong("no-align-proposals"),
        help:
            "Speculative decoding: do not shorten proposals to fit the target's single-forward window (a verify block that crosses a batch boundary then costs a second forward)."
    )
    var noAlignProposals: Bool = false

    @Flag(
        name: .customLong("prompt-lookup"),
        help:
            "Speculative decoding from the running context: a block whose recent tokens recur earlier proposes what followed. Alone it needs no draft model; with --draft-model, a recurring block is proposed from the context and any other from the draft model."
    )
    var promptLookup: Bool = false

    @Option(
        name: .customLong("prompt-lookup-min-ngram"),
        help:
            "With --prompt-lookup: shortest recurring suffix that proposes by lookup (default: \(SpeculativeDefaults.lookupMinNgram))."
    )
    var promptLookupMinNgram: Int = SpeculativeDefaults.lookupMinNgram

    @OptionGroup var memoryOptions: MemoryOptions

    @Option(
        name: .customLong("trace-json-output"),
        help: "Latent reasoning: write the trajectory result (output, end_reason, counters, timing) as JSON here.")
    var traceJSONOutput: String?

    @Option(
        name: .customLong("tools"),
        help:
            "Latent reasoning: comma-separated tools to run besides the search placeholder (available: python, sandboxed). A call to a tool not enabled gets an unregistered-tool error observation.",
        transform: RunnerTool.parseList)
    var enabledTools: [RunnerTool] = []

    @Option(
        name: .customLong("min-latent-steps"),
        help: "Latent reasoning: latent steps before the exit anchor may close a span (default: metadata).")
    var minLatentSteps: Int?

    @Option(
        name: .customLong("max-latent-steps"),
        help: "Latent reasoning: latent steps that force a span closed, 0 for no cap (default: metadata).")
    var maxLatentSteps: Int?

    @Option(
        name: .customLong("max-response-tokens"),
        help: "Latent reasoning: budget of text tokens plus latent steps (default: metadata).")
    var maxResponseTokens: Int?

    @Option(
        name: .customLong("dump-latents"),
        help:
            "Latent reasoning: write every latent vector fed back as input (raw little-endian float16, hidden-size values each, concatenated, no header)."
    )
    var dumpLatents: String?

    @Option(
        name: .customLong("replay-trajectory"),
        help:
            "Latent reasoning, debug: teacher-force the trajectory along this reference trajectory (JSON with snake_case keys: prompt_ids, prompt_len, generated_ids, latent_span_steps, latent_span_exits, observations [{after, tag, content, text, token_ids}], output, end_reason, and end_tool_tag when end_reason is tool_cap) and record where our loop's decisions differ; needs temperature 0 (--temperature 0 or a temperature-0 bundle)."
    )
    var replayTrajectory: String?

    @Option(
        name: .customLong("replay-report"),
        help: "Latent reasoning, debug: write the --replay-trajectory report as JSON here.")
    var replayReport: String?

    @Option(
        name: .customLong("latent-engine"),
        help:
            "Latent reasoning: 'pipelined' runs each step's sampling and latent/think state on the GPU ahead of the CPU; 'sync' waits for every step. Default: pipelined, or sync with --replay-trajectory or --dump-latents (which need it)."
    )
    var latentEngine: LatentEngineChoice?

    func validate() throws {
        try prefixCache.validate(defaultMB: 0)
        if promptList != nil, !prefixCache.givenFlags.isEmpty {
            // --prompt-list batches on the sequential engine, which keeps no prefix cache.
            throw ValidationError(
                "\(prefixCache.givenFlags.joined(separator: " and ")) can't be used with --prompt-list")
        }
        if let n = concurrentRequests {
            if n < 1 { throw ValidationError("--concurrent-requests must be >= 1") }
            if promptList == nil { throw ValidationError("--concurrent-requests applies to --prompt-list") }
        }
        if promptList != nil {
            let conflicting = [
                prompt != nil ? "--prompt" : nil,
                promptFile != nil ? "--prompt-file" : nil,
                rawTokens != nil ? "--raw-tokens" : nil,
                jsonSchema != nil ? "--json-schema" : nil,
                continuation != nil ? "--continuation" : nil,
                rawContinuation != nil ? "--raw-continuation" : nil,
                saveLogits != nil ? "--save-logits" : nil,
                printLogits ? "--print-logits" : nil,
                imagePath != nil ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                draftModel != nil ? "--draft-model" : nil,
                promptLookup ? "--prompt-lookup" : nil,
                speculative ? "--speculative" : nil,
            ].compactMap { $0 }
            if !conflicting.isEmpty {
                throw ValidationError("--prompt-list cannot be used with \(conflicting.joined(separator: ", "))")
            }
            if !["default", "auto", "coreai-sequential"].contains(inferenceEngineVariant) {
                throw ValidationError("--prompt-list runs on the coreai-sequential engine")
            }
        }
        if let rows = batchPrototypeRows {
            if rows < 1 { throw ValidationError("--batch-prototype must be >= 1") }
            if !["default", "auto", "coreai-sequential"].contains(inferenceEngineVariant) {
                throw ValidationError("--batch-prototype runs on the coreai-sequential engine")
            }
        }
        if warmup == .exact && warmupLength == nil {
            throw ValidationError("--warmup exact requires --warmup-length N")
        }
        if warmup != .exact && warmupLength != nil {
            throw ValidationError("--warmup-length can only be used with --warmup exact")
        }
        if let b = bucketSize, b < 0 {
            throw ValidationError("--bucket-size must be >= 0 (0 disables bucketing)")
        }
        if let c = chunkSize, c <= 0 {
            throw ValidationError("--chunk-size must be > 0")
        }
        if let t = chunkThreshold, t <= 0 {
            throw ValidationError("--chunk-threshold must be > 0")
        }
        if imagePath != nil && videoPath != nil {
            throw ValidationError("--image and --video cannot be used together")
        }
        if continuation != nil {
            // Each of these takes its own path and would skip the scoring.
            let conflicting = [
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                imagePath != nil ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
            ].compactMap { $0 }
            if !conflicting.isEmpty {
                throw ValidationError("--continuation cannot be used with \(conflicting.joined(separator: ", "))")
            }
        }
        if memoryOptions.measuresMemory && (imagePath != nil || videoPath != nil || batchPrototypeRows != nil) {
            throw ValidationError("Memory measurement doesn't support --image, --video, or --batch-prototype")
        }
        if videoFrames < 1 {
            throw ValidationError("--video-frames must be >= 1")
        }
        if let p = repetitionPenalty, p < 1.0 {
            throw ValidationError("--repetition-penalty must be >= 1.0")
        }
        if repetitionPenaltyWindow != nil && repetitionPenalty == nil {
            throw ValidationError("--repetition-penalty-window requires --repetition-penalty")
        }
        // Refuse the values parseSamplingStrategy() passes to SamplingConfiguration, which traps on
        // them. It passes no seed: only speculative runs do, and they refuse --sampler. `--top-k 0`
        // means "no top-k" on a latent-reasoning bundle, so plainDecodingProblem() refuses it once
        // the bundle is read.
        let greedy = samplingStrategy.lowercased() == "greedy"
        if let error = SamplingConfiguration.parameterError(
            greedy ? 0 : temperature,
            greedy || topK == 0 ? nil : topK,
            greedy ? nil : topP,
            greedy ? nil : minP,
            repetitionPenalty,
            repetitionPenaltyWindow,
            backend: sampler)
        {
            throw ValidationError(error.message(naming: error.parameter.commandLineFlag))
        }
        if ignoreEos {
            // --ignore-eos only reaches plain text generation; every other path keeps its stops.
            let conflicting = [
                jsonSchema != nil ? "--json-schema" : nil,
                imagePath != nil ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
                promptList != nil ? "--prompt-list" : nil,
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                draftModel != nil ? "--draft-model" : nil,
                promptLookup ? "--prompt-lookup" : nil,
                speculative ? "--speculative" : nil,
                continuation != nil ? "--continuation" : nil,
                rawContinuation != nil ? "--raw-continuation" : nil,
                stopTokens.isEmpty ? nil : "--stop-tokens",
            ].compactMap { $0 }
            if !conflicting.isEmpty {
                throw ValidationError(
                    "--ignore-eos applies to plain text generation only; it cannot be used with "
                        + conflicting.joined(separator: ", "))
            }
        }
        if repetitionPenalty != nil && jsonSchema != nil {
            throw ValidationError(
                "--repetition-penalty cannot be used with --json-schema"
                    + " (constrained generation does not support penalty on the pipelined engine)")
        }
        if jsonMaxWhitespace < 0 {
            throw ValidationError("--json-max-whitespace must be >= 0 (0 for no limit)")
        }
        if let problem = SpeculativeDecodingOptions.draftCountProblem(numDraftTokens) {
            throw ValidationError(problem)
        }
        if promptLookupMinNgram < 1 {
            throw ValidationError("--prompt-lookup-min-ngram must be >= 1")
        }
        if let problem = SpeculativeDecodingOptions.draftHeadProblem(
            draftHead: speculative, draftModel: draftModel != nil, drafterTopK: drafterTopK)
        {
            throw ValidationError(problem)
        }
        if let problem = SpeculativeDecodingOptions.draftHeadPackProblem(
            hasPack: draftHeadPack != nil, draftHead: speculative)
        {
            throw ValidationError(problem)
        }
        if let draftHeadPack, !FileManager.default.fileExists(atPath: draftHeadPack) {
            throw ValidationError("--draft-head-pack \(draftHeadPack) does not exist")
        }
        let speculating = draftModel != nil || promptLookup || speculative
        if jsonSchema != nil {
            // Each of these takes its own path and would ignore the schema. With speculative decoding,
            // --image applies it.
            let conflicting = [
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                continuation != nil ? "--continuation" : nil,
                imagePath != nil && !speculating ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
            ].compactMap { $0 }
            if !conflicting.isEmpty {
                throw ValidationError("--json-schema cannot be used with \(conflicting.joined(separator: ", "))")
            }
        }
        if let problem = latentReasoningFlagProblem() {
            throw ValidationError(problem)
        }
        // Speculative decoding samples with the reference sampler's math, and the
        // --batch-prototype rows are greedy or seeded, which always use the reference sampler.
        if sampler != .default && speculating {
            throw ValidationError("--sampler doesn't apply to speculative decoding, which uses the reference sampler")
        }
        if sampler != .default && batchPrototypeRows != nil {
            throw ValidationError("--sampler doesn't apply to --batch-prototype, whose rows use the reference sampler")
        }
        if let problem = SpeculativeDecodingOptions.grammarProposalProblem(
            grammarProposalMax, speculating: speculating, hasSchema: jsonSchema != nil)
        {
            throw ValidationError(problem)
        }
        if speculating {
            let unsupported = [
                videoPath != nil ? "--video" : nil,
                continuation != nil ? "--continuation" : nil,
                rawContinuation != nil ? "--raw-continuation" : nil,
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                // It samples with --temperature alone; see SpeculativeDecoder.validateSamplingStrategy.
                topK != nil ? "--top-k" : nil,
                topP != nil ? "--top-p" : nil,
                minP != nil ? "--min-p" : nil,
                repetitionPenalty != nil ? "--repetition-penalty" : nil,
            ].compactMap { $0 }
            if let problem = SpeculativeDecodingOptions.unsupportedProblem(used: unsupported) {
                throw ValidationError(problem)
            }
            let greedy = samplingStrategy.lowercased() == "greedy" || temperature == 0
            if let problem = SpeculativeDecodingOptions.grammarSamplingProblem(
                greedy: greedy, hasSchema: jsonSchema != nil)
                ?? SpeculativeDecodingOptions.imageProblem(hasImage: imagePath != nil, hasRawTokens: rawTokens != nil)
            {
                throw ValidationError(problem)
            }
        }
    }

    func run() async throws {
        let verboseLevel = max(self.verboseLevel ?? 0, verbose ? 1 : 0)
        CLILogger.level = verboseLevel

        let resolver = ModelPaths()
        let resolvedPath = try validateAndResolveModelPath(resolver: resolver)

        // Test signpost right at the start
        InstrumentsProfiler.logMemoryUsage(phase: "AppStart")

        // A bundle that declares `language.latent_reasoning` runs a latent-reasoning trajectory, or
        // scores text when logits are requested.
        let bundle = try LanguageModelBundle(from: resolvedPath)
        let speculating = draftModel != nil || promptLookup || speculative
        if let config = bundle.language.latentReasoning {
            if scoresLatentLogits {
                if let problem = latentScoringProblem(speculating: speculating) {
                    print("Error: \(problem)")
                    throw ExitCode.failure
                }
                try await runLatentScoring(bundle: bundle)
                return
            }
            if let problem = latentReasoningRunProblem(speculating: speculating) {
                print("Error: \(problem)")
                throw ExitCode.failure
            }
            try await runLatentReasoning(bundle: bundle, config: latentReasoningConfig(from: config))
            return
        }
        if let problem = plainDecodingProblem(speculating: speculating) {
            print("Error: \(problem)")
            throw ExitCode.failure
        }
        // Refuse before any engine loads. The draft bundle is read for its metadata only.
        if speculating {
            let draft = try draftModel.map { raw -> LanguageModelBundle in
                guard let url = resolver.resolve(raw) else {
                    print("Error: \(resolver.notFoundError(for: raw))")
                    throw ExitCode.failure
                }
                return try LanguageModelBundle(from: url.path)
            }
            if let problem = speculativeDecodingProblem(target: bundle, draft: draft) {
                print("Error: \(problem)")
                throw ExitCode.failure
            }
        }
        try await runModel(path: resolvedPath, resolver: resolver)
    }

    /// Why speculative decoding cannot run on these bundles, or nil. The speculative engines take no
    /// `ngram_ids` input, so a target or draft bundle that declares `language.ngram_hash` is refused.
    func speculativeDecodingProblem(target: LanguageModelBundle, draft: LanguageModelBundle?) -> String? {
        let flags = "Speculative decoding runs with --draft-model, --prompt-lookup or --speculative."
        if target.language.ngramHash != nil {
            return "target \(target.name) declares language.ngram_hash (an ngram_ids input), which speculative "
                + "decoding does not support. \(flags)"
        }
        if let draft, draft.language.ngramHash != nil {
            return "draft \(draft.name) declares language.ngram_hash (an ngram_ids input), which speculative "
                + "decoding does not support. \(flags)"
        }
        return nil
    }

    func validateAndResolveModelPath(resolver: ModelPaths) throws -> String {
        guard let path = model else {
            print("Error: --model is required")
            throw ExitCode.failure
        }

        guard let url = resolver.resolve(path) else {
            print("Error: \(resolver.notFoundError(for: path))")
            throw ExitCode.failure
        }

        return url.path
    }

    /// Resolve the effective prompt from CLI options (mutually exclusive)
    func resolvePromptInput() throws -> PromptInput {
        do {
            let input = try PromptInputResolver.resolve(
                prompt: prompt,
                promptFile: promptFile,
                rawTokens: rawTokens,
                default: "Hello, how are you?"
            )

            // Add CLI-specific logging
            switch input {
            case .text(let text):
                if promptFile != nil {
                    CLILogger.log("Loaded prompt from file (\(text.count) characters)", component: "Main")
                }
            case .rawTokens(let container):
                CLILogger.log("Loaded \(container.tokens.count) pre-tokenized tokens", component: "Main")
            }

            return input
        } catch let error as PromptInputError {
            print("Error: \(error.localizedDescription)")
            if rawTokens != nil {
                print("Expected format: {\"tokens\": [1, 2, 3, ...]}")
            }
            throw ExitCode.failure
        } catch {
            print("Error: \(error)")
            throw ExitCode.failure
        }
    }

    /// Speculative decoding: a draft + target pair, or the prompt-lookup drafter alone. Each engine is
    /// created via `EngineFactory` (static-shape) and driven by ``SpeculativeDecoder``.
    /// Greedy output is token-for-token identical to the target alone.
    private func runSpeculativeDecoding(
        targetPath: String, draftPath rawDraftPath: String?, resolver: ModelPaths
    ) async throws {
        await PerformanceMetrics.shared.startOverallTiming()
        func loadSpeculativeEngine(from path: String, label: String) async throws
            -> (engine: any SpeculativeEngine, bundle: LanguageModelBundle)
        {
            let bundle = try LanguageModelBundle(from: path)
            try bundle.modelBundle.validateModelAssets()
            let options = EngineOptions(
                variant: inferenceEngineVariant,
                kvCacheStrategy: kvCacheStrategy,
                kvCacheSize: kvCacheInitialCapacity,
                prefillGraphPolicy: prefillGraphPolicy,
                tensorData: bundle.tensorData
            )
            // The factory builds the vision-wired static-shape engine for a VLM bundle whose decoder
            // gathers its own token embeddings, so the target can encode and scatter an image.
            let engine = try await InstrumentsProfiler.profile(InstrumentsProfiler.beginModelLoad(name: bundle.name)) {
                try await EngineFactory.createEngine(bundle: bundle, options: options)
            }
            guard let spec = engine as? any SpeculativeEngine else {
                print(
                    "Error: engine for \(bundle.name) (\(type(of: engine))) does not support "
                        + "speculative decoding (needs the static-shape engine).")
                throw ExitCode.failure
            }
            print("Loaded \(label): \(bundle.name)  engine=\(type(of: engine))")
            return (spec, bundle)
        }

        print("\n⏳ Loading target for speculative decoding...")
        let (targetEngine, targetBundle) = try await loadSpeculativeEngine(from: targetPath, label: "target")

        // Draft: either a loaded draft model, or the free prompt-lookup drafter.
        var draftEngine: (any SpeculativeEngine)?
        if let rawDraftPath {
            guard let draftURL = resolver.resolve(rawDraftPath) else {
                print("Error: \(resolver.notFoundError(for: rawDraftPath))")
                throw ExitCode.failure
            }
            let (draft, draftBundle) = try await loadSpeculativeEngine(from: draftURL.path, label: "draft")
            guard targetBundle.vocabSize == draftBundle.vocabSize else {
                print("Error: draft/target vocab mismatch (\(draftBundle.vocabSize) vs \(targetBundle.vocabSize)).")
                throw ExitCode.failure
            }
            draftEngine = draft
        }

        // Warm up the engine(s) so their graphs are specialized before the loop.
        let sampling = try parseSamplingStrategy(seed: seed)
        var warmEngines: [(any SpeculativeEngine, String)] = [(targetEngine, "target")]
        if let draftEngine { warmEngines.append((draftEngine, "draft")) }
        for (engine, label) in warmEngines {
            if let inferenceEngine = engine as? any InferenceEngine {
                print("Warming up \(label)...")
                try await performWarmup(
                    mode: warmup, warmupLength: warmupLength, engine: inferenceEngine,
                    samplingConfiguration: sampling)
                try await engine.reset(to: 0)
            }
        }

        let tokenizer = try await targetBundle.loadTokenizer()
        // The stops a plain run uses: the end-of-sequence tokens and `--stop-tokens`. Speculative
        // decoding stops at those that are one token; see `SpeculativeDecodingOptions.stopTokenIds`.
        let stopSequences = try validateAndEncodeStopTokens(
            stopTokens: stopTokens, tokenizer: tokenizer,
            additionalEosTokenIds: RunnerPrompting.additionalStopTokenIds(bundle: targetBundle, tokenizer: tokenizer))
        let stops = SpeculativeDecodingOptions.stopTokenIds(stopSequences)
        if let warning = SpeculativeDecodingOptions.multiTokenStopWarning(
            stops.ignored.map { tokenizer.decode(tokens: $0.map(Int.init)) })
        {
            print(warning)
        }
        let stopTokenIds = stops.ids

        let promptInput = try resolvePromptInput()
        let promptTokens: [Int32]
        switch promptInput {
        case .text(let text):
            let input: Input = applyChatTemplate ? .prompt(text) : .rawText(text)
            promptTokens = try PromptUtils.maybeApplyTokenizerChatTemplate(input, tokenizer: tokenizer)
                .map { Int32($0) }
        case .rawTokens(let container):
            promptTokens = container.tokens.map { Int32($0) }
        }

        // Vision: when an image is provided and the target is a multimodal static-shape
        // engine, encode it, rebuild the prompt with image-placeholder tokens, and stage
        // the image on the target via the decoder's `onPrefillReady` hook so the
        // speculative prefill scatters it into the KV (the drafter then attends over the
        // image-inclusive shared KV). Without this the spec path prefills text-only and
        // the model never sees the image.
        var promptTokensForGen = promptTokens
        var onPrefillReady: (() async throws -> Void)?
        if let imagePath {
            guard let mmTarget = targetEngine as? StaticShapeEngine else {
                print(
                    "Error: --image with speculative decoding requires the static-shape target engine "
                        + "(got \(type(of: targetEngine))).")
                throw ExitCode.failure
            }
            guard let visionConfig = targetBundle.visionConfig else {
                print("Error: --image given but target bundle has no 'vision' config in metadata.json")
                throw ExitCode.failure
            }
            let imageURL = URL(fileURLWithPath: imagePath)
            guard FileManager.default.fileExists(atPath: imageURL.path) else {
                print("Error: image not found at \(imagePath)")
                throw ExitCode.failure
            }
            let embedded = try await mmTarget.encodeImage(at: imageURL)
            let displayText: String = {
                if case .text(let t) = promptInput { return t } else { return "" }
            }()
            let vlmTokens = imagePromptTokens(
                imagePromptText(displayText, imagePath: imagePath, visionConfig: visionConfig),
                imageTokenCount: embedded.tokenCount, imageTokenId: visionConfig.imageTokenId,
                tokenizer: tokenizer)
            promptTokensForGen = vlmTokens
            onPrefillReady = { try mmTarget.setPendingImage(embedded, tokens: vlmTokens) }
            print("🖼️  image: \(embedded.tokenCount) soft tokens, VLM prompt \(vlmTokens.count) tokens")
        }

        let contextLength = min(
            targetEngine.config.maxContextLength, draftEngine?.config.maxContextLength ?? .max)
        if let problem = SpeculativeDecodingOptions.promptLengthProblem(
            promptTokens: promptTokensForGen.count, contextLength: contextLength)
        {
            throw ValidationError(problem)
        }

        let ignoredOptions =
            [
                synchronousSampling ? "--synchronous-sampling" : nil,
                saveLogits != nil ? "--save-logits" : nil,
                printLogits ? "--print-logits" : nil,
                bucketSize != nil ? "--bucket-size" : nil,
                chunkSize != nil ? "--chunk-size" : nil,
                chunkThreshold != nil ? "--chunk-threshold" : nil,
                imageStrategy != nil ? "--image-strategy" : nil,
            ].compactMap { $0 } + prefixCache.givenFlags
        if let warning = SpeculativeDecodingOptions.ignoredWarning(ignored: ignoredOptions) {
            print(warning)
        }

        // Grammar: with --json-schema (greedy only) acceptance follows the grammar, so the output is
        // schema-valid while the target still verifies several tokens per pass. A span the grammar
        // fully determines is proposed in place of drafted tokens.
        var constraint: GrammarConstraint?
        if let schemaInput = jsonSchema {
            let session = try ConstrainedGenerationSession(
                jsonSchema: try loadJSONSchema(schemaInput), tokenizer: tokenizer,
                vocabSize: targetBundle.vocabSize, stopTokenIds: stopTokenIds.sorted(),
                maxWhitespaceCount: maxWhitespaceCount)
            let proposalMax = grammarProposalMax ?? GrammarConstraint.defaultForcedRunLimit
            constraint = GrammarConstraint(session, tokenizer: tokenizer, forcedRunLimit: proposalMax)
            print("Guided speculative decode: grammar proposals up to \(proposalMax) tokens")
        }

        let decoder: SpeculativeDecoder
        let drafterLabel: String
        let adaptive = adaptiveDraftCount
        if speculative {
            guard let staticTarget = targetEngine as? StaticShapeEngine else {
                print("Error: --speculative needs the static-shape engine (got \(type(of: targetEngine))).")
                throw ExitCode.failure
            }
            decoder = try await EngineFactory.createSpeculativeDecoder(
                target: staticTarget, bundle: targetBundle,
                options: EngineFactory.DraftHeadOptions(
                    draftTokens: numDraftTokens, alignDraftsToVerifyTile: !noAlignProposals,
                    adaptiveDraftCount: adaptive,
                    promptLookupMinNgram: promptLookup ? promptLookupMinNgram : nil,
                    drafterTopK: drafterTopK, cpuPack: draftHeadPack.map { URL(fileURLWithPath: $0) }))
            let head = draftHeadPack == nil ? "draft head" : "draft head (CPU)"
            drafterLabel = promptLookup ? "\(head) + prompt-lookup" : head
        } else if let draftEngine {
            decoder = SpeculativeDecoder(
                draft: draftEngine, target: targetEngine,
                numDraftTokens: self.numDraftTokens ?? SpeculativeDefaults.numDraftTokens,
                adaptiveDraftCount: adaptive)
            if promptLookup {
                decoder.promptLookup = PromptLookup(
                    maxNgram: max(SpeculativeDefaults.lookupMaxNgram, promptLookupMinNgram),
                    minNgram: promptLookupMinNgram)
            }
            drafterLabel = promptLookup ? "draft-model + prompt-lookup" : "draft-model"
        } else {
            let lookup = PromptLookupDrafter(
                maxNgram: max(SpeculativeDefaults.lookupMaxNgram, promptLookupMinNgram), minNgram: promptLookupMinNgram,
                maxContextLength: targetBundle.maxContextLength)
            decoder = SpeculativeDecoder(
                drafter: lookup, target: targetEngine,
                numDraftTokens: self.numDraftTokens ?? SpeculativeDefaults.numDraftTokens,
                adaptiveDraftCount: adaptive)
            drafterLabel = "prompt-lookup (free n-gram)"
        }
        let numDraftTokens = decoder.numDraftTokens
        let widestProposal = targetEngine.maxVerifyBlockLength - 1
        if numDraftTokens > widestProposal {
            print(
                "Note: the target verifies at most \(widestProposal + 1) tokens per pass, so each step "
                    + "drafts at most \(widestProposal) (--num-draft-tokens \(numDraftTokens)).")
        }
        decoder.alignProposalsToForward = !noAlignProposals
        print(
            "\nGenerating (speculative, drafter=\(drafterLabel), k=\(numDraftTokens)\(adaptive ? " adaptive" : ""), \(sampling.isGreedy ? "greedy" : "sampling T=\(temperature)"))...\n"
        )

        var textDecoder = StreamingTextDecoder(tokenizer: tokenizer)
        let onToken: (Int32) -> Void = { token in
            if !stopTokenIds.contains(token), let delta = textDecoder.append(token) {
                print(delta, terminator: "")
                fflush(stdout)
            }
        }

        let stats: SpeculativeDecoder.Stats
        do {
            stats = try await decoder.generate(
                promptTokens: promptTokensForGen, maxNewTokens: maxTokens,
                stopTokenIds: stopTokenIds, sampling: sampling, constraint: constraint,
                onPrefillReady: onPrefillReady, onToken: onToken)
        } catch {
            print("\n[spec-decode] error: \(error)  |  reflected: \(String(reflecting: error))")
            throw error
        }
        print(textDecoder.flush(), terminator: "")
        await PerformanceMetrics.shared.endOverallTiming()
        await PerformanceMetrics.shared.recordPromptTokens(promptTokensForGen.count)
        await PerformanceMetrics.shared.recordGeneratedTokens(stats.generatedTokens)

        print("\n\n── Speculative decoding summary ──")
        print(
            "  target=\(targetBundle.name)  drafter=\(drafterLabel)  k=\(numDraftTokens)\(adaptive ? " adaptive" : "")")
        print("  generated tokens:      \(stats.generatedTokens)")
        print("  target forward passes: \(stats.iterations)")
        print(
            "  draft accepted:        \(stats.draftTokensAccepted)/\(stats.draftTokensProposed) "
                + "(\(String(format: "%.1f", stats.acceptanceRate * 100))%)")
        print("  tokens / target pass:  \(String(format: "%.2f", stats.meanTokensPerTargetPass))")
        if stats.lookupProposals > 0 {
            print(
                "  lookup proposals:      \(stats.lookupProposals) blocks, "
                    + "\(stats.lookupTokensAccepted)/\(stats.lookupTokensProposed) tokens accepted")
        }
        if constraint != nil {
            print(
                "  grammar proposals:     \(stats.grammarProposals) blocks, "
                    + "\(stats.grammarTokensAccepted)/\(stats.grammarTokensProposed) tokens accepted")
        }

        // The same timing summary as a plain run: prompt, generation and total, from the profiler's
        // spans. With --verbose, the statistics table also lists the drafter and verify spans.
        await PerformanceMetrics.shared.printSummary(verbose: CLILogger.isVerbose)
        if verbose {
            await StatsReporter(storage: .shared).printVerboseTable()
        }
    }

    /// The options `runModel` creates its engine with, for text and vision-language bundles.
    func plainEngineOptions(bundle: LanguageModelBundle) -> EngineOptions {
        // Resolve chunking config with CLI flags taking precedence over metadata.json.
        // A nil result preserves the lower layers (deprecated env var, memory-based default).
        // Applies to both the standard LLM path (EngineFactory) and the VLM engine.
        let resolvedChunkSize = chunkSize ?? bundle.language.prefillChunkSize
        let resolvedChunkThreshold = chunkThreshold ?? bundle.language.prefillChunkThreshold

        return EngineOptions(
            variant: inferenceEngineVariant,
            kvCacheStrategy: kvCacheStrategy,
            kvCacheSize: kvCacheInitialCapacity,
            prefillChunkSize: resolvedChunkSize,
            prefillChunkThreshold: resolvedChunkThreshold,
            prefillGraphPolicy: prefillGraphPolicy,
            tensorData: bundle.tensorData,
            prefixCacheBytes: prefixCache.memoryBytes(defaultMB: 0),
            prefixCacheDiskBytes: prefixCache.diskBytes,
            prefixCacheDirectory: prefixCache.diskBytes > 0
                ? EngineOptions.defaultPrefixCacheDirectory(forModelAt: bundle.bundlePath) : nil,
            imageStrategy: imageStrategy
        )
    }

    /// A warning that `--image-strategy` does not apply, or nil when it does or was not given. A
    /// `decoder_gather` bundle runs on the static-shape engine, which always letterboxes.
    func imageStrategyIgnoredWarning(tokenMerge: VisionTokenMerge?) -> String? {
        guard imageStrategy != nil, tokenMerge == .decoderGather else { return nil }
        return "Warning: the static-shape engine ignores --image-strategy. It always letterboxes images."
    }

    func runModel(path modelFile: String, resolver: ModelPaths) async throws {
        // Decide whether this run scores a forced continuation, refusing options that would skip
        // the scoring. Done before the model loads, so a bad combination fails fast.
        let rawScoring = try RawTokenScoring.request(
            rawContinuationPath: rawContinuation,
            rawTokensPath: rawTokens,
            textContinuationGiven: continuation != nil,
            logitsRequested: saveLogits != nil || printLogits,
            conflictingFlags: [
                batchPrototypeRows.map { _ in "--batch-prototype" },
                imagePath.map { _ in "--image" },
                videoPath.map { _ in "--video" },
            ].compactMap { $0 }
        )
        if let notice = RawTokenScoring.generationNotice(
            rawTokensGiven: rawTokens != nil,
            rawContinuationGiven: rawContinuation != nil,
            textContinuationGiven: continuation != nil,
            logitsRequested: saveLogits != nil || printLogits
        ) {
            FileHandle.standardError.write(Data((notice + "\n").utf8))
        }

        // Speculative decoding: a draft model, prompt lookup, or both.
        if draftModel != nil || promptLookup || speculative {
            try await runSpeculativeDecoding(
                targetPath: modelFile, draftPath: draftModel, resolver: resolver)
            return
        }

        // Validate continuation mode requirements
        if let continuation = continuation {
            guard !applyChatTemplate else {
                CLILogger.log(
                    "Validation failed: chat template must be disabled for continuation mode", component: "Main")
                throw ContinuationOptionError.requiresDisabledChatTemplate
            }

            guard saveLogits != nil || printLogits else {
                CLILogger.log("Validation failed: logits output required for continuation mode", component: "Main")
                throw ContinuationOptionError.requiresLogitsOutput
            }

            guard !continuation.isEmpty else {
                CLILogger.log("Validation failed: continuation string is empty", component: "Main")
                throw ContinuationOptionError.emptyContinuation
            }

            CLILogger.log("Continuation evaluation mode enabled", component: "Main")
            CLILogger.log("Continuation: \"\(continuation)\"", component: "Main")
        }

        // Initialize performance metrics
        await PerformanceMetrics.shared.reset()
        await PerformanceMetrics.shared.startOverallTiming()

        // Set up verbose logging environment variable first
        let verboseLevel = max(self.verboseLevel ?? 0, verbose ? 1 : 0)
        CLILogger.level = verboseLevel

        // Bridge hidden CLI overrides to environment variables read by the Core AI engine
        if let b = bucketSize {
            setenv("COREAI_QUERY_BUCKET_SIZE", "\(b)", 1)
            CLILogger.log("Override: COREAI_QUERY_BUCKET_SIZE=\(b)", component: "Main")
        }
        if let c = chunkSize {
            CLILogger.log("Override: prefillChunkSize=\(c)", component: "Main")
        }
        if let t = chunkThreshold {
            CLILogger.log("Override: prefillChunkThreshold=\(t)", component: "Main")
        }

        CLILogger.log("Starting LLM Runner", component: "Main")
        CLILogger.log("Model: \(modelFile)", component: "Main")
        CLILogger.log("Sampling: \(samplingStrategy)", component: "Main")
        CLILogger.log("Temperature: \(temperature)", component: "Main")
        if let k = topK {
            CLILogger.log("TopK: \(k)", component: "Main")
        }
        if let p = topP {
            CLILogger.log("TopP: \(p)", component: "Main")
        }
        if let m = minP {
            CLILogger.log("MinP: \(m)", component: "Main")
        }
        if kvCacheStrategy != .auto {
            CLILogger.log("KV Cache Strategy: \(kvCacheStrategy.rawValue)", component: "Main")
            if let capacity = kvCacheInitialCapacity {
                CLILogger.log("KV Cache Initial Capacity: \(capacity)", component: "Main")
            }
        }

        let bundle = try LanguageModelBundle(from: modelFile)
        try bundle.modelBundle.validateModelAssets()
        let modelName = bundle.name
        let modelVocabSize = bundle.vocabSize
        if let rawScoring {
            try RawTokenScoring.checkFits(
                rawScoring, vocabSize: bundle.vocabSize, maxContextLength: bundle.maxContextLength)
        }
        // Read and size a prompt list before the model loads, so a bad file or width fails fast.
        let promptBatch = try promptList.map { path in
            let prompts = try Self.readPromptList(path)
            let width = try Self.batchWidth(
                requested: concurrentRequests, promptCount: prompts.count, maxBatchSize: bundle.maxBatchSize)
            return (prompts: prompts, width: width)
        }

        // Resolve component model URLs once; reused for the cache check and model loading below.
        // An LLM bundle has only `main`; VLM bundles also have `vision`, plus `embedding` unless the
        // decoder gathers its own token embeddings (`vision.token_merge` is `decoder_gather`).
        let isVLM = bundle.modelBundle.kind == .vlm
        let languageModelURL = try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.main)
        let visionModelURL = isVLM ? try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.vision) : nil
        let embeddingModelURL =
            isVLM && bundle.visionConfig?.tokenMerge != .decoderGather
            ? try bundle.modelBundle.requireModelURL(for: ModelBundle.ComponentKey.embedding) : nil

        if clearCoreAICache {
            let cleared = try PreparedModel.clearCache(at: bundle.bundlePath)
            print("\n🗑️  Cleared specialization cache for \(bundle.name) (\(cleared.count) component(s))")
        }

        // Detect an existing cached specialization before loading so we can annotate the load
        // time below. This only inspects the cache; it never triggers specialization. For VLM
        // bundles, every component the bundle actually declares must be cached to count as a hit.
        let cacheHit: Bool
        if let visionModelURL, let embeddingModelURL {
            cacheHit =
                PreparedModel.isCached(at: visionModelURL)
                && PreparedModel.isCached(at: embeddingModelURL)
                && PreparedModel.isCached(at: languageModelURL)
        } else if let visionModelURL {
            cacheHit =
                PreparedModel.isCached(at: visionModelURL) && PreparedModel.isCached(at: languageModelURL)
        } else {
            cacheHit = PreparedModel.isCached(at: languageModelURL)
        }

        // Initialize memory measurement, if activated by memoryOptions flag(s)
        // Do this before starting "Preparing..."
        let measurement = MemoryMeasurement(
            options: memoryOptions, modelPath: bundle.bundlePath.path, runPhase: "inference")
        // Restart the overall timer so Total Time and Overall Throughput leave out the sudo prompt.
        if measurement != nil { await PerformanceMetrics.shared.startOverallTiming() }

        if !CLILogger.isVerbose {
            print("\n⏳ Preparing AI asset from \(languageModelURL.lastPathComponent)...", terminator: "")
            fflush(stdout)
        }

        let samplingConfiguration = try parseSamplingStrategy()
        CLILogger.log("Sampling strategy configured: \(samplingConfiguration)", component: "Main")

        // Create inference engine
        CLILogger.log("Creating inference engine...", component: "Main")

        let engineOptions = plainEngineOptions(bundle: bundle)

        measurement?.begin("prepare")
        // Parallel loading: engine compilation + tokenizer are independent.
        let modelLoadSpan = InstrumentsProfiler.beginModelLoad(name: bundle.name)
        let tokenizerLoadSpan = InstrumentsProfiler.beginTokenizerLoad(id: modelFile)
        async let tokenizerResult = bundle.loadTokenizer()

        // The factory routes by bundle kind: VLM bundles build a vision-language engine from
        // their vision/embedding/main components; everything else takes the single-asset path.
        let inferenceEngine = try await EngineFactory.createEngine(
            bundle: bundle, options: engineOptions)

        modelLoadSpan.end()
        let tokenizer = try await tokenizerResult
        tokenizerLoadSpan.end()
        CLILogger.log(
            "Tokenizer loaded from \(bundle.hasEmbeddedTokenizer ? "embedded bundle" : "HuggingFace")",
            component: "Main")

        // Additional stop token IDs: from tokenizer_config.json (e.g. <end_of_turn> for Gemma), the
        // bundle's eos_token_ids, and, for agentic models, the end-of-turn token.
        let additionalEosTokenIds = RunnerPrompting.additionalStopTokenIds(bundle: bundle, tokenizer: tokenizer)
        if !additionalEosTokenIds.isEmpty {
            CLILogger.log(
                "Found \(additionalEosTokenIds.count) additional stop token(s): \(additionalEosTokenIds.sorted())",
                component: "Main")
        }

        CLILogger.log("Model loaded successfully:", component: "Main")
        CLILogger.log("   Name: \(modelName)", component: "Main")
        CLILogger.log("   Source: model bundle", component: "Main")

        // Validate that the sampling strategy is supported by this engine
        try inferenceEngine.validateSamplingStrategy(samplingConfiguration)
        if let warning = prefixCache.ignoredWarning(cacheEnabled: inferenceEngine.prefixCacheEnabled) {
            print(warning)
        }
        if let warning = imageStrategyIgnoredWarning(tokenMerge: bundle.visionConfig?.tokenMerge) {
            print(warning)
        }

        // Warmup: trigger kernel compilation before first inference
        if warmup != .off { measurement?.begin("warmup") }
        try await performWarmup(
            mode: warmup,
            warmupLength: warmupLength,
            engine: inferenceEngine,
            samplingConfiguration: samplingConfiguration
        )

        if !CLILogger.isVerbose {
            let prepareElapsed = await PerformanceMetrics.shared.modelLoadTime
            let cacheSuffix = cacheHit ? " (cache hit)" : ""
            print(" done in \(String(format: "%.3f", prepareElapsed))s\(cacheSuffix)\n")
        }

        if let promptBatch {
            try await runBatchGeneration(
                prompts: promptBatch.prompts,
                width: promptBatch.width,
                inferenceEngine: inferenceEngine,
                tokenizer: tokenizer,
                samplingConfiguration: samplingConfiguration,
                additionalEosTokenIds: additionalEosTokenIds)
            return
        }

        // Resolve prompt input and tokenize
        let promptInput = try resolvePromptInput()
        let promptTokens: [Int]
        let input: Input
        let displayPrompt: String

        switch promptInput {
        case .text(let text):
            displayPrompt = text
            let tokenizationSpan = InstrumentsProfiler.beginTokenization(inputLength: text.count)
            input = applyChatTemplate ? .prompt(text) : .rawText(text)
            promptTokens = try PromptUtils.maybeApplyTokenizerChatTemplate(input, tokenizer: tokenizer)
            tokenizationSpan.end()

        case .rawTokens(let container):
            // Skip tokenization - use pre-tokenized input directly
            promptTokens = container.tokens.map { Int($0) }
            input = .tokens(promptTokens)

            // Use the preview method for decoded text summary
            let preview = container.preview(using: tokenizer)
            displayPrompt = preview.summary
            CLILogger.log(
                "Using \(promptTokens.count) pre-tokenized tokens (skipping tokenizer)", component: "Main")
        }

        let actualInputTokens = promptTokens.count

        // Log tokenizer completion (Jinja template compilation happens during chat template application)
        InstrumentsProfiler.logTokenizerComplete(tokenCount: actualInputTokens)

        // Token calculation (engines handle context validation internally)
        let requiredContextLength = actualInputTokens + maxTokens

        CLILogger.log("Token calculation:", component: "Main")
        CLILogger.log("   Input tokens: \(actualInputTokens)", component: "Main")
        CLILogger.log("   Max generation tokens: \(maxTokens)", component: "Main")
        CLILogger.log("   Required context length: \(requiredContextLength)", component: "Main")
        // Engines will validate context length during inference

        if let rows = batchPrototypeRows {
            try await runBatchPrototype(
                rows: rows,
                inferenceEngine: inferenceEngine,
                bundle: bundle,
                tokenizer: tokenizer,
                promptTokens: promptTokens,
                additionalEosTokenIds: additionalEosTokenIds)
            return
        }

        // VLM path: if --image is provided and engine supports multimodal
        if let imagePath = imagePath {
            try await runVLMInference(
                imagePath: imagePath,
                inferenceEngine: inferenceEngine,
                bundle: bundle,
                tokenizer: tokenizer,
                samplingConfiguration: samplingConfiguration,
                maxTokens: maxTokens,
                additionalEosTokenIds: additionalEosTokenIds,
                displayPrompt: displayPrompt
            )
            return
        }

        // VLM video path: if --video is provided
        if let videoPath = videoPath {
            try await runVLMVideoInference(
                videoPath: videoPath,
                inferenceEngine: inferenceEngine,
                bundle: bundle,
                tokenizer: tokenizer,
                samplingConfiguration: samplingConfiguration,
                maxTokens: maxTokens,
                additionalEosTokenIds: additionalEosTokenIds,
                displayPrompt: displayPrompt
            )
            return
        }

        // Build text generator with preloaded inference engine
        measurement?.begin("inference")
        CLILogger.log("Building text generator...", component: "Main")

        let generator = try await TextGeneratorBuilder()
            .withInferenceEngine(inferenceEngine)
            .withSampling(configuration: samplingConfiguration)
            .withDecoding(type: .vanilla, parameters: DecodingParameters())
            .withTokenizer(tokenizer)
            .build()

        CLILogger.log("Text generator built successfully", component: "Main")

        // Apply chat template and count tokens for metrics
        await PerformanceMetrics.shared.recordPromptTokens(promptTokens.count)

        CLILogger.log("Generating text...", component: "Main")
        SamplerUsage.reset()
        CLILogger.log("Input: \(displayPrompt)", component: "Main")
        CLILogger.log("Max tokens: \(maxTokens)", component: "Main")

        if !CLILogger.isVerbose {
            print("Generating...")
        }

        // Raw token scoring (--raw-continuation): score those ids as a forced continuation of
        // the whole --raw-tokens context, under --json-schema when it is given.
        if let rawScoring {
            guard inferenceEngine.supportsLogits else {
                throw ContinuationOptionError.engineDoesNotSupportLogits
            }
            var result = try await generator.evaluateRawTokens(
                context: rawScoring.context, continuation: rawScoring.continuation)
            if let schemaInput = jsonSchema {
                // The grammar generation would use: the same stop tokens, allowed once the JSON is
                // complete, and the same whitespace limit.
                let stopSequences = try validateAndEncodeStopTokens(
                    stopTokens: stopTokens, tokenizer: tokenizer, additionalEosTokenIds: additionalEosTokenIds)
                var grammar = try ConstrainedGenerationSession(
                    jsonSchema: try loadJSONSchema(schemaInput), tokenizer: tokenizer, vocabSize: bundle.vocabSize,
                    stopTokenIds: stopSequences.singleTokenStopIds, maxWhitespaceCount: maxWhitespaceCount)
                result = try RawTokenScoring.maskedByGrammar(result, session: &grammar)
            }

            await PerformanceMetrics.shared.endOverallTiming()

            try LogitsWriter.handleEvaluationOutput(
                result: result,
                context: "(raw tokens: \(rawScoring.context.count) ids)",
                continuation: "(raw continuation: \(rawScoring.continuation.count) ids)",
                tokenizer: tokenizer,
                saveLogitsLength: saveLogitsLength,
                saveJsonPath: saveLogits,
                printToConsole: printLogits
            )
            try await reportMemory(measurement, generator: generator, input: input, cacheHit: cacheHit)
            return
        }

        // Check if this is continuation evaluation mode
        if let continuation = continuation {
            // CONTINUATION EVALUATION MODE
            // Extract context string from prompt input
            let contextString: String
            switch promptInput {
            case .text(let text):
                contextString = text
            case .rawTokens:
                throw ContinuationOptionError.rawTokensNotSupported
            }

            let signpostID = InstrumentsProfiler.beginInference(promptTokens: actualInputTokens, maxTokens: 0)

            CLILogger.log("Running continuation evaluation...", component: "Main")

            let result = try await generator.evaluateContinuation(
                context: contextString,
                continuation: continuation
            )

            InstrumentsProfiler.endInference(
                generatedTokens: result.continuationTokens.count,
                signpostID: signpostID
            )

            // End overall timing
            await PerformanceMetrics.shared.endOverallTiming()

            // Handle evaluation output using LogitsWriter
            try LogitsWriter.handleEvaluationOutput(
                result: result,
                context: contextString,
                continuation: continuation,
                tokenizer: tokenizer,
                saveLogitsLength: saveLogitsLength,
                saveJsonPath: saveLogits,
                printToConsole: printLogits
            )
        } else if let schemaInput = jsonSchema {
            // CONSTRAINED GENERATION MODE (--json-schema)
            try await runConstrainedGeneration(
                schemaInput: schemaInput,
                input: input,
                tokenizer: tokenizer,
                inferenceEngine: inferenceEngine,
                samplingConfiguration: samplingConfiguration,
                maxTokens: maxTokens,
                actualInputTokens: actualInputTokens,
                modelVocabSize: modelVocabSize,
                additionalEosTokenIds: additionalEosTokenIds
            )
        } else {
            // Generate text (timing handled by decoding strategies)
            let inferenceID = InstrumentsProfiler.beginInference(
                promptTokens: actualInputTokens, maxTokens: maxTokens)
            let decodingID = InstrumentsProfiler.beginDecoding(strategy: "vanilla")

            // Encode stop tokens to sequences
            let stopSequences =
                ignoreEos
                ? StopSequences(sequences: [])
                : try validateAndEncodeStopTokens(
                    stopTokens: stopTokens,
                    tokenizer: tokenizer,
                    additionalEosTokenIds: additionalEosTokenIds
                )

            // Check if logits are requested
            let needsLogits = saveLogits != nil || printLogits
            let generatedText: String
            var allLogits: [[LogitsScalarType]] = []
            var allTokenIds: [Int] = []

            if needsLogits {
                // Generate with logits
                let result = try await generator.generateWithLogits(
                    input: input,
                    maxTokens: maxTokens,
                    stopSequences: stopSequences
                )
                generatedText = result.text
                allTokenIds = result.tokenIds
                allLogits = result.logits
            } else {
                // Standard generation without logits
                generatedText = try await generator.generate(
                    input: input,
                    maxTokens: maxTokens,
                    stopSequences: stopSequences
                )
            }

            InstrumentsProfiler.endDecoding(signpostID: decodingID)

            // Generated token count is already set by the decoding strategy
            let generatedTokenCount = await PerformanceMetrics.shared.generatedTokenCount
            InstrumentsProfiler.endInference(generatedTokens: generatedTokenCount, signpostID: inferenceID)

            // End overall timing now that core inference is complete
            await PerformanceMetrics.shared.endOverallTiming()

            // A reply that ends at a stop sequence leaves the engine's generation task winding down.
            // Wait for it, so it does not release the model while the process exits (#535).
            try? await inferenceEngine.cancel()

            // Extract only the generated part (remove prompt from output)
            let formattedPrompt = tokenizer.decode(tokens: promptTokens)
            let generatedOnly =
                generatedText.hasPrefix(formattedPrompt)
                ? String(generatedText.dropFirst(formattedPrompt.count))
                : generatedText

            CLILogger.log("Generation complete!", component: "Main")
            CLILogger.log("Generated text:", component: "Main")

            print(generatedOnly)

            // Handle logits output if requested
            if needsLogits && !allLogits.isEmpty {
                try LogitsWriter.handleOutput(
                    logits: allLogits,
                    generatedTokenIds: allTokenIds,
                    tokenizer: tokenizer,
                    saveLogitsLength: saveLogitsLength,
                    saveJsonPath: saveLogits,
                    printToConsole: printLogits
                )
            }
        }

        // Print performance summary
        await PerformanceMetrics.shared.printSummary(verbose: CLILogger.isVerbose)
        // Which CPU sampler implementation sampled the tokens (a backend can hand rows to another).
        if sampler != .default || verbose {
            print(SamplerUsage.snapshot().summary)
        }

        // Print detailed profiling statistics table when --verbose is enabled
        if verbose {
            await StatsReporter(storage: .shared).printVerboseTable()
        }

        try await reportMemory(measurement, generator: generator, input: input, cacheHit: cacheHit)

        // Log final memory usage
        InstrumentsProfiler.logMemoryUsage(phase: "ModelFinal")

        // Cleanup
        CLILogger.log("Resources cleaned up", component: "Main")
    }

    // MARK: - Memory Measurement

    /// Ends the memory measurement and prints what `--measure-peak-memory` and the other memory flags ask for; does
    /// nothing without them. Generates a few tokens after dropping the mapped model files, to see which the
    /// model needs, with logging off so the engine's per-token logs don't repeat. `--print-memory-chart` adds each
    /// phase's peak and what peak memory is made of.
    private func reportMemory(
        _ measurement: MemoryMeasurement?, generator: TextGenerator, input: Input, cacheHit: Bool
    ) async throws {
        guard let measurement else { return }
        let memory = await measurement.finish {
            let logLevel = CLILogger.level
            CLILogger.level = 0
            defer { CLILogger.level = logLevel }
            _ = try? await generator.generate(input: input, maxTokens: 16, stopSequences: StopSequences(sequences: []))
        }
        print("\n📊 Memory Summary:")
        print(String(repeating: "=", count: 50))
        for line in memory.summaryLines() { print(line) }
        print(String(repeating: "=", count: 50))
        measurement.chart(memory: memory, cacheHit: cacheHit)
        try measurement.writeCSVIfRequested()
    }

    // MARK: - Constrained Generation Helper

    /// The `--json-schema` value: a file's contents when it names a file, otherwise the schema itself.
    private func loadJSONSchema(_ schemaInput: String) throws -> String {
        guard FileManager.default.fileExists(atPath: schemaInput) else { return schemaInput }
        return try String(contentsOfFile: schemaInput, encoding: .utf8)
    }

    private func runConstrainedGeneration(
        schemaInput: String,
        input: Input,
        tokenizer: any Tokenizer,
        inferenceEngine: any InferenceEngine,
        samplingConfiguration: SamplingConfiguration,
        maxTokens: Int,
        actualInputTokens: Int,
        modelVocabSize: Int?,
        additionalEosTokenIds: Set<Int32> = []
    ) async throws {
        let schema = try loadJSONSchema(schemaInput)

        CLILogger.log("Constrained generation with JSON schema", component: "Main")

        let stopSequences = try validateAndEncodeStopTokens(
            stopTokens: stopTokens,
            tokenizer: tokenizer,
            additionalEosTokenIds: additionalEosTokenIds
        )

        guard let vocabSize = modelVocabSize else {
            print(
                "Error: --json-schema requires vocab_size in model config. Add \"vocab_size\" to your model JSON or use --vocab-size."
            )
            throw ExitCode.failure
        }

        let constrainedStrategy: any DecodingStrategy
        if inferenceEngine is any ConstrainedGenerationCapable {
            constrainedStrategy = PipelinedConstrainedDecodingStrategy(
                jsonSchema: schema,
                vocabSize: vocabSize,
                maxWhitespaceCount: maxWhitespaceCount
            )
        } else {
            constrainedStrategy = ConstrainedDecodingStrategy(
                jsonSchema: schema,
                vocabSize: vocabSize,
                maxWhitespaceCount: maxWhitespaceCount
            )
        }

        let inferenceID = InstrumentsProfiler.beginInference(
            promptTokens: actualInputTokens, maxTokens: maxTokens)

        await PerformanceMetrics.shared.recordPromptTokens(actualInputTokens)

        var generatedText = ""
        var generatedTokenCount = 0

        let constrainedStream = try await constrainedStrategy.decode(
            from: input,
            tokenizer: tokenizer,
            inferenceEngine: inferenceEngine,
            samplingConfiguration: samplingConfiguration,
            options: InferenceOptions(maxTokens: maxTokens),
            decoderOptions: DecoderOptions(stopSequences: stopSequences)
        )

        var promptSpan: ProfileSpan? = InstrumentsProfiler.beginPrompt(
            tokens: actualInputTokens, engine: "CoreAI-Constrained")
        var extendSpan: ProfileSpan?

        for try await result in constrainedStream {
            if promptSpan != nil {
                promptSpan?.end()
                promptSpan = nil
                extendSpan = InstrumentsProfiler.beginExtend(step: 0, tokens: 1)
            }
            generatedText += result.text
            generatedTokenCount += 1
            print(result.text, terminator: "")
        }
        promptSpan?.end()
        extendSpan?.end()
        print()

        if let reporting = constrainedStream as? any DecodeOutcomeReporting {
            generatedTokenCount = reporting.tokensGenerated
        }
        await PerformanceMetrics.shared.recordGeneratedTokens(generatedTokenCount)
        InstrumentsProfiler.endInference(generatedTokens: generatedTokenCount, signpostID: inferenceID)
        await PerformanceMetrics.shared.endOverallTiming()
    }

    /// The sampling configuration of the command-line options, without `--seed` unless it is passed
    /// as `seed`. Only speculative decoding does: the GPU pipelined engine and the `bnns` sampler
    /// refuse a seed.
    func parseSamplingStrategy(seed: UInt64? = nil) throws -> SamplingConfiguration {
        let strategy = samplingStrategy.lowercased()

        let config: SamplingConfiguration
        switch strategy {
        case "temperature":
            config = SamplingConfiguration(
                temperature: temperature,
                topK: topK,
                topP: topP,
                minP: minP,
                repetitionPenalty: repetitionPenalty,
                repetitionPenaltyWindow: repetitionPenaltyWindow,
                combined: !synchronousSampling,
                seed: seed,
                backend: sampler
            )
        case "greedy":
            if topK != nil || topP != nil || minP != nil {
                print("Error: --top-k, --top-p, and --min-p cannot be used with --sampling-strategy greedy")
                print("Use --sampling-strategy temperature with --top-k/--top-p/--min-p, or remove them for greedy")
                throw ExitCode.failure
            }
            config = SamplingConfiguration(
                temperature: 0,
                repetitionPenalty: repetitionPenalty,
                repetitionPenaltyWindow: repetitionPenaltyWindow,
                combined: !synchronousSampling,
                backend: sampler
            )
        default:
            print("Error: Unknown sampling strategy '\(samplingStrategy)'")
            print("Valid options: 'temperature', 'greedy'")
            throw ExitCode.failure
        }

        // Validate and warn about suboptimal configurations
        config.validateAndWarn()
        return config
    }

    /// Validate and encode stop tokens to token sequences
    /// - Parameters:
    ///   - stopTokens: Array of stop token strings from CLI
    ///   - tokenizer: Tokenizer to use for encoding
    ///   - additionalEosTokenIds: Additional EOS token IDs from tokenizer config
    /// - Returns: StopSequences containing all valid sequences plus tokenizer EOS tokens
    func validateAndEncodeStopTokens(
        stopTokens: [String],
        tokenizer: any Tokenizer,
        additionalEosTokenIds: Set<Int32> = []
    ) throws -> StopSequences {
        var sequences: [[Int32]] = []

        for stopString in stopTokens {
            // Encode without adding BOS/EOS so special token strings like
            // "<end_of_turn>" resolve to their single token ID, not [BOS, id].
            let tokens = tokenizer.encode(text: stopString, addSpecialTokens: false).map { Int32($0) }

            // Fatal error for empty encodings - user explicitly requested this stop token
            guard !tokens.isEmpty else {
                print("Error: Stop token '\(stopString)' encodes to 0 tokens")
                print("Please check your stop token and ensure it contains valid characters")
                throw ExitCode.failure
            }

            sequences.append(tokens)

            // Log based on sequence length
            if tokens.count == 1 {
                CLILogger.log(
                    "Added stop token: '\(stopString)' → token ID \(tokens[0])",
                    component: "Main"
                )
            } else {
                CLILogger.log(
                    "Added stop sequence: '\(stopString)' → \(tokens.count) tokens \(tokens)",
                    component: "Main"
                )
            }
        }

        // Use new initializer that automatically includes EOS tokens from tokenizer
        return StopSequences(
            for: tokenizer,
            additionalSequences: sequences,
            additionalEosTokenIds: additionalEosTokenIds
        )
    }

    // MARK: - VLM Inference

    /// Runs `rows` copies of `promptTokens` through `lockstepBatchedGenerate`, up to `--max-tokens`
    /// new tokens per row, and prints each row's decoded text.
    ///
    /// Row 0 is greedy. Rows 1 and up sample at `--temperature` (0.8 when it is 0 or less) with
    /// seed `1234 + row`. A row stops on the tokenizer's EOS or an `additionalEosTokenIds` token.
    /// Throws `ValidationError` when the engine is not a `CoreAISequentialEngine` or `rows` exceeds
    /// `bundle.maxBatchSize`.
    private func runBatchPrototype(
        rows: Int,
        inferenceEngine: any InferenceEngine,
        bundle: LanguageModelBundle,
        tokenizer: any Tokenizer,
        promptTokens: [Int],
        additionalEosTokenIds: Set<Int32>
    ) async throws {
        guard let engine = inferenceEngine as? CoreAISequentialEngine else {
            throw ValidationError(
                "--batch-prototype needs a model with an attn_mask input, or --inference-engine-variant coreai-sequential"
            )
        }
        guard rows <= bundle.maxBatchSize else {
            throw ValidationError(
                "--batch-prototype \(rows) exceeds the model's max batch size \(bundle.maxBatchSize). "
                    + "Re-export with --dynamic-batch-size \(rows) or more.")
        }
        var eosTokenIds = additionalEosTokenIds
        if let eos = tokenizer.eosTokenId { eosTokenIds.insert(Int32(eos)) }
        let rowTemperature = temperature > 0 ? temperature : 0.8
        let configs: [SamplingConfiguration] =
            [.greedy]
            + (1..<rows).map { SamplingConfiguration(temperature: rowTemperature, seed: UInt64(1234 + $0)) }

        print("Batched prototype: \(rows) rows, prompt \(promptTokens.count) tokens")
        let result = try await engine.lockstepBatchedGenerate(
            promptRows: Array(repeating: promptTokens.map { Int32($0) }, count: rows),
            configs: configs,
            maxNewTokens: maxTokens,
            eosTokenIds: eosTokenIds)
        for (i, row) in result.tokens.enumerated() {
            let label = i == 0 ? "greedy" : "temperature \(rowTemperature)"
            print("\n=== row \(i) (\(label)) ===\n" + tokenizer.decode(tokens: row.map { Int($0) }))
        }
    }

    private func runVLMInference(
        imagePath: String,
        inferenceEngine: any InferenceEngine,
        bundle: LanguageModelBundle,
        tokenizer: any Tokenizer,
        samplingConfiguration: SamplingConfiguration,
        maxTokens: Int,
        additionalEosTokenIds: Set<Int32>,
        displayPrompt: String
    ) async throws {
        guard let vlmEngine = inferenceEngine as? any MultimodalInferenceEngine, vlmEngine.acceptsMultimodalInput
        else {
            print("Error: --image requires a vision-language model (engine does not support multimodal)")
            throw ExitCode.failure
        }

        let imageURL = URL(fileURLWithPath: imagePath)
        guard FileManager.default.fileExists(atPath: imageURL.path) else {
            print("Error: image not found at \(imagePath)")
            throw ExitCode.failure
        }

        guard let visionConfig = bundle.visionConfig else {
            print("Error: VLM bundle missing 'vision' config in metadata.json")
            throw ExitCode.failure
        }

        if !CLILogger.isVerbose {
            print("Generating...")
        }

        CLILogger.log("Encoding image: \(imagePath)", component: "VLM")
        let embeddedInput = try await vlmEngine.encodeImage(at: imageURL)
        CLILogger.log("Image encoded: \(embeddedInput.tokenCount) visual tokens", component: "VLM")

        let effectivePrompt = imagePromptText(
            displayPrompt, imagePath: imagePath, visionConfig: visionConfig)

        try await runVLMGeneration(
            vlmEngine: vlmEngine,
            embeddedInput: embeddedInput,
            visionConfig: visionConfig,
            tokenizer: tokenizer,
            samplingConfiguration: samplingConfiguration,
            maxTokens: maxTokens,
            additionalEosTokenIds: additionalEosTokenIds,
            displayPrompt: effectivePrompt
        )
    }

    // MARK: - VLM Video Inference

    private func runVLMVideoInference(
        videoPath: String,
        inferenceEngine: any InferenceEngine,
        bundle: LanguageModelBundle,
        tokenizer: any Tokenizer,
        samplingConfiguration: SamplingConfiguration,
        maxTokens: Int,
        additionalEosTokenIds: Set<Int32>,
        displayPrompt: String
    ) async throws {
        guard let vlmEngine = inferenceEngine as? any MultimodalInferenceEngine, vlmEngine.acceptsMultimodalInput
        else {
            print("Error: --video requires a vision-language model (engine does not support multimodal)")
            throw ExitCode.failure
        }

        let videoURL = URL(fileURLWithPath: videoPath)
        guard FileManager.default.fileExists(atPath: videoURL.path) else {
            print("Error: video not found at \(videoPath)")
            throw ExitCode.failure
        }

        guard let visionConfig = bundle.visionConfig else {
            print("Error: VLM bundle missing 'vision' config in metadata.json")
            throw ExitCode.failure
        }

        let sampling = videoSampling.withFrameCount(videoFrames)

        if !CLILogger.isVerbose {
            print("Generating...")
        }

        CLILogger.log("Extracting \(videoFrames) frames from: \(videoPath)", component: "VLM")
        let videoInput = try await VideoInput.fromURL(videoURL, sampling: sampling)
        CLILogger.log("Encoding video frames...", component: "VLM")
        let embeddedInput = try await vlmEngine.encodeVideo(videoInput)
        CLILogger.log(
            "Video encoded: \(embeddedInput.tokenCount) visual tokens from \(videoInput.frameCount ?? 0) frames",
            component: "VLM")

        try await runVLMGeneration(
            vlmEngine: vlmEngine,
            embeddedInput: embeddedInput,
            visionConfig: visionConfig,
            tokenizer: tokenizer,
            samplingConfiguration: samplingConfiguration,
            maxTokens: maxTokens,
            additionalEosTokenIds: additionalEosTokenIds,
            displayPrompt: displayPrompt
        )
    }

    // MARK: - Shared VLM Generation

    private func runVLMGeneration(
        vlmEngine: any MultimodalInferenceEngine,
        embeddedInput: InputEmbeddings,
        visionConfig: VisionConfig,
        tokenizer: any Tokenizer,
        samplingConfiguration: SamplingConfiguration,
        maxTokens: Int,
        additionalEosTokenIds: Set<Int32>,
        displayPrompt: String
    ) async throws {
        let vlmTokens = imagePromptTokens(
            displayPrompt, imageTokenCount: embeddedInput.tokenCount,
            imageTokenId: visionConfig.imageTokenId, tokenizer: tokenizer)

        CLILogger.log(
            "VLM prompt: \(vlmTokens.count) tokens (\(embeddedInput.tokenCount) visual placeholders)",
            component: "VLM")

        var eosTokenIds = Set<Int32>()
        if let eos = tokenizer.eosTokenId { eosTokenIds.insert(Int32(eos)) }
        eosTokenIds.formUnion(additionalEosTokenIds)

        let stopSequences = try validateAndEncodeStopTokens(
            stopTokens: stopTokens,
            tokenizer: tokenizer,
            additionalEosTokenIds: additionalEosTokenIds
        )
        for seq in stopSequences.sequences where seq.count == 1 {
            eosTokenIds.insert(seq[0])
        }

        let inferenceID = InstrumentsProfiler.beginInference(
            promptTokens: vlmTokens.count, maxTokens: maxTokens)
        await PerformanceMetrics.shared.recordPromptTokens(vlmTokens.count)

        let tokenStream = try await vlmEngine.generate(
            with: embeddedInput,
            tokens: vlmTokens,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: (printLogits || saveLogits != nil)
                ? .sampleWithLogits(maxTokens: maxTokens) : .extend(maxTokens: maxTokens)
        )

        CLILogger.log("VLM generate started, maxTokens=\(maxTokens)", component: "VLM")

        var promptSpan: ProfileSpan? = InstrumentsProfiler.beginPrompt(
            tokens: vlmTokens.count, engine: "CoreAIVLM")
        var extendSpan: ProfileSpan?
        let needsLogits = printLogits || saveLogits != nil
        let topKCount = saveLogitsLength.topKForFile ?? 5

        var generatedTokens: [Int] = []
        var allTokenLogits: [TokenLogits] = []
        var textDecoder = StreamingTextDecoder(tokenizer: tokenizer)
        for try await output in tokenStream {
            if promptSpan != nil {
                promptSpan?.end()
                promptSpan = nil
                extendSpan = InstrumentsProfiler.beginExtend(step: 0, tokens: 1)
            }

            let token = output.tokenId
            if eosTokenIds.contains(token) { break }
            generatedTokens.append(Int(token))

            if needsLogits, let logits = output.logits {
                let floatLogits = logits.map { Float($0) }
                let topEntries = LogitsWriter.extractTopK(
                    from: floatLogits, tokenizer: tokenizer, k: topKCount)
                let tokenText = tokenizer.decode(tokens: [Int(token)])
                allTokenLogits.append(
                    TokenLogits(
                        tokenId: token, tokenText: tokenText, topLogits: topEntries))

                if printLogits {
                    let desc = topEntries.prefix(5).map {
                        "[\($0.tokenId)]=\(String(format: "%.3f", $0.logit))"
                    }.joined(separator: " ")
                    print("\n  logits top5: \(desc)", terminator: "")
                }
            }

            if let delta = textDecoder.append(token) {
                print(delta, terminator: "")
                fflush(stdout)
            }
        }
        print(textDecoder.flush(), terminator: "")
        promptSpan?.end()
        extendSpan?.end()
        print()

        if let path = saveLogits, !allTokenLogits.isEmpty {
            try LogitsWriter.saveTopKJSON(tokenLogits: allTokenLogits, path: path)
        }

        InstrumentsProfiler.endInference(
            generatedTokens: generatedTokens.count, signpostID: inferenceID)
        await PerformanceMetrics.shared.recordGeneratedTokens(generatedTokens.count)
        await PerformanceMetrics.shared.endOverallTiming()
        await PerformanceMetrics.shared.printSummary(verbose: CLILogger.isVerbose)

        if verbose {
            await StatsReporter(storage: .shared).printVerboseTable()
        }
        InstrumentsProfiler.logMemoryUsage(phase: "ModelFinal")
    }

    /// Build a VLM prompt using the tokenizer's chat template.
    /// Returns nil if the tokenizer doesn't support multimodal chat templates
    /// or if the template doesn't produce the expected image placeholder tokens.
    /// The prompt text sent with an image: `displayPrompt`, preceded by the image's resolution when
    /// `--image-info` asks for it (`auto` follows the model's metadata). Used by plain and speculative
    /// runs so both put the same text in front of the model.
    private func imagePromptText(
        _ displayPrompt: String, imagePath: String, visionConfig: VisionConfig
    ) -> String {
        let shouldIncludeInfo =
            switch imageInfo {
            case .on: true
            case .off: false
            case .auto: visionConfig.includeImageInfo
            }
        guard shouldIncludeInfo,
            let ciImage = CIImage(contentsOf: URL(fileURLWithPath: imagePath))
        else { return displayPrompt }
        let w = Int(ciImage.extent.width)
        let h = Int(ciImage.extent.height)
        CLILogger.log("Injected image info: \(w)x\(h)", component: "VLM")
        return ImagePlaceholders.imageInfoText(width: w, height: h) + displayPrompt
    }

    /// Prompt tokens for an image prompt: the tokenizer's chat template with the image placeholder
    /// expanded to `imageTokenCount` tokens, else a plain USER/ASSISTANT format. Used by plain and
    /// speculative runs.
    private func imagePromptTokens(
        _ prompt: String, imageTokenCount: Int, imageTokenId: Int32, tokenizer: any Tokenizer
    ) -> [Int32] {
        if let chatTemplateTokens = try? buildVLMPromptFromChatTemplate(
            prompt: prompt, imageTokenCount: imageTokenCount, imageTokenId: imageTokenId,
            tokenizer: tokenizer)
        {
            CLILogger.log("VLM prompt: used tokenizer chat template", component: "VLM")
            return chatTemplateTokens
        }
        CLILogger.log(
            "VLM prompt: no chat template found, using fallback USER/ASSISTANT format", component: "VLM")
        var tokens = tokenizer.encode(text: "USER: ", addSpecialTokens: true).map { Int32($0) }
        tokens.append(contentsOf: [Int32](repeating: imageTokenId, count: imageTokenCount))
        let suffix = "\n" + prompt + "\nASSISTANT:"
        tokens.append(contentsOf: tokenizer.encode(text: suffix, addSpecialTokens: false).map { Int32($0) })
        return tokens
    }

    private func buildVLMPromptFromChatTemplate(
        prompt: String,
        imageTokenCount: Int,
        imageTokenId: Int32,
        tokenizer: any Tokenizer
    ) throws -> [Int32]? {
        // The template should emit the single image token, which is expanded to the image's tokens.
        let imageToken = ImagePlaceholders.text(imageTokenId: imageTokenId, tokenizer: tokenizer)
        guard
            let tokens = try? PromptUtils.maybeApplyTokenizerChatTemplate(
                .prompt("\(imageToken)\n\(prompt)"), tokenizer: tokenizer
            )
        else {
            return nil
        }
        return ImagePlaceholders.expand(
            tokens.map { Int32($0) }, imageTokenId: imageTokenId, tokenCounts: [imageTokenCount])
    }

    // MARK: - Warmup

    /// Dispatches warmup based on the `--warmup` mode.
    /// - `default`: engine-specific default (Core AI pipelined: decode+prefill shapes; static-shape: essential graphs)
    /// - `exact` + `--warmup-length N`: warm a specific shape (GPU only; static-shape always warms essential graphs)
    /// - `off`: skip warmup entirely
    private func performWarmup(
        mode: WarmupMode,
        warmupLength: Int?,
        engine: any InferenceEngine,
        samplingConfiguration: SamplingConfiguration
    ) async throws {
        let queryLength: Int
        switch mode {
        case .defaultMode:
            queryLength = 0
            CLILogger.log("Running engine warmup (mode=default)...", component: "Main")
        case .exact:
            queryLength = warmupLength!  // validate() ensures this is set
            CLILogger.log("Running engine warmup (exact shape \(queryLength))...", component: "Main")
        case .off:
            CLILogger.log("Skipping warmup (--warmup off)", component: "Main")
            return
        }

        let span = InstrumentsProfiler.beginWarmup()
        try await engine.warmup(queryLength: queryLength, sampling: samplingConfiguration)
        span.end()

        if let warmupStats = await StatsStorage.shared.stats(for: .warmup) {
            CLILogger.log(
                "Warmup completed in \(String(format: "%.1f", warmupStats.totalSeconds * 1000))ms",
                component: "Main")
        }
    }
}

extension SamplingParameterError.Parameter {
    /// The `llm-runner` flag that sets this parameter. The frequency and presence penalties have
    /// no flag here, and `validate()` never passes them, so their names are never shown.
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
