// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import CoreAIMemoryMeasurement
import CoreAIShared
import Foundation
import Tokenizers

/// `--latent-engine`: the latent-reasoning backend.
enum LatentEngineChoice: String, ExpressibleByArgument, CaseIterable, Sendable {
    /// `LatentReasoningEngine`: the decoder reads each step's readout before it encodes the next.
    case sync
    /// `LatentReasoningPipelinedEngine`: steps run on the GPU ahead of the CPU.
    case pipelined
}

/// Latent reasoning: one trajectory on a bundle whose metadata declares `language.latent_reasoning`
/// (an `ids_or_latent` decoder with a `latent_next` output). Turned on by the bundle; the standard
/// engines cannot drive such a decoder, so it has no plain-decoding mode.
extension LLMRunner {
    /// The latent-reasoning options given on the command line.
    var latentReasoningFlags: [String] {
        [
            traceJSONOutput != nil ? "--trace-json-output" : nil,
            dumpLatents != nil ? "--dump-latents" : nil,
            !enabledTools.isEmpty ? "--tools" : nil,
            minLatentSteps != nil ? "--min-latent-steps" : nil,
            maxLatentSteps != nil ? "--max-latent-steps" : nil,
            maxResponseTokens != nil ? "--max-response-tokens" : nil,
            replayTrajectory != nil ? "--replay-trajectory" : nil,
            replayReport != nil ? "--replay-report" : nil,
            latentEngine != nil ? "--latent-engine" : nil,
        ].compactMap { $0 }
    }

    /// Option problems that do not depend on the bundle, or nil.
    func latentReasoningFlagProblem() -> String? {
        if let n = minLatentSteps, n < 0 { return "--min-latent-steps must be >= 0" }
        if let n = maxLatentSteps, n < 0 { return "--max-latent-steps must be >= 0 (0 for no cap)" }
        if let n = maxResponseTokens, n < 1 { return "--max-response-tokens must be >= 1" }
        if replayReport != nil && replayTrajectory == nil { return "--replay-report requires --replay-trajectory" }
        if latentEngine == .pipelined && (replayTrajectory != nil || dumpLatents != nil) {
            return "--replay-trajectory and --dump-latents need --latent-engine sync"
        }
        return nil
    }

    /// The latent-reasoning backend: `--latent-engine`, else pipelined unless a debug option needs sync.
    var resolvedLatentEngine: LatentEngineChoice {
        latentEngine ?? (replayTrajectory != nil || dumpLatents != nil ? .sync : .pipelined)
    }

    /// The sampling options a latent-reasoning run applies over the bundle's settings
    /// (`latentReasoningConfig(from:)`); logits scoring samples nothing and refuses them.
    var latentSamplingOptions: [String] {
        [
            temperatureOption != nil ? "--temperature" : nil,
            topK != nil ? "--top-k" : nil,
            topP != nil ? "--top-p" : nil,
            repetitionPenalty != nil ? "--repetition-penalty" : nil,
            samplingStrategyOption != nil ? "--sampling-strategy" : nil,
        ].compactMap { $0 }
    }

    /// Options neither latent-reasoning path reads: the latent sampler has no min-p and penalizes
    /// the whole context, the bundle's metadata sets stops, and the latent engines take no variant,
    /// warmup or memory measurement.
    var latentIgnoredOptions: [String] {
        [
            minP != nil ? "--min-p" : nil,
            repetitionPenaltyWindow != nil ? "--repetition-penalty-window" : nil,
            synchronousSampling ? "--synchronous-sampling" : nil,
            !stopTokens.isEmpty ? "--stop-tokens" : nil,
            inferenceEngineVariantOption != nil ? "--inference-engine-variant" : nil,
            warmup != .defaultMode ? "--warmup" : nil,
            memoryOptions.measuresMemory ? "memory measurement" : nil,
            promptList != nil ? "--prompt-list" : nil,
        ].compactMap { $0 }
    }

    /// Why a latent-reasoning run cannot start with these options, or nil.
    func latentReasoningRunProblem(speculating: Bool) -> String? {
        let unsupported =
            [
                speculating ? "speculative decoding" : nil,
                rawTokens != nil ? "--raw-tokens" : nil,
                rawContinuation != nil ? "--raw-continuation" : nil,
                imagePath != nil ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
                jsonSchema != nil ? "--json-schema" : nil,
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                continuation != nil ? "--continuation" : nil,
                maxTokensOption != nil ? "--max-tokens (the budget is --max-response-tokens)" : nil,
                applyChatTemplate ? nil : "--apply-chat-template=false (the prompt always takes the bundle's format)",
                prefillGraphPolicy == .off ? "--prefill-graph off (latent reasoning needs the prefill graph)" : nil,
            ].compactMap { $0 } + latentIgnoredOptions
        if !unsupported.isEmpty {
            return "latent reasoning cannot be combined with \(unsupported.joined(separator: ", ")); it decodes with "
                + "the bundle's language.latent_reasoning settings (overrides: --temperature, --top-k, --top-p, "
                + "--repetition-penalty, --sampling-strategy greedy, --seed, --min-latent-steps, --max-latent-steps, "
                + "--max-response-tokens; backend: --latent-engine)"
        }
        if let t = temperatureOption, !(t.isFinite && t >= 0) { return "--temperature must be >= 0" }
        if let k = topK, k < 0 { return "--top-k must be >= 0 (0 for no top-k)" }
        if let p = topP, !(p > 0 && p <= 1) { return "--top-p must be in (0, 1]" }
        if let strategy = samplingStrategyOption?.lowercased() {
            guard strategy == "temperature" || strategy == "greedy" else {
                return "--sampling-strategy must be 'temperature' or 'greedy', got '\(strategy)'"
            }
            if strategy == "greedy", let t = temperatureOption, t != 0 {
                return "--sampling-strategy greedy conflicts with --temperature \(t)"
            }
        }
        if prompt != nil && promptFile != nil {
            return "--prompt and --prompt-file are mutually exclusive"
        }
        if prompt == nil && promptFile == nil {
            return "latent reasoning requires --prompt or --prompt-file"
        }
        return nil
    }

    /// Why plain decoding cannot run with these options, or nil.
    func plainDecodingProblem(speculating: Bool) -> String? {
        let flags = latentReasoningFlags
        if !flags.isEmpty {
            return "\(flags.joined(separator: ", ")) need a bundle with `language.latent_reasoning` in metadata.json"
        }
        if seed != nil && !speculating {
            return
                "--seed applies to speculative decoding (--draft-model, --prompt-lookup or --speculative) and latent reasoning"
        }
        if topK == 0 {
            // validate() lets 0 through for latent-reasoning bundles, where it means "no top-k".
            return "--top-k must be > 0 (0 means no top-k only on latent-reasoning bundles)"
        }
        return nil
    }

    /// Whether a latent-reasoning bundle's run scores text instead of decoding a trajectory: it
    /// asks for logits (`--save-logits` or `--print-logits`).
    var scoresLatentLogits: Bool { saveLogits != nil || printLogits }

    /// Why logits scoring on a latent-reasoning bundle cannot run with these options, or nil.
    func latentScoringProblem(speculating: Bool) -> String? {
        let unsupported =
            [
                speculating ? "speculative decoding" : nil,
                rawTokens != nil ? "--raw-tokens" : nil,
                rawContinuation != nil ? "--raw-continuation" : nil,
                imagePath != nil ? "--image" : nil,
                videoPath != nil ? "--video" : nil,
                jsonSchema != nil ? "--json-schema" : nil,
                batchPrototypeRows != nil ? "--batch-prototype" : nil,
                seed != nil ? "--seed" : nil,
                prefillGraphPolicy == .off ? "--prefill-graph off (latent reasoning needs the prefill graph)" : nil,
            ].compactMap { $0 } + latentReasoningFlags + latentSamplingOptions + latentIgnoredOptions
        if !unsupported.isEmpty {
            return "\(unsupported.joined(separator: ", ")) cannot be combined with --save-logits or --print-logits "
                + "on a latent-reasoning bundle, which teacher-force the text through main in token mode"
        }
        if prompt != nil && promptFile != nil {
            return "--prompt and --prompt-file are mutually exclusive"
        }
        if prompt == nil && promptFile == nil {
            return "--save-logits and --print-logits need --prompt or --prompt-file"
        }
        if applyChatTemplate {
            return "--save-logits and --print-logits on a latent-reasoning bundle score raw text: "
                + "pass --apply-chat-template=false"
        }
        if continuation == nil && maxTokens != 0 {
            return "--save-logits and --print-logits on a latent-reasoning bundle score every position of the prompt "
                + "and generate nothing: pass --max-tokens 0, or --continuation to score a continuation"
        }
        return nil
    }

    /// The prompt of a latent-reasoning run, `--prompt` or `--prompt-file` read as the plain path
    /// reads it (`--raw-tokens` is refused before).
    func latentPromptText() throws -> String {
        guard case .text(let text) = try resolvePromptInput() else {
            throw ValidationError("latent reasoning takes a text prompt")
        }
        return text
    }

    /// The latent engines' options; clears the bundle's Core AI cache first with `--clear-coreai-cache`.
    func latentEngineOptions(bundle: LanguageModelBundle) throws -> EngineOptions {
        if clearCoreAICache {
            _ = try PreparedModel.clearCache(at: bundle.bundlePath)
        }
        return EngineOptions(
            variant: inferenceEngineVariant,
            kvCacheStrategy: kvCacheStrategy,
            kvCacheSize: kvCacheInitialCapacity,
            prefillChunkSize: chunkSize,
            prefillChunkThreshold: chunkThreshold,
            prefillGraphPolicy: prefillGraphPolicy,
            tensorData: bundle.tensorData)
    }

    /// Logits of raw text on a latent-reasoning bundle, written as the plain path's continuation
    /// evaluation (`LogitsWriter.handleEvaluationOutput`). With `--continuation`, the prompt is the
    /// context and the continuation is scored, split as the plain path splits it; without, every
    /// prompt token after the first is scored. Each scored token's logits come from `main` in token
    /// mode on the synchronous engine, teacher-forced one token at a time.
    func runLatentScoring(bundle: LanguageModelBundle) async throws {
        let text = try latentPromptText()
        let tokenizer = try await bundle.loadTokenizer()
        let context: [Int32]
        let scored: [Int32]
        let contextText: String
        let scoredText: String
        if let continuation {
            let encoding = ContinuationEncoding(context: text, continuation: continuation, tokenizer: tokenizer)
            context = encoding.contextTokens
            scored = encoding.continuationTokens
            contextText = text
            scoredText = continuation
        } else {
            let ids = tokenizer.encode(text: text).map { Int32($0) }
            context = Array(ids.prefix(1))
            scored = Array(ids.dropFirst())
            contextText = tokenizer.decode(tokens: context.map { Int($0) })
            scoredText = tokenizer.decode(tokens: scored.map { Int($0) })
        }
        guard !context.isEmpty, !scored.isEmpty else {
            throw ValidationError(
                "nothing to score: \(context.count) context and \(scored.count) scored tokens "
                    + "(the prompt needs at least two tokens, or a non-empty context and continuation)")
        }
        guard context.count + scored.count <= bundle.maxContextLength else {
            throw ValidationError(
                "\(context.count + scored.count) tokens exceed the context length \(bundle.maxContextLength)")
        }

        let loadStart = ContinuousClock.now
        FileHandle.standardError.write(Data("⏳ Loading \(bundle.name)...\n".utf8))
        let engine = try await EngineFactory.makeLatentReasoningEngine(
            bundle: bundle, options: try latentEngineOptions(bundle: bundle))
        let scoreStart = ContinuousClock.now
        FileHandle.standardError.write(
            Data("   loaded in \(String(format: "%.1f", (scoreStart - loadStart).inSeconds))s (sync engine)\n".utf8))

        let logits = try await engine.scoreForcedContinuation(context: context, continuation: scored)
        FileHandle.standardError.write(
            Data(
                ("scored \(scored.count) positions after \(context.count) context tokens in "
                    + "\(String(format: "%.1f", (ContinuousClock.now - scoreStart).inSeconds))s "
                    + "(teacher-forced, token mode)\n").utf8))
        try LogitsWriter.handleEvaluationOutput(
            result: ContinuationEvaluationResult(contextTokens: context, continuationTokens: scored, logits: logits),
            context: contextText,
            continuation: scoredText,
            tokenizer: tokenizer,
            saveLogitsLength: saveLogitsLength,
            saveJsonPath: saveLogits,
            printToConsole: printLogits
        )
    }

    /// The bundle's latent-reasoning settings with the CLI overrides applied.
    func latentReasoningConfig(from base: LatentReasoningConfig) -> LatentReasoningConfig {
        var config = base
        if let t = temperatureOption { config.temperature = t }
        if samplingStrategyOption?.lowercased() == "greedy" { config.temperature = 0 }
        if let k = topK { config.topK = k }
        if let p = topP { config.topP = p }
        if let penalty = repetitionPenalty { config.repetitionPenalty = penalty }
        if let n = minLatentSteps { config.minLatentSteps = n }
        if let n = maxLatentSteps { config.maxLatentSteps = n }
        if let n = maxResponseTokens { config.maxResponseTokens = n }
        return config
    }

    func runLatentReasoning(bundle: LanguageModelBundle, config: LatentReasoningConfig) async throws {
        let question = try latentPromptText()
        let loadStart = ContinuousClock.now
        FileHandle.standardError.write(Data("⏳ Loading \(bundle.name)...\n".utf8))
        let options = try latentEngineOptions(bundle: bundle)
        let tokenizer = try await bundle.loadTokenizer()
        let codec = LatentReasoningTokenizerCodec(tokenizer: tokenizer)
        let seed = self.seed ?? 0
        var replay: TrajectoryReplay?
        let prompt = try config.promptTokens(question: question, tokenizer: tokenizer)
        if let replayTrajectory {
            guard config.temperature == 0 else {
                throw ValidationError("--replay-trajectory needs temperature 0: pass --temperature 0")
            }
            replay = try TrajectoryReplay(
                path: replayTrajectory, config: config, codec: codec, ourPrompt: prompt.tokens)
        }
        let tools =
            if let replay { ReplayTool.tools(replay: replay) } else { RunnerTool.tools(enabled: enabledTools) }
        let decoder: LatentReasoningDecoder
        switch resolvedLatentEngine {
        case .sync:
            let engine = try await EngineFactory.makeLatentReasoningEngine(bundle: bundle, options: options)
            decoder = try LatentReasoningDecoder(
                config: config, stepper: engine, codec: codec, tools: tools, seed: seed)
        case .pipelined:
            let engine = try await EngineFactory.makeLatentReasoningPipelinedEngine(
                bundle: bundle, reasoning: config, options: options)
            decoder = try LatentReasoningDecoder(
                config: config, pipeline: engine, codec: codec, tools: tools, seed: seed)
        }
        FileHandle.standardError.write(
            Data(
                ("   loaded in \(String(format: "%.1f", (ContinuousClock.now - loadStart).inSeconds))s "
                    + "(\(resolvedLatentEngine.rawValue) engine)\n").utf8))

        CLILogger.log(
            "Latent reasoning prompt: \(prompt.tokens.count) tokens, ends in <think>: \(prompt.endsInThink), ids: \(prompt.tokens)",
            component: "LatentReasoning")
        decoder.replay = replay

        // Raw little-endian float16, hidden-size values per injected latent vector, concatenated.
        var latentBytes = Data()
        if dumpLatents != nil {
            decoder.onLatentInjected = { vector in
                vector.withUnsafeBytes { latentBytes.append(contentsOf: $0) }
            }
        }

        var result = try await decoder.run(
            promptTokens: replay?.promptTokens ?? prompt.tokens, promptEndsInThink: prompt.endsInThink
        ) {
            event in
            switch event {
            case .text(let text), .observation(let text):
                print(text, terminator: "")
            case .latentSpan(let steps, _):
                // Between the streamed <latent> and </latent> tokens.
                print("[\(steps) latent steps]", terminator: "")
            }
            fflush(stdout)
        }
        print("\n")
        FileHandle.standardError.write(
            Data(
                ("end_reason=\(result.endReason) text_tokens=\(result.textTokens) latent_steps=\(result.latentSteps) "
                    + "spans=\(result.latentSpans) python=\(result.pythonCalls) search=\(result.searchCalls) "
                    + "wall=\(String(format: "%.1f", result.wallTimeS))s "
                    + "decode=\(String(format: "%.1f", result.decodeStepsPerS)) steps/s\n").utf8))

        if let dumpLatents {
            try latentBytes.write(to: URL(fileURLWithPath: dumpLatents))
            result.latentDump = dumpLatents
            FileHandle.standardError.write(
                Data("latent dump: \(latentBytes.count) bytes, \(result.latentSteps) vectors -> \(dumpLatents)\n".utf8))
        }
        if let traceJSONOutput {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            try encoder.encode(result).write(to: URL(fileURLWithPath: traceJSONOutput))
        }
        if let replay {
            let report = replay.report(result: result)
            FileHandle.standardError.write(
                Data(
                    ("replay: text \(report.text.agree)/\(report.text.steps) agree "
                        + "(\(String(format: "%.2f", report.text.agreementPct))%), "
                        + "\(report.text.realDisagreements) real + \(report.text.nearTieDisagreements) near-tie disagreements; "
                        + "latent exits \(report.latentAgree)/\(report.latentSpans.count); "
                        + "end ours=\(report.ourEndReason) ref=\(report.refEndReason); \(report.issues.count) issues\n")
                        .utf8))
            if let replayReport {
                let encoder = JSONEncoder()
                encoder.keyEncodingStrategy = .convertToSnakeCase
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
                try encoder.encode(report).write(to: URL(fileURLWithPath: replayReport))
            }
        }
    }
}
