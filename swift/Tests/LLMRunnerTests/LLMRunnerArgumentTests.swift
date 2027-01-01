// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import CoreAIMemoryMeasurement
import CoreAIShared
import Foundation
import Testing

@testable import llm_runner

/// Covers how `llm-runner` parses the raw-token options.
@Suite("LLMRunner arguments")
struct LLMRunnerArgumentTests {
    @Test("--prefill-graph parses auto, on and off, defaults to auto, and rejects anything else")
    func parsesPrefillGraph() throws {
        #expect(try LLMRunner.parse(["--model", "bundle"]).prefillGraphPolicy == .auto)
        for policy in PrefillGraphPolicy.allCases {
            #expect(
                try LLMRunner.parse(["--model", "bundle", "--prefill-graph", policy.rawValue]).prefillGraphPolicy
                    == policy)
        }
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prefill-graph", "skip"])
        }
    }

    @Test("--raw-continuation names the ids to score beside --raw-tokens")
    func parsesRawContinuation() throws {
        let runner = try LLMRunner.parse([
            "--raw-tokens", "context.json", "--raw-continuation", "continuation.json", "--save-logits", "out.json",
        ])
        #expect(runner.rawTokens == "context.json")
        #expect(runner.rawContinuation == "continuation.json")
    }

    @Test(
        "--continuation with an option that takes its own path is refused, naming the option",
        arguments: [
            ["--image", "photo.jpg"], ["--video", "clip.mp4"], ["--batch-prototype", "2"],
        ])
    func refusesContinuationConflicts(option: [String]) throws {
        let scoring = [
            "--model", "bundle", "--prompt", "q", "--apply-chat-template=false",
            "--continuation", "a", "--save-logits", "out.json",
        ]
        #expect(try LLMRunner.parse(scoring).continuation == "a")
        #expect {
            try LLMRunner.parse(scoring + option)
        } throws: { error in
            LLMRunner.message(for: error).contains("--continuation cannot be used with \(option[0])")
        }
    }

    @Test(
        "--json-schema with an option whose path ignores the schema is refused, naming the option",
        arguments: [
            ["--image", "photo.jpg"], ["--video", "clip.mp4"], ["--batch-prototype", "2"],
            ["--continuation", "a", "--save-logits", "out.json"],
        ])
    func refusesJSONSchemaConflicts(option: [String]) throws {
        let constrained = ["--model", "bundle", "--prompt", "q", "--json-schema", "{}"]
        #expect(try LLMRunner.parse(constrained).jsonSchema == "{}")
        #expect {
            try LLMRunner.parse(constrained + option)
        } throws: { error in
            LLMRunner.message(for: error).contains("--json-schema cannot be used with \(option[0])")
        }
    }

    @Test(
        "--json-schema is accepted on the paths that apply it",
        arguments: [
            ["--raw-tokens", "context.json", "--raw-continuation", "continuation.json", "--save-logits", "out.json"],
            ["--prompt", "q", "--image", "photo.jpg", "--prompt-lookup", "--sampling-strategy", "greedy"],
        ])
    func acceptsJSONSchemaWhereApplied(options: [String]) throws {
        let runner = try LLMRunner.parse(["--model", "bundle", "--json-schema", "{}"] + options)
        #expect(runner.jsonSchema == "{}")
    }

    private static let base = LatentReasoningConfig(
        latentOpenTokenId: 1, latentCloseTokenId: 2, thinkOpenTokenId: 3, thinkCloseTokenId: 4, eosTokenIds: [0])

    @Test("latent-reasoning options parse and override the metadata")
    func parsesLatentReasoningOptions() throws {
        let runner = try LLMRunner.parse([
            "--model", "bundle", "--prompt", "How many?", "--seed", "7",
            "--trace-json-output", "out.json", "--tools", "python", "--min-latent-steps", "4",
            "--max-latent-steps", "64", "--max-response-tokens", "512", "--dump-latents", "l.bin",
        ])
        #expect(runner.prompt == "How many?")
        #expect(runner.seed == 7)
        #expect(runner.traceJSONOutput == "out.json")
        #expect(runner.dumpLatents == "l.bin")
        #expect(runner.enabledTools == [.python])
        #expect(
            runner.latentReasoningFlags == [
                "--trace-json-output", "--dump-latents", "--tools", "--min-latent-steps",
                "--max-latent-steps", "--max-response-tokens",
            ])

        let config = runner.latentReasoningConfig(from: Self.base)
        #expect(config.minLatentSteps == 4)
        #expect(config.maxLatentSteps == 64)
        #expect(config.maxResponseTokens == 512)
    }

    @Test("a latent-reasoning run needs only a prompt; the bundle's settings apply unchanged")
    func detectsLatentReasoning() throws {
        let runner = try LLMRunner.parse(["--model", "bundle", "--prompt-file", "q.txt"])
        #expect(runner.enabledTools.isEmpty)  // python is opt-in
        #expect(RunnerTool.tools(enabled: runner.enabledTools).map(\.name) == ["search"])
        #expect(runner.latentReasoningRunProblem(speculating: false) == nil)
        #expect(runner.latentIgnoredOptions.isEmpty)
        #expect(runner.latentReasoningConfig(from: Self.base) == Self.base)
        // --no-latent-reasoning is gone: the standard engines cannot run these bundles.
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--no-latent-reasoning"])
        }
    }

    @Test("misused latent-reasoning options are rejected at parse time")
    func rejectsLatentReasoningFlags() throws {
        for misuse in [
            ["--hybrid-json-output", "o.json"],  // the old trace flag is gone
            ["--tools", "python,shell"],
            ["--max-response-tokens", "0"],
            ["--min-latent-steps=-1"],
            ["--max-latent-steps=-1"],
            ["--replay-report", "r.txt"],
        ] {
            #expect(throws: (any Error).self, "\(misuse)") {
                try LLMRunner.parse(["--model", "bundle", "--prompt", "q"] + misuse)
            }
        }
        // Each guard names its own problem.
        var runner = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        runner.minLatentSteps = -1
        #expect(runner.latentReasoningFlagProblem()?.contains("--min-latent-steps") == true)
        runner.minLatentSteps = nil
        runner.maxLatentSteps = -1
        #expect(runner.latentReasoningFlagProblem()?.contains("--max-latent-steps") == true)
        runner.maxLatentSteps = nil
        runner.replayReport = "r.txt"
        #expect(runner.latentReasoningFlagProblem()?.contains("--replay-report requires --replay-trajectory") == true)
    }

    @Test("a latent-reasoning run refuses each option it would ignore, naming it")
    func rejectsLatentReasoningMisuse() throws {
        let cases: [([String], String)] = [
            (["--prompt", "q", "--raw-continuation", "c.json"], "--raw-continuation"),
            (["--prompt", "q", "--image", "i.png"], "--image"),
            (["--prompt", "q", "--json-schema", "{}"], "--json-schema"),
            (["--prompt", "q", "--continuation", "c"], "--continuation"),
            (["--prompt", "q", "--max-tokens", "64"], "--max-tokens (the budget is --max-response-tokens)"),
            // Given at its default value is still given.
            (["--prompt", "q", "--max-tokens", "50"], "--max-tokens (the budget is --max-response-tokens)"),
            (["--prompt", "q", "--apply-chat-template=false"], "--apply-chat-template=false"),
            (["--prompt", "q", "--min-p", "0.05"], "--min-p"),
            (
                ["--prompt", "q", "--repetition-penalty", "1.1", "--repetition-penalty-window", "64"],
                "--repetition-penalty-window"
            ),
            (["--prompt", "q", "--synchronous-sampling"], "--synchronous-sampling"),
            (["--prompt", "q", "--stop-tokens", "x"], "--stop-tokens"),
            (["--prompt", "q", "--inference-engine-variant", "static-shape"], "--inference-engine-variant"),
            (["--prompt", "q", "--inference-engine-variant", "default"], "--inference-engine-variant"),
            (["--prompt", "q", "--temperature=-1"], "--temperature must be >= 0"),
            (["--prompt", "q", "--top-k=-1"], "--top-k must be >= 0"),
            (["--prompt", "q", "--top-p", "1.5"], "--top-p must be in (0, 1]"),
            (["--prompt", "q", "--warmup", "off"], "--warmup"),
            (["--prompt", "q", "--measure-peak-memory"], "memory measurement"),
            (["--prompt", "q", "--prefill-graph", "off"], "--prefill-graph off"),
            ([], "requires --prompt or --prompt-file"),
            (["--prompt", "q", "--prompt-file", "q.txt"], "mutually exclusive"),
        ]
        for (flags, expected) in cases {
            let runner = try LLMRunner.parse(["--model", "bundle"] + flags)
            let problem = runner.latentReasoningRunProblem(speculating: false)
            #expect(problem?.contains(expected) == true, "\(flags): \(problem ?? "nil")")
        }
        let speculative = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        #expect(speculative.latentReasoningRunProblem(speculating: true)?.contains("speculative decoding") == true)

        // A plain bundle refuses latent-only options and an unspeculated --seed.
        let plain = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--tools", "python"])
        #expect(plain.plainDecodingProblem(speculating: false)?.contains("--tools") == true)
        let seeded = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--seed", "1"])
        #expect(seeded.plainDecodingProblem(speculating: false)?.contains("--seed") == true)
        #expect(seeded.plainDecodingProblem(speculating: true) == nil)
        #expect(seeded.latentReasoningRunProblem(speculating: false) == nil)
    }

    @Test("sampling options override the bundle's latent-reasoning settings; options not given leave them")
    func latentSamplingOverrides() throws {
        let base = LatentReasoningConfig(
            latentOpenTokenId: 10, latentCloseTokenId: 11, thinkOpenTokenId: 12, thinkCloseTokenId: 13,
            eosTokenIds: [0], temperature: 0.6, topP: 0.95, topK: 20, repetitionPenalty: 1.1)
        func config(_ flags: [String]) throws -> LatentReasoningConfig {
            let runner = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"] + flags)
            #expect(runner.latentReasoningRunProblem(speculating: false) == nil, "\(flags)")
            return runner.latentReasoningConfig(from: base)
        }

        // Nothing given: the bundle's values, not the CLI's own defaults (temperature 0.7).
        let untouched = try config([])
        #expect(untouched.temperature == 0.6 && untouched.topK == 20 && untouched.topP == 0.95)
        #expect(untouched.repetitionPenalty == 1.1)

        let given = try config([
            "--temperature", "0.9", "--top-k", "5", "--top-p", "0.8", "--repetition-penalty", "1.3",
        ])
        #expect(given.temperature == 0.9 && given.topK == 5 && given.topP == 0.8 && given.repetitionPenalty == 1.3)
        // The CLI default typed out is an override like any other value.
        #expect(try config(["--temperature", "0.7"]).temperature == 0.7)
        #expect(try config(["--sampling-strategy", "greedy"]).temperature == 0)
        #expect(try config(["--sampling-strategy", "greedy", "--temperature", "0"]).temperature == 0)
        #expect(try config(["--sampling-strategy", "temperature"]).temperature == 0.6)

        let conflict = try LLMRunner.parse(
            ["--model", "bundle", "--prompt", "q", "--sampling-strategy", "greedy", "--temperature", "0.5"])
        #expect(
            conflict.latentReasoningRunProblem(speculating: false)?.contains("conflicts with --temperature") == true)
        let unknown = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--sampling-strategy", "beam"])
        #expect(unknown.latentReasoningRunProblem(speculating: false)?.contains("'temperature' or 'greedy'") == true)

        // The plain path reads the same defaults as before.
        let plain = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        #expect(plain.temperature == 0.7 && plain.maxTokens == 50)
        #expect(plain.samplingStrategy == "temperature" && plain.inferenceEngineVariant == "default")
    }

    @Test("--latent-engine picks the backend; replay and latent dumps default to, and need, sync")
    func latentEngineChoice() throws {
        let plain = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        #expect(plain.resolvedLatentEngine == .pipelined)
        let sync = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--latent-engine", "sync"])
        #expect(sync.resolvedLatentEngine == .sync)
        #expect(sync.latentReasoningFlags == ["--latent-engine"])
        let dump = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--dump-latents", "l.bin"])
        #expect(dump.resolvedLatentEngine == .sync)
        let replay = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--replay-trajectory", "r.json"])
        #expect(replay.resolvedLatentEngine == .sync)

        for misuse in [
            ["--dump-latents", "l.bin", "--latent-engine", "pipelined"],
            ["--replay-trajectory", "r.json", "--latent-engine", "pipelined"],
            ["--latent-engine", "fast"],
        ] {
            #expect(throws: (any Error).self) { try LLMRunner.parse(["--model", "bundle", "--prompt", "q"] + misuse) }
        }
    }

    @Test("logits on a latent-reasoning bundle score raw text and refuse trajectory-only options, naming them")
    func latentScoringOptions() throws {
        let scoring = ["--model", "bundle", "--apply-chat-template=false", "--save-logits", "o.json"]
        let prompt = try LLMRunner.parse(scoring + ["--prompt", "text", "--max-tokens", "0"])
        #expect(prompt.scoresLatentLogits)
        #expect(prompt.latentScoringProblem(speculating: false) == nil)
        // A continuation is scored whatever --max-tokens says, as on the plain path.
        let continuation = try LLMRunner.parse(scoring + ["--prompt", "a", "--continuation", " b"])
        #expect(continuation.latentScoringProblem(speculating: false) == nil)
        #expect(!(try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])).scoresLatentLogits)
        let printed = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--print-logits"])
        #expect(printed.scoresLatentLogits)

        let misuses: [([String], String)] = [
            (["--prompt", "text"], "--max-tokens 0"),  // generates by default
            (["--prompt", "text", "--max-tokens", "0", "--apply-chat-template=true"], "--apply-chat-template=false"),
            (["--max-tokens", "0"], "need --prompt or --prompt-file"),
            (["--prompt", "text", "--max-tokens", "0", "--tools", "python"], "--tools"),
            (["--prompt", "text", "--max-tokens", "0", "--latent-engine", "sync"], "--latent-engine"),
            (["--prompt", "text", "--max-tokens", "0", "--seed", "1"], "--seed"),
            (["--prompt", "text", "--max-tokens", "0", "--raw-continuation", "c.json"], "--raw-continuation"),
            (["--prompt", "text", "--max-tokens", "0", "--top-k", "5"], "--top-k"),
            (["--prompt", "text", "--max-tokens", "0", "--temperature", "0.7"], "--temperature"),
            (["--prompt", "text", "--max-tokens", "0", "--inference-engine-variant", "ane"], "--inference-engine"),
            (["--prompt", "text", "--max-tokens", "0", "--prefill-graph", "off"], "--prefill-graph off"),
        ]
        for (misuse, expected) in misuses {
            let runner = try LLMRunner.parse(scoring + misuse)
            let problem = runner.latentScoringProblem(speculating: false)
            #expect(problem?.contains(expected) == true, "\(misuse): \(problem ?? "nil")")
        }
        #expect(prompt.latentScoringProblem(speculating: true)?.contains("speculative decoding") == true)
    }

    /// A metadata.json-only LLM bundle under `root`, with or without `language.ngram_hash`.
    private static func llmBundle(named name: String, ngramHash: Bool, in root: URL) throws -> LanguageModelBundle {
        let dir = root.appending(path: name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let ngramField =
            ngramHash
            ? #""ngram_hash": {"multipliers": [3], "head_primes": [5, 7], "heads_per_ngram": 1, "eos_token_id": 0, "history_len": 2, "initial_history": [0, 0]},"#
            : ""
        let metadata = """
            {
              "metadata_version": "\(ngramHash ? "0.4" : "0.2")",
              "kind": "llm",
              "name": "\(name)",
              "assets": { "main": "model.aimodel" },
              "language": {
                "tokenizer": "test-tokenizer",
                "vocab_size": 1024,
                \(ngramField)
                "max_context_length": 2048
              }
            }
            """
        try metadata.write(to: dir.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        return try LanguageModelBundle(at: dir)
    }

    @Test("--image-strategy parses each strategy, rejects anything else, and reaches the engine options")
    func imageStrategyReachesEngineOptions() throws {
        let root = FileManager.default.temporaryDirectory.appending(
            path: "LLMRunnerArgumentTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let bundle = try Self.llmBundle(named: "plain", ngramHash: false, in: root)

        let unset = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        #expect(unset.imageStrategy == nil)
        #expect(unset.plainEngineOptions(bundle: bundle).imageStrategy == nil)

        for (value, expected) in [("stretch", ImageStrategy.stretch), ("center_crop", .centerCrop), ("pad", .pad)] {
            let runner = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--image-strategy", value])
            #expect(runner.imageStrategy == expected)
            #expect(runner.plainEngineOptions(bundle: bundle).imageStrategy == expected)
        }
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--image-strategy", "crop"])
        }
    }

    @Test("--image-strategy warns on a static-shape VLM only, and only when given")
    func imageStrategyIgnoredWarning() throws {
        let given = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--image-strategy", "pad"])
        #expect(given.imageStrategyIgnoredWarning(tokenMerge: .decoderGather)?.contains("--image-strategy") == true)
        #expect(given.imageStrategyIgnoredWarning(tokenMerge: .separateEmbedding) == nil)

        let unset = try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])
        #expect(unset.imageStrategyIgnoredWarning(tokenMerge: .decoderGather) == nil)
    }

    @Test("speculative decoding refuses each sampling flag it cannot apply, naming it")
    func speculativeRefusesSamplingFlags() throws {
        for mode in [["--speculative"], ["--prompt-lookup"], ["--draft-model", "draft"]] {
            let speculating = ["--model", "bundle", "--prompt", "q"] + mode
            for (flag, value) in [
                ("--top-k", "40"), ("--top-p", "0.9"), ("--min-p", "0.05"), ("--repetition-penalty", "1.3"),
            ] {
                do {
                    _ = try LLMRunner.parse(speculating + [flag, value])
                    Issue.record("\(mode) should refuse \(flag)")
                } catch {
                    #expect("\(error)".contains("\(flag) cannot be used with speculative decoding"), "\(error)")
                }
            }
            #expect(throws: Never.self) {
                try LLMRunner.parse(speculating + ["--temperature", "0.7", "--seed", "7"])
            }
        }
    }

    @Test("--seed reaches the sampling configuration of a speculative run only")
    func onlySpeculativeSamplingTakesSeed() throws {
        let seeded = ["--model", "bundle", "--prompt", "q", "--temperature", "0.7", "--seed", "7"]
        // The pipelined engine and the bnns sampler refuse a seeded configuration.
        for flags in [["--inference-engine-variant", "coreai-pipelined"], ["--sampler", "bnns"]] {
            #expect(try LLMRunner.parse(seeded + flags).parseSamplingStrategy().seed == nil)
        }
        let speculative = try LLMRunner.parse(seeded + ["--prompt-lookup"])
        #expect(try speculative.parseSamplingStrategy(seed: speculative.seed).seed == 7)
    }

    @Test("speculative decoding refuses a target or draft bundle that declares language.ngram_hash")
    func speculativeRefusesNgramHash() throws {
        let root = FileManager.default.temporaryDirectory.appending(
            path: "LLMRunnerArgumentTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let plain = try Self.llmBundle(named: "plain", ngramHash: false, in: root)
        let ngram = try Self.llmBundle(named: "ngram", ngramHash: true, in: root)

        let runner = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--speculative"])
        #expect(runner.speculativeDecodingProblem(target: plain, draft: nil) == nil)
        #expect(runner.speculativeDecodingProblem(target: plain, draft: plain) == nil)

        let target = runner.speculativeDecodingProblem(target: ngram, draft: nil)
        #expect(target?.contains("target ngram") == true)
        #expect(target?.contains("--draft-model, --prompt-lookup or --speculative") == true)
        let draft = runner.speculativeDecodingProblem(target: plain, draft: ngram)
        #expect(draft?.contains("draft ngram") == true)
        #expect(draft?.contains("ngram_hash") == true)
    }

    @Test("The --expert-* defaults are the engine's default options")
    func expertDefaults() throws {
        #expect(try LLMRunner.parse(["--model", "bundle"]).expertStreaming.options == ExpertStreamingOptions())
        #expect(try ExpertStreamingArguments.parse([]).givenFlags.isEmpty)
    }

    @Test("--expert-* values parse into the engine's options; invalid ones are refused")
    func expertOptions() throws {
        let model = ["--model", "bundle"]
        for unit in ExpertStreamingOptions.ComputeUnit.allCases {
            let runner = try LLMRunner.parse(model + ["--expert-compute-unit", unit.rawValue])
            #expect(runner.expertStreaming.options.computeUnit == unit)
        }
        #expect(
            try LLMRunner.parse(model + ["--expert-compute-unit", "neural-engine"]).expertStreaming.options.computeUnit
                == .neuralEngine)
        let options = try LLMRunner.parse(
            model + [
                "--expert-cache-mb", "2048", "--expert-policy", "lfu", "--prefetch", "off", "--expert-slot-order",
                "stable", "--expert-page-cache", "--expert-input-sets", "0", "--expert-fill-ahead", "off",
            ]
        ).expertStreaming.options
        #expect(
            options
                == ExpertStreamingOptions(
                    computeUnit: .neuralEngine, cacheBytes: 2048 << 20, policy: .lfu, prefetch: false,
                    slotOrder: .stable, bypassPageCache: false, inputSets: 0, fillAhead: false))
        #expect(try LLMRunner.parse(model).expertStreaming.options.bypassPageCache)
        #expect(try LLMRunner.parse(model + ["--expert-cache-mb", "0"]).expertStreaming.options.cacheBytes == 0)
        for invalid in [
            ["--expert-compute-unit", "ane"], ["--expert-policy", "fifo"], ["--expert-slot-order", "sorted"],
            // `=` keeps a negative value from reading as a flag.
            ["--expert-cache-mb=-1"], ["--expert-cache-mb", "\(Int.max >> 19)"], ["--expert-input-sets=-1"],
        ] {
            #expect(throws: (any Error).self, "\(invalid)") { try LLMRunner.parse(model + invalid) }
        }
    }

    @Test("--expert-* options are refused where no streaming engine runs: speculative decoding and latent reasoning")
    func expertOptionsNeedPlainGeneration() throws {
        let plain = ["--model", "bundle", "--prompt", "q", "--expert-compute-unit", "gpu"]
        #expect(throws: Never.self) { try LLMRunner.parse(plain) }
        for mode in [["--speculative"], ["--prompt-lookup"], ["--draft-model", "draft"]] {
            #expect {
                try LLMRunner.parse(plain + mode)
            } throws: { error in
                LLMRunner.message(for: error).contains("--expert-compute-unit apply to plain generation")
            }
        }
        // A speculative run with every expert option at its default is fine.
        #expect(throws: Never.self) { try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--prompt-lookup"]) }
        let latent = try LLMRunner.parse(plain)
        #expect(latent.latentIgnoredOptions.contains("--expert-compute-unit"))
        #expect(latent.latentReasoningRunProblem(speculating: false)?.contains("--expert-compute-unit") == true)
    }
}
