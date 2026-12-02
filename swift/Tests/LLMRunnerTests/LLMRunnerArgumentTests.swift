// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import Testing

@testable import llm_runner

/// Covers how `llm-runner` parses the raw-token options.
@Suite("LLMRunner arguments")
struct LLMRunnerArgumentTests {
    @Test("--raw-continuation names the ids to score beside --raw-tokens")
    func parsesRawContinuation() throws {
        let runner = try LLMRunner.parse([
            "--raw-tokens", "context.json", "--raw-continuation", "continuation.json", "--save-logits", "out.json",
        ])
        #expect(runner.rawTokens == "context.json")
        #expect(runner.rawContinuation == "continuation.json")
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
        #expect(!runner.noLatentReasoning)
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

    @Test("latent reasoning turns on when the bundle declares it, unless --no-latent-reasoning")
    func detectsLatentReasoning() throws {
        let runner = try LLMRunner.parse(["--model", "bundle", "--prompt-file", "q.txt"])
        #expect(runner.enabledTools.isEmpty)  // python is opt-in
        #expect(RunnerTool.tools(enabled: runner.enabledTools).map(\.name) == ["search"])
        #expect(runner.usesLatentReasoning(bundleConfig: Self.base))
        #expect(!runner.usesLatentReasoning(bundleConfig: nil))
        #expect(runner.latentReasoningRunProblem(speculating: false) == nil)
        #expect(runner.latentReasoningConfig(from: Self.base) == Self.base)

        let forcedOff = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--no-latent-reasoning"])
        #expect(!forcedOff.usesLatentReasoning(bundleConfig: Self.base))
        #expect(forcedOff.plainDecodingProblem(speculating: false) == nil)
    }

    @Test("misused latent-reasoning options are rejected")
    func rejectsLatentReasoningMisuse() throws {
        // The old trace flag is gone.
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--hybrid-json-output", "o.json"])
        }
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--no-latent-reasoning", "--tools", "python", "--prompt", "q"])
        }
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--tools", "python,shell"])
        }
        #expect(throws: (any Error).self) {
            try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--max-response-tokens", "0"])
        }

        // A latent-reasoning bundle needs a prompt; a plain bundle refuses latent-only options and --seed.
        let noPrompt = try LLMRunner.parse(["--model", "bundle"])
        #expect(noPrompt.latentReasoningRunProblem(speculating: false) != nil)
        let plain = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--tools", "python"])
        #expect(plain.plainDecodingProblem(speculating: false) != nil)
        let seeded = try LLMRunner.parse(["--model", "bundle", "--prompt", "q", "--seed", "1"])
        #expect(seeded.plainDecodingProblem(speculating: false) != nil)
        #expect(seeded.plainDecodingProblem(speculating: true) == nil)
        #expect(seeded.latentReasoningRunProblem(speculating: false) == nil)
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
            ["--no-latent-reasoning", "--latent-engine", "sync"],
        ] {
            #expect(throws: (any Error).self) { try LLMRunner.parse(["--model", "bundle", "--prompt", "q"] + misuse) }
        }
    }

    @Test("logits on a latent-reasoning bundle score raw text and refuse trajectory-only options")
    func latentScoringOptions() throws {
        let scoring = ["--model", "bundle", "--apply-chat-template=false", "--save-logits", "o.json"]
        let prompt = try LLMRunner.parse(scoring + ["--prompt", "text", "--max-tokens", "0"])
        #expect(prompt.scoresLatentLogits)
        #expect(prompt.latentScoringProblem(speculating: false) == nil)
        // A continuation is scored whatever --max-tokens says, as on the plain path.
        let continuation = try LLMRunner.parse(scoring + ["--prompt", "a", "--continuation", " b"])
        #expect(continuation.latentScoringProblem(speculating: false) == nil)
        #expect(!(try LLMRunner.parse(["--model", "bundle", "--prompt", "q"])).scoresLatentLogits)

        for misuse in [
            ["--prompt", "text"],  // generates by default
            ["--prompt", "text", "--max-tokens", "0", "--apply-chat-template=true"],
            ["--max-tokens", "0"],
            ["--prompt", "text", "--max-tokens", "0", "--tools", "python"],
            ["--prompt", "text", "--max-tokens", "0", "--latent-engine", "sync"],
            ["--prompt", "text", "--max-tokens", "0", "--seed", "1"],
        ] {
            let runner = try LLMRunner.parse(scoring + misuse)
            #expect(runner.latentScoringProblem(speculating: false) != nil, "\(misuse)")
        }
        #expect(prompt.latentScoringProblem(speculating: true) != nil)
    }
}
