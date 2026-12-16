// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing
import Tokenizers

@testable import CoreAILanguageModels

#if (arch(arm64) || arch(arm64e)) && canImport(CoreAI)

/// The first tokens after a prefill, from the pipelined engine and from the sequential engine, which awaits every run.
/// Needs a text model bundle named by `COREAI_TEST_PREFILL_SYNC_BUNDLE`; one with a prefill graph or recurrent state
/// covers the most ground.
@Suite(
    "First tokens after a prefill match the sequential engine", .serialized,
    .enabled(if: ProcessInfo.processInfo.environment["COREAI_TEST_PREFILL_SYNC_BUNDLE"] != nil))
struct PrefillSyncParityTests {
    private static let sentence =
        "The harbor master logged each ship that arrived, its cargo, and the hour it tied up at the pier. "

    /// Prompts from a few words to several hundred tokens.
    private static let prompts = [1, 8, 40].map { String(repeating: sentence, count: $0) + "Summarize the log." }

    private func load(_ variant: String) async throws -> (any InferenceEngine, any Tokenizer) {
        let bundle = try LanguageModelBundle(
            from: ProcessInfo.processInfo.environment["COREAI_TEST_PREFILL_SYNC_BUNDLE"]!)
        let engine = try await EngineFactory.createEngine(
            bundle: bundle, options: EngineOptions(variant: variant, tensorData: bundle.tensorData))
        return (engine, try await bundle.loadTokenizer())
    }

    private func replies(_ variant: String) async throws -> [String] {
        let (engine, tokenizer) = try await load(variant)
        var replies: [String] = []
        for prompt in Self.prompts {
            try await engine.reset()
            let stream = try await VanillaDecodingStrategy().decode(
                from: .prompt(prompt), tokenizer: tokenizer, inferenceEngine: engine, samplingConfiguration: .greedy,
                options: InferenceOptions(maxTokens: 16),
                decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])))
            var text = ""
            for try await result in stream { text += result.text }
            replies.append(text)
        }
        return replies
    }

    @Test("Greedy replies match for short and long prompts")
    func pipelinedMatchesSequential() async throws {
        let sequential = try await replies("coreai-sequential")
        let pipelined = try await replies("coreai-pipelined")
        #expect(pipelined == sequential)
    }
}

#endif
