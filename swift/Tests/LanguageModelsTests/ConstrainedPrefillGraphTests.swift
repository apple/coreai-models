// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing
import Tokenizers

@testable import CoreAILanguageModels

#if (arch(arm64) || arch(arm64e)) && canImport(CoreAI)

/// Schema-constrained generation on a bundle with a prefill graph, with the graph loaded and without.
/// Needs a text model bundle exported with a `prefill` function, named by `COREAI_TEST_PREFILL_GRAPH_BUNDLE`.
@Suite(
    "Constrained generation with a prefill graph", .serialized,
    .enabled(if: ProcessInfo.processInfo.environment["COREAI_TEST_PREFILL_GRAPH_BUNDLE"] != nil))
struct ConstrainedPrefillGraphTests {
    /// After `{` the grammar allows only this key, so its tokens arrive in one jump-forward step.
    private static let key = "temperature_in_degrees_celsius"
    private static let schema = """
        {"type": "object", "properties": {"\(key)": {"type": "integer"}}, "required": ["\(key)"], \
        "additionalProperties": false}
        """
    private static let prompt = "It is a warm afternoon in Lisbon. Report the temperature as JSON."

    private func reply(prefillGraph: PrefillGraphPolicy) async throws -> String {
        let bundle = try LanguageModelBundle(
            from: ProcessInfo.processInfo.environment["COREAI_TEST_PREFILL_GRAPH_BUNDLE"]!)
        let engine = try await EngineFactory.createEngine(
            bundle: bundle,
            options: EngineOptions(
                variant: "coreai-pipelined", prefillGraphPolicy: prefillGraph, tensorData: bundle.tensorData))
        let tokenizer = try await bundle.loadTokenizer()
        let strategy = PipelinedConstrainedDecodingStrategy(jsonSchema: Self.schema, vocabSize: bundle.vocabSize)
        let stream = try await strategy.decode(
            from: .prompt(Self.prompt), tokenizer: tokenizer, inferenceEngine: engine, samplingConfiguration: .greedy,
            options: InferenceOptions(maxTokens: 32),
            decoderOptions: DecoderOptions(stopSequences: StopSequences(for: tokenizer, additionalEosTokenIds: [])))
        var text = ""
        for try await result in stream { text += result.text }
        return text
    }

    private func decodedKeys(_ text: String) throws -> [String] {
        let object = try JSONSerialization.jsonObject(with: Data(text.utf8))
        return try #require(object as? [String: Any]).keys.sorted()
    }

    @Test("A multi-token prompt and a multi-token jump-forward step decode the schema's object")
    func promptAndJumpForward() async throws {
        let withGraph = try await reply(prefillGraph: .on)
        let withoutGraph = try await reply(prefillGraph: .off)
        #expect(try decodedKeys(withGraph) == [Self.key])
        #expect(try decodedKeys(withoutGraph) == [Self.key])
    }
}

#endif
