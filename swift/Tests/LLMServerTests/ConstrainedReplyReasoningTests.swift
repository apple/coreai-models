// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("Reasoning around a reply constrained to a schema")
struct ConstrainedReplyReasoningTests {
    private static let thinking = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
    private static let json = #"{"city": "Paris"}"#

    @Test("A constrained reply's prompt turns thinking off; a free reply's keeps the requested effort")
    func promptEffort() {
        #expect(promptReasoningEffort("high", hasOutputSchema: true) == ReasoningEffort.none)
        #expect(promptReasoningEffort(nil, hasOutputSchema: true) == ReasoningEffort.none)
        #expect(promptReasoningEffort("none", hasOutputSchema: true) == "none")
        #expect(promptReasoningEffort("high", hasOutputSchema: false) == "high")
        #expect(promptReasoningEffort(nil, hasOutputSchema: false) == nil)
    }

    @Test("A response_format reply is its JSON, even when the prompt opened a reasoning block")
    func nonStreamed() {
        let reply = chatReply(
            text: Self.json, finishReason: "stop", raw: false, toolCallMode: .noTools, hasOutputSchema: true,
            thinkingFormat: Self.thinking, promptOpensReasoning: true, toolCallParser: nil)
        #expect(reply.content == Self.json)
        #expect(reply.reasoningContent == nil)
    }

    @Test("A streamed response_format reply streams its JSON as content")
    func streamed() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#.utf8)
        )
        let prepared = PreparedStream(
            requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
            input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
            decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
            requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: true,
            toolCallMode: .noTools, outputSchema: #"{"type": "object"}"#)
        var deltas: [ChatCompletionChunk.Delta] = []
        _ = try await runStreamingLoop(
            started: StartedDecode(tokens: ScriptedStream(pieces: [#"{"city": "#, #""Paris"}"#]), start: .now),
            prepared: prepared, chatRequest: request, state: state, emit: { deltas.append($0) })
        #expect(deltas.compactMap(\.content).joined() == Self.json)
        #expect(deltas.allSatisfy { $0.reasoningContent == nil })
    }
}
