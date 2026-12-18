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

@Suite("--request-timeout", .timeLimit(.minutes(1)))
struct RequestTimeoutTests {
    static func endlessState() async throws -> (ServerState, URL) {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 1_000_000, defaultTemperature: 0, defaultTopP: nil,
            defaultTopK: nil, defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false,
            maxContextLength: 1 << 20, vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: EndlessEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        return (state, directory)
    }

    static let request = #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1000000}"#

    @Test("A non-streamed reply past its deadline returns the text so far with finish_reason length")
    func nonStreamed() async throws {
        let (state, directory) = try await Self.endlessState()
        defer { try? FileManager.default.removeItem(at: directory) }
        let chatRequest = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.request.utf8))

        let outcome = try await runChatCompletion(
            chatRequest: chatRequest, state: state, deadline: SuspendingClock().now + .milliseconds(200))

        let choice = try #require(outcome.response.choices.first)
        #expect(choice.finishReason == "length")
        #expect(outcome.genTokenCount > 0)
        #expect(!(choice.message.content ?? "").isEmpty)
    }

    @Test("A stream past its deadline ends with finish_reason length")
    func streamed() async throws {
        let (state, directory) = try await Self.endlessState()
        defer { try? FileManager.default.removeItem(at: directory) }
        let chatRequest = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.request.utf8))
        let prepared = try await prepareStreaming(chatRequest: chatRequest, state: state)
        let started = try await startStreamingDecode(prepared: prepared, chatRequest: chatRequest, state: state)
        let deltas = Counter()

        let outcome = try await runStreamingLoop(
            started: started, prepared: prepared, chatRequest: chatRequest, state: state,
            deadline: SuspendingClock().now + .milliseconds(200), emit: { _ in deltas.add() })

        #expect(outcome.finishReason == "length")
        #expect(outcome.genTokenCount > 0)
        #expect(deltas.value > 0)
    }
}
