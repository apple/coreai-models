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

@Suite("Request stop strings")
struct StopSequenceTests {
    @Test("Stop strings are matched as text; only the EOS tokens are matched by ID")
    func stopStrings() {
        let stops = buildStopSequences(
            stop: ["\n\n", "", "END"], tokenizer: MockTokenizer(prependsBos: true), additionalEosTokenIds: [])

        #expect(stops.texts == ["\n\n", "END"])
        #expect(stops.sequences == [[2]])
        #expect(stops.singleTokenStopIds == [2])
    }

    @Test("A stop string that is one token is also a stop token for a JSON-schema grammar")
    func stopStringOfOneToken() {
        // One token per byte; with special tokens the BOS would make "\n" two tokens.
        let stops = buildStopSequences(
            stop: ["\n", "END"], tokenizer: MockTokenizer(prependsBos: true), additionalEosTokenIds: [])

        #expect(stops.texts == ["\n", "END"])
        #expect(stops.singleTokenStopIds == [2, 10])
    }

    @Test("Without stop strings only the EOS tokens remain")
    func noStopStrings() {
        let tokenizer = MockTokenizer(prependsBos: true)
        let stops = buildStopSequences(stop: nil, tokenizer: tokenizer, additionalEosTokenIds: [7])

        #expect(stops.sequences == [[2], [7]])
        #expect(stops.texts.isEmpty)
    }

    private func request(stop: [String]) throws -> ChatCompletionRequest {
        let body: [String: Any] = ["messages": [["role": "user", "content": "hi"]], "stop": stop]
        return try JSONDecoder().decode(
            ChatCompletionRequest.self, from: try JSONSerialization.data(withJSONObject: body))
    }

    @Test("More than four stop strings, or one over 256 bytes, is a bad request")
    func stopStringLimits() throws {
        try checkStopStrings(request(stop: ["a", "b", "c", String(repeating: "a", count: 256)]))

        let tooMany = #expect(throws: ServerError.self) {
            try checkStopStrings(request(stop: ["a", "b", "c", "d", "e"]))
        }
        #expect(tooMany?.isBadRequest == true)
        #expect(tooMany?.localizedDescription == "too many stop strings (5); maximum 4")

        // 129 characters, 258 bytes.
        let tooLong = #expect(throws: ServerError.self) {
            try checkStopStrings(request(stop: [String(repeating: "\u{E9}", count: 129)]))
        }
        #expect(tooLong?.isBadRequest == true)
        #expect(tooLong?.localizedDescription == "stop string too long (258 bytes of UTF-8); maximum 256")
    }

    @Test("Too many stop strings is a 400 before the request waits for a slot, not a 429 when the queue is full")
    func stopStringLimitsBeforeQueueing() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 0)
        let state = ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }

        let refused = try request(stop: ["a", "b", "c", "d", "e"])
        #expect(try await handleChatCompletion(refused, state: state).status == .badRequest)
        #expect(try await handleChatCompletion(request(stop: ["a"]), state: state).status == .tooManyRequests)
        await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: refused, state: state)
        }
    }
}
