// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import Foundation
import NIOCore
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("Completions prompt token IDs")
struct CompletionTokenIdTests {
    private static let vocabSize = 300

    private func makeState() async throws -> ServerState {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: "")
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: true, maxContextLength: 4096,
            vocabSize: Self.vocabSize, additionalEosTokenIds: [], maxQueueDepth: 1)
        return ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
    }

    @Test(
        "A token ID outside the vocabulary is a 400, not scored",
        arguments: ["[1, 300]", "[-1, 2]", "[[1, 2], [5, 1000000]]"])
    func outOfRangeTokenIdIsBadRequest(prompt: String) async throws {
        let request = try JSONDecoder().decode(
            CompletionRequest.self, from: Data(#"{"model": "m", "prompt": \#(prompt), "echo": true}"#.utf8))
        let state = try await makeState()
        let error = await #expect(throws: ServerError.self) {
            _ = try await runLoglikelihood(req: request, state: state)
        }
        #expect(error?.isBadRequest == true)
        #expect(error?.localizedDescription.contains("out of range (vocab size 300)") == true)
    }

    @Test(
        "The completions handler answers an out-of-range token ID with a 400",
        arguments: ["[1, 300]", "[-1, 2]", "[[1, 2], [5, 1000000]]"])
    func outOfRangeTokenIdIsBadRequestOverHTTP(prompt: String) async throws {
        let body = ByteBuffer(string: #"{"model": "m", "prompt": \#(prompt), "echo": true}"#)
        let response = try await handleCompletionsFromBody(body: body, state: try await makeState())
        #expect(response.status.code == 400)
    }

    @Test("An in-range token ID is accepted: the last ID in the vocabulary is a 200")
    func lastInRangeTokenIdIsAccepted() async throws {
        // One token, so nothing is scored and the engine is never called.
        let body = ByteBuffer(string: #"{"model": "m", "prompt": [299], "echo": true}"#)
        let response = try await handleCompletionsFromBody(body: body, state: try await makeState())
        #expect(response.status.code == 200)
    }
}
