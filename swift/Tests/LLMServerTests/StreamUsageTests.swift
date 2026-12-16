// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("stream_options.include_usage")
struct StreamUsageTests {
    @Test("The usage chunk carries no choices and the request's prompt and completion tokens")
    func usageChunkJSON() throws {
        let outcome = StreamingOutcome(
            prefixReuseTokens: 40, ttftSeconds: 0.1, totalSeconds: 0.5, genTokenCount: 7,
            promptTokenCount: 50, finishReason: "stop", systemFingerprint: "fp_1")
        let chunk = usageChunk(id: "coreai-9", created: 1, model: "m", outcome: outcome)
        let obj = try #require(try JSONSerialization.jsonObject(with: JSONEncoder().encode(chunk)) as? [String: Any])
        #expect(obj["id"] as? String == "coreai-9")
        #expect(obj["object"] as? String == "chat.completion.chunk")
        #expect(obj["system_fingerprint"] as? String == "fp_1")
        #expect((obj["choices"] as? [Any])?.isEmpty == true)
        #expect(obj["usage"] as? [String: Int] == ["prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57])
    }

    @Test("Other chunks leave usage out")
    func plainChunkHasNoUsage() throws {
        let plain = ChatCompletionChunk(id: "c", created: 1, model: "m", choices: [])
        let obj = try #require(try JSONSerialization.jsonObject(with: JSONEncoder().encode(plain)) as? [String: Any])
        #expect(obj["usage"] == nil)
    }

    @Test("stream_options without stream: true is a bad request")
    func refusedWithoutStream() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#.utf8))
        await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        }
    }
}
