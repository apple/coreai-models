// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import NIOCore
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("/v1/completions only scores")
struct CompletionsRouteTests {
    /// Prompts are one token long, so nothing reaches the engine and a scoring request returns 200.
    @Test(
        "A request for new tokens without echo is a 400; scoring requests are not",
        arguments: [
            // The body an lm-eval generate_until request sends.
            (#"{"prompt":[[5]],"model":"m","max_tokens":256,"temperature":0.0,"stop":["Q:"],"seed":1}"#, 400),
            (#"{"prompt":[[5]],"max_tokens":16,"logprobs":1}"#, 400),
            // The body an lm-eval loglikelihood request sends.
            (#"{"prompt":[[5]],"model":"m","temperature":0,"max_tokens":1,"logprobs":1,"seed":1,"echo":true}"#, 200),
            (#"{"prompt":[[5]],"logprobs":0}"#, 200),
            (#"{"prompt":[[5]],"max_tokens":0}"#, 200),
        ])
    func refusesGeneration(body: String, status: Int) async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: true, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: StubImageEngine(acceptsMultimodalInput: false),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let response = try await handleCompletionsFromBody(body: ByteBuffer(string: body), state: state)
        #expect(Int(response.status.code) == status)
        if status == 400 {  // Not a decode failure: the same body with echo scores.
            let echoed = ByteBuffer(string: #"{"echo":true,"# + body.dropFirst())
            #expect(try await handleCompletionsFromBody(body: echoed, state: state).status.code == 200)
        }
    }

    /// Switching to an engine that has logprobs would not help a request that wants to generate, so
    /// that request gets the 400, not the 501 that names the variant.
    @Test("A request for new tokens gets the 400 even where scoring is unsupported")
    func refusesGenerationBeforeTheVariantCheck() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: StubImageEngine(acceptsMultimodalInput: false),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let generate = ByteBuffer(string: #"{"prompt":[[5]],"max_tokens":16}"#)
        #expect(try await handleCompletionsFromBody(body: generate, state: state).status.code == 400)
        let score = ByteBuffer(string: #"{"prompt":[[5]],"echo":true,"logprobs":1}"#)
        #expect(try await handleCompletionsFromBody(body: score, state: state).status.code == 501)
    }
}
