// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import Foundation
import Testing

@testable import llm_server

@Suite("Chat request fields the server refuses")
struct UnsupportedFieldTests {
    @Test("A value the server cannot give is a bad request naming the field, before generation")
    func refused() async throws {
        let request = try ImageInputTests.request(#"[{"role":"user","content":"hi"}]"#, extra: #","logprobs":true"#)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        let error = await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        }
        #expect(error?.isBadRequest == true)
        #expect(error?.localizedDescription.hasPrefix("logprobs:") == true)
    }
}

@Suite("Chat request fields the server honours")
struct HonouredFieldTests {
    @Test("The additive penalties and logit_bias reach the sampling configuration")
    func penaltiesReachTheSampler() async throws {
        let request = try ImageInputTests.request(
            #"[{"role":"user","content":"hi"}]"#,
            extra: #","temperature":0.7,"frequency_penalty":0.5,"presence_penalty":-0.25,"logit_bias":{"1":-100}"#)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        let prepared = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        #expect(prepared.samplingConfig.frequencyPenalty == 0.5)
        #expect(prepared.samplingConfig.presencePenalty == -0.25)
        #expect(prepared.samplingConfig.logitBias == [1: -100])
    }
}

@Suite("Chat request warnings in replies")
struct RequestWarningsReplyTests {
    private static let unknownField = #","min_p":0.1"#

    @Test("A non-streamed reply carries the request's warnings")
    func nonStreamed() async throws {
        let request = try ImageInputTests.request(#"[{"role":"user","content":"hi"}]"#, extra: Self.unknownField)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        let outcome = try await runChatCompletion(chatRequest: request, state: state)
        #expect(outcome.response.warnings == ["min_p: not used, ignored"])
    }

    @Test("Only the first streamed chunk carries the request's warnings")
    func streamedFirstChunkOnly() async throws {
        let request = try ImageInputTests.request(
            #"[{"role":"user","content":"hi"}]"#, extra: Self.unknownField + #","stream":true"#)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        let prepared = try await prepareStreaming(chatRequest: request, state: state)
        func chunk(_ delta: ChatCompletionChunk.Delta) -> ChatCompletionChunk {
            streamChunk(
                delta, finishReason: nil, tokenIds: nil, prepared: prepared, chatRequest: request, created: 0,
                state: state)
        }
        #expect(chunk(.init(role: "assistant", content: nil)).warnings == ["min_p: not used, ignored"])
        #expect(chunk(.init(role: nil, content: "hi")).warnings == nil)
    }
}
