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
    @Test(
        "A value the server cannot give is refused before generation",
        arguments: [#","n":2"#, #","logprobs":true"#, #","top_logprobs":3"#])
    func refused(extra: String) async throws {
        let request = try ImageInputTests.request(#"[{"role":"user","content":"hi"}]"#, extra: extra)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        }
    }
}

@Suite("Chat request fields the server honours")
struct HonouredFieldTests {
    @Test("The additive penalties and logit_bias reach the sampling configuration")
    func penaltiesReachTheSampler() async throws {
        let request = try ImageInputTests.request(
            #"[{"role":"user","content":"hi"}]"#,
            extra: #","temperature":0.7,"frequency_penalty":0.5,"presence_penalty":-0.25,"logit_bias":{"1":-100}"#)
        #expect(request.warnings.isEmpty)
        let state = try await ImageInputTests.makeState(engine: StubImageEngine(acceptsMultimodalInput: false))
        let prepared = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        #expect(prepared.samplingConfig.frequencyPenalty == 0.5)
        #expect(prepared.samplingConfig.presencePenalty == -0.25)
        #expect(prepared.samplingConfig.logitBias == [1: -100])
    }
}
