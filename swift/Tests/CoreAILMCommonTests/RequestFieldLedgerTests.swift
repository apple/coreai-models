// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

/// What a chat request reports about the fields the server does not use, and what it refuses.
@Suite("Chat request field ledger")
struct RequestFieldLedgerTests {
    private func decode(_ fields: String) throws -> ChatCompletionRequest {
        let json = #"{"messages":[{"role":"user","content":"hi"}]"# + (fields.isEmpty ? "" : ",\(fields)") + "}"
        return try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
    }

    @Test("A plain request has no warnings and nothing unsupported")
    func plainRequest() throws {
        let req = try decode(#""model":"m","temperature":0.5,"max_tokens":8,"stream":false"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
    }

    @Test("Unknown fields are reported, sorted by name")
    func unknownFields() throws {
        let req = try decode(
            #""user":"u","tool_choice":"auto","min_p":0.1,"parallel_tool_calls":false"#)
        #expect(req.warnings == ["min_p: not used, ignored", "user: not used, ignored"])
        #expect(req.unsupported == nil)
    }

    // Some clients send these defaults on every request; the server does what they ask.
    @Test("n 1, logprobs false and top_logprobs 0 are honoured, not reported")
    func defaultsOfRefusedFields() throws {
        let req = try decode(#""n":1,"logprobs":false,"top_logprobs":0"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
        #expect(ChatCompletionRequest.defaultOnlyFields == ["n", "logprobs", "top_logprobs"])
    }

    @Test("The additive penalties and logit_bias are honoured, not reported")
    func penaltiesAndLogitBias() throws {
        let req = try decode(#""frequency_penalty":0.5,"presence_penalty":-0.5,"logit_bias":{"42":-100}"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
        for key in [
            ChatCompletionRequest.CodingKeys.frequencyPenalty, .presencePenalty, .logitBias,
        ] {
            #expect(ChatCompletionRequest.support(key) == .honoured)
        }
    }

    @Test("An explicit null is not reported")
    func nullFields() throws {
        let req = try decode(#""tool_choice":null,"n":null,"logprobs":null"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
    }

    @Test(
        "A value the server cannot give, or one of the wrong type, is unsupported",
        arguments: [
            #""n":2"#, #""logprobs":true"#, #""top_logprobs":3"#,
            #""n":"2""#, #""n":2.5"#, #""logprobs":"true""#, #""top_logprobs":"3""#,
        ])
    func unsupportedValues(field: String) throws {
        let req = try decode(field)
        #expect(req.unsupported != nil)
    }

    @Test("Every decoded field has a decision, and every one is honoured")
    func everyFieldHasADecision() {
        let ignored = ChatCompletionRequest.CodingKeys.allCases.filter {
            ChatCompletionRequest.support($0) != .honoured
        }
        #expect(ignored.isEmpty)
    }

    @Test("return_token_ids is honoured, not reported")
    func returnTokenIds() throws {
        let req = try decode(#""return_token_ids":true"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
        #expect(ChatCompletionRequest.support(.returnTokenIds) == .honoured)
    }

    @Test("Warnings are encoded on the response and the chunk, and left out when nil")
    func warningsEncoding() throws {
        let response = ChatCompletionResponse(
            id: "1", model: "m",
            choices: [.init(index: 0, message: .init(role: "assistant", content: "hi"), finishReason: "stop")],
            warnings: ["user: not used, ignored"])
        let json = String(decoding: try JSONEncoder().encode(response), as: UTF8.self)
        #expect(json.contains(#""warnings":["user: not used, ignored"]"#))

        let chunk = ChatCompletionChunk(
            id: "1", model: "m", choices: [.init(index: 0, delta: .init(role: "assistant"), finishReason: nil)])
        #expect(!String(decoding: try JSONEncoder().encode(chunk), as: UTF8.self).contains("warnings"))
    }
}
