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

    @Test("Known fields are not reported, and unknown ones are, sorted by name")
    func unknownFields() throws {
        let known = try decode(
            #""model":"m","temperature":0.5,"max_tokens":8,"frequency_penalty":0.5,"logit_bias":{"42":-100},"#
                + #""tool_choice":"auto","parallel_tool_calls":false,"return_token_ids":true"#)
        #expect(known.warnings.isEmpty)
        #expect(known.unsupported == nil)

        let req = try decode(#""z_a":1,"user":"u","service_tier":"auto","min_p":0.1,"metadata":{},"temperature":1"#)
        #expect(
            req.warnings == [
                "metadata: not used, ignored", "min_p: not used, ignored", "service_tier: not used, ignored",
                "user: not used, ignored", "z_a: not used, ignored",
            ])
    }

    // Some clients send these defaults on every request.
    @Test("n 1, logprobs false and top_logprobs 0 are honoured, not reported")
    func defaultsAreHonoured() throws {
        let req = try decode(#""n":1.0,"logprobs":false,"top_logprobs":0"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
    }

    @Test("An explicit null is neither reported nor refused")
    func nullFields() throws {
        let req = try decode(#""min_p":null,"n":null,"logprobs":null,"top_logprobs":null"#)
        #expect(req.warnings.isEmpty)
        #expect(req.unsupported == nil)
    }

    @Test(
        "A value the server cannot give, or one of the wrong type, is refused, naming the field",
        arguments: [
            (#""n":2"#, "n:"), (#""n":0"#, "n:"), (#""n":"1""#, "n:"), (#""n":2.5"#, "n:"),
            (#""logprobs":true"#, "logprobs:"), (#""logprobs":"false""#, "logprobs:"),
            (#""top_logprobs":3"#, "top_logprobs:"), (#""top_logprobs":"0""#, "top_logprobs:"),
        ])
    func unsupportedValues(field: String, prefix: String) throws {
        let req = try decode(field)
        #expect(req.unsupported?.hasPrefix(prefix) == true)
        #expect(req.warnings.isEmpty)
    }

    @Test("Every default-only field in the ledger is refused at another value")
    func everyDefaultOnlyFieldIsRefused() throws {
        let keys = ChatCompletionRequest.CodingKeys.allCases.filter {
            ChatCompletionRequest.support($0) != .honoured
        }
        #expect(!keys.isEmpty)
        for key in keys {
            let req = try decode(#""\#(key.stringValue)":"x""#)
            #expect(req.unsupported?.hasPrefix("\(key.stringValue): ") == true)
        }
    }

    @Test("Warnings are encoded on the response and the chunk, and left out of both when nil")
    func warningsEncoding() throws {
        func json(_ value: some Encodable) throws -> String {
            String(decoding: try JSONEncoder().encode(value), as: UTF8.self)
        }
        let choice = ChatCompletionResponse.Choice(
            index: 0, message: .init(role: "assistant", content: "hi"), finishReason: "stop")
        let chunkChoice = ChatCompletionChunk.ChunkChoice(index: 0, delta: .init(role: "assistant"), finishReason: nil)
        let warned = ["user: not used, ignored"]
        let warning = #""warnings":["user: not used, ignored"]"#
        let response = ChatCompletionResponse(id: "1", model: "m", choices: [choice], warnings: warned)
        let chunk = ChatCompletionChunk(id: "1", model: "m", choices: [chunkChoice], warnings: warned)
        #expect(try json(response).contains(warning))
        #expect(try json(chunk).contains(warning))
        #expect(!(try json(ChatCompletionResponse(id: "1", model: "m", choices: [choice])).contains("warnings")))
        #expect(!(try json(ChatCompletionChunk(id: "1", model: "m", choices: [chunkChoice])).contains("warnings")))
    }
}
