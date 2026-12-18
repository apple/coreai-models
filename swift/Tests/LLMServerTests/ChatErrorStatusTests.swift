// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import Testing

@testable import llm_server

@Suite("Chat error status")
struct ChatErrorStatusTests {
    @Test("A request the engine refuses is a 400, from the preflight or the decode start")
    func refusalIsBadRequest() throws {
        // A seed on the pipelined engine (decode start) and a zero-size image (preflight) both reach the
        // handler's catch as `requestRefused`.
        for reason in ["seeded generation is not supported", "encodeImage: source image has zero width or height"] {
            #expect(try chatErrorResponse(InferenceRuntimeError.requestRefused(reason)).status == .badRequest)
        }
        #expect(try chatErrorResponse(ServerError.badRequest("max_tokens must be positive")).status == .badRequest)
        // A strategy that cannot honor a client's decoder option (return_token_ids) refuses it.
        let option = InferenceRuntimeError.unsupportedDecoderOption("ConstrainedGenerator cannot record token IDs")
        #expect(try chatErrorResponse(option).status == .badRequest)
    }

    @Test("Internal and configuration faults stay 500")
    func faultsAreInternalServerError() throws {
        let faults: [any Error] = [
            InferenceRuntimeError.invalidArgument("The bnns sampler backend is unsupported"),
            InferenceRuntimeError.invalidState("return_token_ids: the decoding strategy recorded no token IDs"),
            ServerError.queueFull(depth: 1),
        ]
        for error in faults {
            #expect(try chatErrorResponse(error).status == .internalServerError)
        }
    }

    @Test("A full batch scheduler is a 429")
    func queueFullIsTooManyRequests() throws {
        #expect(try chatErrorResponse(InferenceRuntimeError.queueFull(depth: 2)).status == .tooManyRequests)
    }

    /// The `error` object of `body` as JSON.
    private func detail(_ body: ErrorResponse) throws -> [String: Any] {
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(body)) as? [String: Any]
        return try #require(obj?["error"] as? [String: Any])
    }

    private struct DecodeFailure: LocalizedError {
        var errorDescription: String? { "decode step failed" }
    }

    @Test("A prompt that leaves no room to generate is a 400 with code context_length_exceeded")
    func contextLengthExceeded() throws {
        let error = ServerError.contextLengthExceeded(promptTokens: 9, maxContextLength: 8)
        #expect(try chatErrorResponse(error).status == .badRequest)
        let body = try detail(chatErrorBody(error))
        #expect(body["code"] as? String == "context_length_exceeded")
        #expect(body["type"] as? String == "invalid_request_error")
        #expect((body["message"] as? String)?.hasPrefix("This model's maximum context length is 8 tokens.") == true)
    }

    @Test("An error's message is its description, in the response and in a stream's error frame")
    func messagesAreDescriptions() throws {
        #expect(try detail(chatErrorBody(DecodeFailure()))["message"] as? String == "decode step failed")
        let frame = streamErrorFrame(ServerError.contextLengthExceeded(promptTokens: 9, maxContextLength: 8))
        let json = frame.dropFirst("data: ".count).dropLast(2)
        let obj = try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let error = try #require(obj["error"] as? [String: Any])
        #expect(error["code"] as? String == "context_length_exceeded")
        #expect((error["message"] as? String)?.contains("maximum context length is 8 tokens") == true)
    }
}
