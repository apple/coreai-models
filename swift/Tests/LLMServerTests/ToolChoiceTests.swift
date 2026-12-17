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

/// A finished stream of `pieces`, one result per piece, that ended on end-of-sequence.
private struct ScriptedStream: AsyncSequence, DecodeOutcomeReporting {
    typealias Element = GenerationResult
    typealias Failure = Error
    let pieces: [String]

    var stopReason: StopReason? { .eos }
    var tokensGenerated: Int { pieces.count + 1 }
    func generatedTokenIds(from start: Int) -> [Int32]? { nil }

    struct AsyncIterator: AsyncIteratorProtocol {
        let pieces: [String]
        var index = 0
        mutating func next() async throws -> GenerationResult? {
            guard index < pieces.count else { return nil }
            defer { index += 1 }
            return GenerationResult(text: pieces[index], tokenId: 1, rawLogits: nil)
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(pieces: pieces) }
}

private let weatherTool =
    #"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#
private let timeTool =
    #"{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"]}}}"#

private let thinking = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")

/// A request with one user message and `extra` fields (each prefixed with a comma).
private func request(_ extra: String) throws -> ChatCompletionRequest {
    try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":16\#(extra)}"#.utf8))
}

private func tools(_ list: String...) -> String {
    #","tools":["# + list.joined(separator: ",") + "]"
}

private func makeState() async throws -> ServerState {
    let directory = try ByteLevelTokenizerFixture.directory(
        chatTemplate: ImageInputTests.textTemplate, additionalSpecialTokens: ["<tool_call>", "</tool_call>"])
    defer { try? FileManager.default.removeItem(at: directory) }
    let config = ServerConfig(
        modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
        defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
        vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
    return ServerState(
        engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
}

private func preparedStream(mode: ToolCallMode) -> PreparedStream {
    PreparedStream(
        requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
        input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
        decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
        requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: false,
        toolCallMode: mode, outputSchema: mode.forcedSchema)
}

/// Runs the streaming loop over `pieces` and returns the deltas it emitted and its outcome.
private func streamDeltas(
    _ pieces: [String], mode: ToolCallMode, request: ChatCompletionRequest, state: ServerState
) async throws -> ([ChatCompletionChunk.Delta], StreamingOutcome) {
    var deltas: [ChatCompletionChunk.Delta] = []
    let outcome = try await runStreamingLoop(
        started: StartedDecode(tokens: ScriptedStream(pieces: pieces), start: SuspendingClock().now),
        prepared: preparedStream(mode: mode), chatRequest: request, state: state,
        emit: { deltas.append($0) })
    return (deltas, outcome)
}

/// The message of the `ServerError.badRequest` that `body` throws, or nil when it does not throw one.
private func refusal<T>(_ body: () throws -> T) -> String? {
    do {
        _ = try body()
        return nil
    } catch ServerError.badRequest(let message) {
        return message
    } catch {
        return "not a badRequest: \(error)"
    }
}

@Suite("tool_choice through the server")
struct ToolChoiceTests {
    @Test("The forced schemas compile, and constrain a reply to one call, $defs included")
    func schemasConstrain() throws {
        let vocabulary = (32...126).map { String(UnicodeScalar(UInt8($0))) }
        func accepts(_ extra: String, _ reply: String, tools list: String...) throws -> Bool {
            let mode = try request(#","tools":["# + list.joined(separator: ",") + "]" + extra).toolCallMode()
            let schema = try #require(mode.forcedSchema)
            var session = try ConstrainedGenerationSession(jsonSchema: schema, vocabulary: vocabulary, vocabType: .raw)
            for character in reply {
                guard session.acceptToken(Int32(character.asciiValue!) - 32) else { return false }
            }
            return true
        }
        let named = #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        let one = #","tool_choice":"required","parallel_tool_calls":false"#
        let call = #"{"name": "get_weather", "arguments": {"city": "Paris"}}"#
        #expect(try accepts(named, call, tools: weatherTool, timeTool))
        #expect(try accepts(one, call, tools: weatherTool, timeTool))
        #expect(try accepts(#","tool_choice":"required""#, "[" + call + "]", tools: weatherTool, timeTool))
        // The named function is get_weather: a get_time reply is rejected before its end.
        #expect(
            try !accepts(
                named, #"{"name": "get_time", "arguments": {"timezone": "UTC"}}"#, tools: weatherTool, timeTool))

        // A tool whose parameters refer to their own $defs compiles and constrains in every form.
        let cityTool =
            ##"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"$ref":"#/$defs/City"}},"required":["city"],"$defs":{"City":{"type":"string"}}}}}"##
        #expect(try accepts(named, call, tools: timeTool, cityTool))
        #expect(try accepts(#","tool_choice":"required""#, "[" + call + "]", tools: timeTool, cityTool))
        #expect(try !accepts(named, #"{"name": "get_weather", "arguments": {"city": 1}}"#, tools: timeTool, cityTool))

        // required is an array of calls, and parallel_tool_calls false one bare call.
        #expect(try !accepts(#","tool_choice":"required""#, call, tools: weatherTool, timeTool))
        #expect(try !accepts(one, "[" + call + "]", tools: weatherTool, timeTool))

        // A recursive schema (`$ref: "#"`) and a draft-07 `definitions` one compile and constrain too.
        let treeTool =
            ##"{"type":"function","function":{"name":"tree","parameters":{"type":"object","properties":{"name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#"}}},"required":["name","children"]}}}"##
        let tree = #","tool_choice":{"type":"function","function":{"name":"tree"}}"#
        // Keys in the parameters' sorted order (a known limit: they are re-encoded sorted).
        let nested = #"{"name": "tree", "arguments": {"children": [{"children": [], "name": "b"}], "name": "a"}}"#
        #expect(try accepts(tree, nested, tools: treeTool))
        #expect(
            try !accepts(
                tree, #"{"name": "tree", "arguments": {"children": [{"children": [], "name": 1"#, tools: treeTool)
        )
        let draft7Tool =
            ##"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"$ref":"#/definitions/City"}},"definitions":{"City":{"type":"string"}}}}}"##
        #expect(try accepts(named, call, tools: draft7Tool))
    }

    @Test("chatReply: forced JSON becomes calls, cut-off JSON stays content")
    func forcedReply() async throws {
        let state = try await makeState()
        func reply(_ text: String, finish: String, mode: ToolCallMode) -> ChatReply {
            chatReply(
                text: text, finishReason: finish, raw: false, toolCallMode: mode, thinkingFormat: thinking,
                promptOpensReasoning: false, toolCallParser: state.makeToolCallParser(in: mode))
        }
        let forced = ToolCallMode.forced(schema: "{}")
        let complete = reply(#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#, finish: "stop", mode: forced)
        #expect(complete.toolCalls?.count == 1)
        #expect(complete.content == nil)
        #expect(complete.finishReason == "tool_calls")

        let cut = reply(#"{"name":"get_weather","argu"#, finish: "length", mode: forced)
        #expect(cut.toolCalls == nil)
        #expect(cut.content == #"{"name":"get_weather","argu"#)
        #expect(cut.finishReason == "length")
    }

    @Test("chatReply: parsing follows the mode, and parallel_tool_calls false keeps the first call")
    func modesAndParallel() async throws {
        let state = try await makeState()
        let block = #"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#
        let two = block + " " + block
        func reply(_ text: String, mode: ToolCallMode, raw: Bool = false) -> ChatReply {
            chatReply(
                text: text, finishReason: "stop", raw: raw, toolCallMode: mode, thinkingFormat: thinking,
                promptOpensReasoning: false, toolCallParser: state.makeToolCallParser(in: mode))
        }
        let disabled = reply(block, mode: .disabled)
        #expect(disabled.toolCalls == nil)
        #expect(disabled.content == block)
        #expect(disabled.finishReason == "stop")

        #expect(reply(two, mode: .auto(parallel: false)).toolCalls?.count == 1)
        #expect(reply(two, mode: .auto(parallel: true)).toolCalls?.count == 2)
        #expect(reply(block, mode: .noTools).toolCalls == nil)
        #expect(reply(block, mode: .auto(parallel: true), raw: true).content == block)
    }

    @Test("A forced call's schema constrains the reply, ahead of response_format; free modes have none")
    func replySchemas() throws {
        func schema(_ extra: String) throws -> String? {
            let req = try request(extra)
            return replySchema(req, toolCallMode: try req.toolCallMode())
        }
        let jsonSchema =
            #","response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object"}}}"#
        let forced = try request(tools(weatherTool) + #","tool_choice":"required""#).toolCallMode().forcedSchema
        #expect(try schema(tools(weatherTool) + #","tool_choice":"required""#) == forced)
        #expect(try schema(tools(weatherTool) + #","tool_choice":"required""# + jsonSchema) == forced)
        #expect(try schema(jsonSchema) == #"{"type":"object"}"#)
        #expect(try schema(tools(weatherTool)) == nil)
        #expect(try schema(tools(weatherTool) + #","tool_choice":"none""#) == nil)
    }

    @Test("Streamed forced JSON emits no content and one tool-call delta per call")
    func streamedForced() async throws {
        let state = try await makeState()
        let req = try request(tools(weatherTool) + #","tool_choice":"required""#)
        let (deltas, outcome) = try await streamDeltas(
            [#"{"name":"get_"#, #"weather","arguments":{"city":"Paris"}}"#],
            mode: .forced(schema: "{}"), request: req, state: state)

        #expect(deltas.allSatisfy { ($0.content ?? "").isEmpty })
        let calls = deltas.flatMap { $0.toolCalls ?? [] }
        #expect(calls.count == 1)
        #expect(calls.first?.index == 0)
        #expect(calls.first?.function?.name == "get_weather")
        #expect(calls.first?.function?.arguments == #"{"city":"Paris"}"#)
        #expect(outcome.finishReason == "tool_calls")

        let (twoDeltas, _) = try await streamDeltas(
            [#"[{"name":"get_weather","arguments":{}},"#, #"{"name":"get_time","arguments":{}}]"#],
            mode: .forced(schema: "{}"), request: req, state: state)
        #expect(twoDeltas.flatMap { $0.toolCalls ?? [] }.map(\.index) == [0, 1])

        // Cut off by max_tokens: not a call, so the text comes back as content.
        let (cutDeltas, _) = try await streamDeltas(
            [#"{"name":"get_weather","argu"#], mode: .forced(schema: "{}"), request: req, state: state)
        #expect(cutDeltas.allSatisfy { $0.toolCalls == nil })
        #expect(cutDeltas.compactMap(\.content).joined() == #"{"name":"get_weather","argu"#)
    }

    @Test("Streamed: tool_choice none emits its markup as content; parallel false emits one call")
    func streamedNoneAndParallel() async throws {
        let state = try await makeState()
        let req = try request(tools(weatherTool))
        let block = #"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#

        let (noneDeltas, noneOutcome) = try await streamDeltas([block], mode: .disabled, request: req, state: state)
        #expect(noneDeltas.allSatisfy { $0.toolCalls == nil })
        #expect(noneDeltas.compactMap(\.content).joined() == block)
        #expect(noneOutcome.finishReason == "stop")

        let (oneDeltas, oneOutcome) = try await streamDeltas(
            [block, " " + block], mode: .auto(parallel: false), request: req, state: state)
        #expect(oneDeltas.flatMap { $0.toolCalls ?? [] }.count == 1)
        #expect(oneOutcome.finishReason == "tool_calls")
    }

    @Test("prepareStreaming bans the marker for none only, and refuses a forced call this engine cannot constrain")
    func preflight() async throws {
        let state = try await makeState()
        let marker = try #require(state.toolCallOpenMarkerTokenId)
        let none = try request(tools(weatherTool) + #","tool_choice":"none""#)
        let prepared = try await prepareStreaming(chatRequest: none, state: state, streaming: false)
        #expect(prepared.toolCallMode == .disabled)
        #expect(prepared.samplingConfig.logitBias?[marker] == -100)
        // Only "none" bans it, and the ban wins over the client's own bias on the marker.
        let auto = try await prepareStreaming(
            chatRequest: try request(tools(weatherTool)), state: state, streaming: false)
        #expect(auto.samplingConfig.logitBias == nil)
        let biased = try request(tools(weatherTool) + #","tool_choice":"none","logit_bias":{"\#(marker)":5}"#)
        let overridden = try await prepareStreaming(chatRequest: biased, state: state, streaming: false)
        #expect(overridden.samplingConfig.logitBias?[marker] == -100)

        let forced = try request(tools(weatherTool) + #","tool_choice":"required""#)
        do {
            _ = try await prepareStreaming(chatRequest: forced, state: state, streaming: false)
            Issue.record("a forced call was accepted on an engine without guided generation")
        } catch ServerError.badRequest(let message) {
            #expect(message.contains("tool_choice") && message.contains("guided generation"))
        }
    }
}
