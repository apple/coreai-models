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

/// A block the parser cannot read (a Python dict, which strict JSON rejects), and a call it reads.
private let unreadBlock = #"<tool_call>{'name': 'write', 'arguments': {"path": "count_lines.sh"}}</tool_call>"#
private let readCall = #"<tool_call>{"name":"bash","arguments":{"command":"./count_lines.sh"}}</tool_call>"#
private let autoMode = ToolCallMode.auto(parallel: true)
private let thinking = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")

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

private func plainRequest() throws -> ChatCompletionRequest {
    try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":16}"#.utf8))
}

private func preparedStream() -> PreparedStream {
    PreparedStream(
        requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
        input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
        decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
        requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: false,
        toolCallMode: autoMode, outputSchema: nil)
}

/// Runs the streaming loop over `pieces`, which end on `stop`, and returns the deltas it emitted and its outcome.
private func streamDeltas(_ pieces: [String], stop: StopReason = .eos, state: ServerState) async throws -> (
    [ChatCompletionChunk.Delta], StreamingOutcome
) {
    var deltas: [ChatCompletionChunk.Delta] = []
    let outcome = try await runStreamingLoop(
        started: StartedDecode(tokens: ScriptedStream(pieces: pieces, stop: stop), start: SuspendingClock().now),
        prepared: preparedStream(), chatRequest: try plainRequest(), state: state,
        emit: { deltas.append($0) })
    return (deltas, outcome)
}

/// The reply `text` comes to when it is not streamed.
private func wholeReply(_ text: String, finish: String, state: ServerState) -> ChatReply {
    chatReply(
        text: text, finishReason: finish, raw: false, toolCallMode: autoMode, thinkingFormat: thinking,
        promptOpensReasoning: false, toolCallParser: state.makeToolCallParser(in: autoMode))
}

@Suite("llm-server — tool-call blocks the parser cannot read are content")
struct UnparsedToolCallTests {
    @Test("Not streamed: a call next to an unread block comes back, and the block stays in the content")
    func nonStreamedKeepsUnreadBlock() async throws {
        let state = try await makeState()
        let reply = wholeReply(unreadBlock + "\n" + readCall, finish: "stop", state: state)
        #expect(reply.toolCalls?.map(\.function.name) == ["bash"])
        #expect(reply.content == unreadBlock)
        #expect(reply.finishReason == "tool_calls")
        #expect(reply.unparsedToolCallBlocks == 1)
    }

    @Test("Streamed a character at a time: one call, and the same content as not streamed")
    func streamedKeepsUnreadBlock() async throws {
        let state = try await makeState()
        let text = unreadBlock + "\n" + readCall
        let (deltas, outcome) = try await streamDeltas(text.map { String($0) }, state: state)
        let calls = deltas.compactMap(\.toolCalls).flatMap { $0 }
        #expect(calls.compactMap(\.function?.name) == ["bash"])
        let content = deltas.compactMap(\.content).joined().trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(content == unreadBlock)
        #expect(outcome.finishReason == "tool_calls")
    }

    @Test("A reply of only unread blocks is the same content both ways, and keeps stop or length")
    func unreadOnlyReply() async throws {
        let state = try await makeState()
        let replies = [unreadBlock, #"<tool_call>{"name":"bash","arguments":{"command":"ls""#]
        for text in replies {
            for finish in ["stop", "length"] {
                let whole = wholeReply(text, finish: finish, state: state)
                #expect(whole.toolCalls == nil)
                #expect(whole.content == text)
                #expect(whole.finishReason == finish)

                let (deltas, outcome) = try await streamDeltas(
                    text.map { String($0) }, stop: finish == "length" ? .maxTokens : .eos, state: state)
                #expect(deltas.compactMap(\.toolCalls).isEmpty)
                #expect(deltas.compactMap(\.content).joined() == text)
                #expect(outcome.finishReason == finish)
            }
        }
    }

    @Test("A call, then a block cut off by max_tokens: the call is kept and the reply is length")
    func lengthAfterCallKeepsCall() async throws {
        let state = try await makeState()
        let text = readCall + #"<tool_call>{"name":"bash","arguments":{"command":"ls""#
        let (deltas, outcome) = try await streamDeltas(text.map { String($0) }, stop: .maxTokens, state: state)
        let calls = deltas.compactMap(\.toolCalls).flatMap { $0 }
        #expect(calls.compactMap(\.function?.name) == ["bash"])
        #expect(outcome.finishReason == "length")
    }
}
