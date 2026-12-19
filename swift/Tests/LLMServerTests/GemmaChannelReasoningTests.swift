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

/// Gemma 4 writes its reasoning as a channel block, `<|channel>thought` ... `<channel|>`. The server
/// finds the block from the vocabulary, so the reasoning comes back as `reasoning_content`, and no
/// marker reaches `content`, streamed or not.
@Suite("llm-server — Gemma 4 channel reasoning")
struct GemmaChannelReasoningTests {
    /// A trimmed Gemma 4 generation prompt. Thinking on writes `<|think|>` first. After a tool response
    /// it ends the prompt with the open marker and its `thought` label; a user turn ends it with
    /// `<|turn>model`, and thinking off writes no block.
    static let template = [
        "{%- if enable_thinking %}<|think|>\n{% endif -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'tool' -%}<|tool_response>{{ m.content }}<tool_response|>",
        "{%- else -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endif -%}",
        "{%- if loop.last and add_generation_prompt -%}",
        "{%- if m.role == 'tool' and enable_thinking %}<|channel>thought\n{% else %}<|turn>model\n{% endif -%}",
        "{%- endif -%}",
        "{%- endfor -%}",
    ].joined()

    /// Gemma's markers. `thought` is one token in Gemma's vocabulary; the byte-level fixture would
    /// split it into seven, which the prompt tail's eight-token window cannot hold.
    static let specialTokens = [
        "<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|think|>", "<|tool_response>", "<tool_response|>",
        "thought",
    ]

    private static func state(engine: any InferenceEngine = ScriptedEngine()) async throws -> ServerState {
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: specialTokens)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 256, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        return ServerState(
            engine: engine, tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
    }

    /// A request with `messages` (JSON array contents) and an optional `reasoning_effort`.
    private static func request(messages: String, effort: String? = nil, stream: Bool = false) throws
        -> ChatCompletionRequest
    {
        let extra = (effort.map { #","reasoning_effort":"\#($0)""# } ?? "") + (stream ? #","stream":true"# : "")
        return try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"messages":[\#(messages)]\#(extra)}"#.utf8))
    }

    private static let user = #"{"role":"user","content":"Run it."}"#
    private static let toolTurn = #"""
        {"role":"user","content":"Run it."},
        {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"run","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"ok"}
        """#

    @Test("The vocabulary gives the channel format, with the thought label on the open marker")
    func detection() async throws {
        let state = try await Self.state()
        guard case .tagPair(let open, let close) = state.thinkingFormat else {
            Issue.record("Expected the channel tag pair, got \(state.thinkingFormat)")
            return
        }
        #expect(open == "<|channel>thought")
        #expect(close == "<channel|>")
    }

    @Test("The prompt opens a block only after a tool response, with thinking on")
    func promptOpensReasoning() async throws {
        let state = try await Self.state()
        func opens(_ messages: String, effort: String) async throws -> Bool {
            try await prepareStreaming(
                chatRequest: try Self.request(messages: messages, effort: effort), state: state, streaming: false
            ).promptOpensReasoning
        }
        let afterToolWithThinking = try await opens(Self.toolTurn, effort: "high")
        let userWithThinking = try await opens(Self.user, effort: "high")
        let afterToolWithoutThinking = try await opens(Self.toolTurn, effort: "none")
        #expect(afterToolWithThinking)
        #expect(!userWithThinking)
        #expect(!afterToolWithoutThinking)
    }

    @Test("A block the prompt opened is reasoning until its close")
    func chatReplyAfterToolResponse() {
        let format = ThinkTagParser.Format.tagPair(open: "<|channel>thought", close: "<channel|>")
        let reply = chatReply(
            text: "plan<channel|>Answer", finishReason: "stop", raw: false, toolCallMode: .noTools,
            thinkingFormat: format, promptOpensReasoning: true, toolCallParser: nil)
        #expect(reply.reasoningContent == "plan")
        #expect(reply.content == "Answer")
    }

    @Test("A non-streamed reply's block is reasoning_content, and content holds no marker")
    func nonStreamed() async throws {
        let engine = ScriptedEngine()
        let state = try await Self.state(engine: engine)
        engine.script = state.tokenizer.encode(
            text: "<|channel>thought\nplan<channel|>Answer", addSpecialTokens: false
        ).map(Int32.init)
        let outcome = try await runChatCompletion(
            chatRequest: try Self.request(messages: Self.user), state: state)
        let message = try #require(outcome.response.choices.first).message
        #expect(message.reasoningContent == "plan")
        #expect(message.content == "Answer")
    }

    @Test("Streamed, the block arrives as reasoning_content deltas and the answer as content")
    func streamed() async throws {
        let state = try await Self.state()
        let request = try Self.request(messages: Self.user, stream: true)
        let prepared = try await prepareStreaming(chatRequest: request, state: state)
        // The reply's tokens, one at a time, as the engine yields them.
        let results = state.tokenizer.encode(text: "<|channel>thought\nplan<channel|>Answer", addSpecialTokens: false)
            .map { GenerationResult(text: state.tokenizer.decode(tokens: [$0]), tokenId: Int32($0), rawLogits: nil) }
        let stream = AsyncThrowingStream<GenerationResult, Error> { continuation in
            for result in results { continuation.yield(result) }
            continuation.finish()
        }
        var deltas: [ChatCompletionChunk.Delta] = []
        _ = try await runStreamingLoop(
            started: StartedDecode(tokens: stream, start: SuspendingClock().now), prepared: prepared,
            chatRequest: request, state: state
        ) { deltas.append($0) }
        #expect(deltas.compactMap(\.reasoningContent).joined() == "plan")
        #expect(deltas.compactMap(\.content).joined() == "Answer")
        // The thought's deltas carry no content.
        #expect(deltas.filter { $0.reasoningContent?.contains("plan") == true }.allSatisfy { $0.content == nil })
    }
}
