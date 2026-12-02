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

/// An engine that generates `script`, whatever it is asked.
final class ScriptedEngine: InferenceEngine, @unchecked Sendable {
    struct Config: Codable, InferenceConfiguration {
        var maxContextLength: Int
    }

    struct Output: InferenceOutputSequence {
        typealias Element = InferenceOutput
        typealias Failure = any Error
        let tokens: [Int32]

        var stopReason: StopReason? { .eos }
        func setStopReason(_ reason: StopReason) {}

        struct Iterator: AsyncIteratorProtocol {
            var remaining: ArraySlice<Int32>
            mutating func next() async throws -> InferenceOutput? {
                remaining.popFirst().map { InferenceOutput(tokenId: $0) }
            }
        }
        func makeAsyncIterator() -> Iterator { Iterator(remaining: tokens[...]) }
    }

    let config = Config(maxContextLength: 4096)
    var script: [Int32] = []

    func generate(
        with input: [TokenId], samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions
    ) async throws -> Output { Output(tokens: script) }

    func reset(to tokenIndex: Int) async throws {}
}

/// A request that offers tools ends reasoning at its tool call format's open marker as well as the
/// close, so a call written before `</think>` comes back as a tool call, streaming or not.
@Suite("llm-server — A tool call before the close of the reasoning")
struct ReasoningExitMarkerTests {
    /// What a reasoning model writes: its call comes before any `</think>`.
    static let reply = """
        <think>The binary is built, so run it.
        <tool_call>
        {"name": "bash", "arguments": {"command": "/tmp/even_odd"}}
        </tool_call>
        """

    static let bash = #"[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]"#

    static func state(engine: any InferenceEngine = ScriptedEngine()) async throws -> ServerState {
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: ImageInputTests.textTemplate,
            additionalSpecialTokens: ["<think>", "</think>", "<tool_call>", "</tool_call>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 256, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        return ServerState(
            engine: engine, tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
    }

    static func request(tools: String?, stream: Bool = false) throws -> ChatCompletionRequest {
        let extra = (tools.map { #","tools":\#($0)"# } ?? "") + (stream ? #","stream":true"# : "")
        return try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"Run it."}],"max_tokens":256\#(extra)}"#.utf8))
    }

    /// A state whose engine writes `reply`.
    static func scripted() async throws -> ServerState {
        let engine = ScriptedEngine()
        let state = try await Self.state(engine: engine)
        engine.script = state.tokenizer.encode(text: Self.reply, addSpecialTokens: false).map(Int32.init)
        return state
    }

    @Test("Only a request that offers tools ends reasoning at the tool call marker")
    func markersFollowTheRequestsTools() async throws {
        let state = try await Self.state()
        let toolCall = ThinkTagParser.ExitMarker(open: "<tool_call>", close: "</tool_call>")
        #expect(state.reasoningExitMarkers(for: try Self.request(tools: Self.bash)) == [toolCall])
        #expect(state.reasoningExitMarkers(for: try Self.request(tools: nil)).isEmpty)
        // The markers go with the parsing, which a request with an empty list still gets.
        for tools in [Self.bash, "[]", nil] {
            let request = try Self.request(tools: tools)
            #expect(state.parsesToolCalls(for: request) == !state.reasoningExitMarkers(for: request).isEmpty)
            #expect((state.makeToolCallParser(for: request) != nil) == state.parsesToolCalls(for: request))
        }
    }

    @Test("The exit markers are the tool call format's, and only when tools are offered")
    func exitMarkersForToolCalls() {
        let detection = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)
        #expect(
            ThinkTagParser.ExitMarker.forToolCalls(detection, offered: true)
                == [.init(open: "<tool_call>", close: "</tool_call>")])
        #expect(ThinkTagParser.ExitMarker.forToolCalls(detection, offered: false).isEmpty)
        #expect(ThinkTagParser.ExitMarker.forToolCalls(nil, offered: true).isEmpty)
    }

    @Test("A call before the close comes back as a tool call, not as reasoning")
    func nonStreaming() async throws {
        let state = try await Self.scripted()
        let outcome = try await runChatCompletion(chatRequest: try Self.request(tools: Self.bash), state: state)
        let choice = try #require(outcome.response.choices.first)
        #expect(choice.message.toolCalls?.map(\.function.name) == ["bash"])
        #expect(choice.finishReason == "tool_calls")
        #expect(choice.message.reasoningContent?.contains("<tool_call>") != true)
        #expect(choice.message.reasoningContent?.contains("The binary is built") == true)
    }

    @Test("Streamed, the call arrives as a tool call delta, and no reasoning delta holds it")
    func streaming() async throws {
        let state = try await Self.scripted()
        let request = try Self.request(tools: Self.bash, stream: true)
        let prepared = try await prepareStreaming(chatRequest: request, state: state)
        // The text the engine's tokens decode to, a token at a time.
        let results = state.tokenizer.encode(text: Self.reply, addSpecialTokens: false).map {
            GenerationResult(text: state.tokenizer.decode(tokens: [$0]), tokenId: Int32($0), rawLogits: nil)
        }
        let stream = AsyncThrowingStream<GenerationResult, Error> { continuation in
            for result in results { continuation.yield(result) }
            continuation.finish()
        }
        var deltas: [ChatCompletionChunk.Delta] = []
        _ = try await runStreamingLoop(
            started: StartedDecode(tokens: stream, start: SuspendingClock().now), prepared: prepared,
            chatRequest: request, state: state
        ) { deltas.append($0) }
        let calls = deltas.compactMap(\.toolCalls).flatMap { $0 }
        #expect(calls.compactMap(\.function?.name) == ["bash"])
        let reasoning = deltas.compactMap(\.reasoningContent).joined()
        #expect(!reasoning.contains("<tool_call>") && reasoning.contains("The binary is built"))
    }
}
