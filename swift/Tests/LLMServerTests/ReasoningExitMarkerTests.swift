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

/// A request that offers tools ends reasoning at its tool call format's open marker as well as the
/// close; one that offers none keeps a `<tool_call>` in its reasoning as reasoning.
@Suite("llm-server — Reasoning exit markers")
struct ReasoningExitMarkerTests {
    static func state() async throws -> ServerState {
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: ImageInputTests.textTemplate, additionalSpecialTokens: ["<tool_call>", "</tool_call>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        return ServerState(
            engine: StubImageEngine(acceptsMultimodalInput: false),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
    }

    static func request(tools: String?) throws -> ChatCompletionRequest {
        let extra = tools.map { #","tools":\#($0)"# } ?? ""
        return try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"Run it."}],"max_tokens":4\#(extra)}"#.utf8))
    }

    @Test("Only a request that offers tools ends reasoning at the tool call marker")
    func markersFollowTheRequestsTools() async throws {
        let state = try await Self.state()
        let bash = #"[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]"#
        #expect(
            state.reasoningExitMarkers(for: try Self.request(tools: bash))
                == [ThinkTagParser.ExitMarker(open: "<tool_call>", close: "</tool_call>")])
        #expect(state.reasoningExitMarkers(for: try Self.request(tools: nil)).isEmpty)
        #expect(state.reasoningExitMarkers(for: try Self.request(tools: "[]")).isEmpty)
    }
}
