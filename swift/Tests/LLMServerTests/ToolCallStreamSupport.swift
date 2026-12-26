// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import TestUtilities
import Tokenizers

@testable import llm_server

/// A server over a stub engine whose tokenizer has `<tool_call>` and `</tool_call>` as special tokens, logging
/// tool call blocks to `toolCallBlockLog`.
func makeState(toolCallBlockLog: (@Sendable (String) -> Void)? = nil) async throws -> ServerState {
    let directory = try ByteLevelTokenizerFixture.directory(
        chatTemplate: ImageInputTests.textTemplate, additionalSpecialTokens: ["<tool_call>", "</tool_call>"])
    defer { try? FileManager.default.removeItem(at: directory) }
    var config = ServerConfig(
        modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
        defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
        vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
    config.toolCallBlockLog = toolCallBlockLog
    return ServerState(
        engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
}

func preparedStream(mode: ToolCallMode) -> PreparedStream {
    PreparedStream(
        requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
        input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
        decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
        requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: false,
        toolCallMode: mode, outputSchema: mode.forcedSchema)
}

/// Runs the streaming loop over `pieces`, which end on `stop`, and returns the deltas it emitted and its outcome.
func streamDeltas(
    _ pieces: [String], mode: ToolCallMode, request: ChatCompletionRequest, stop: StopReason = .eos,
    state: ServerState
) async throws -> ([ChatCompletionChunk.Delta], StreamingOutcome) {
    var deltas: [ChatCompletionChunk.Delta] = []
    let outcome = try await runStreamingLoop(
        started: StartedDecode(tokens: ScriptedStream(pieces: pieces, stop: stop), start: SuspendingClock().now),
        prepared: preparedStream(mode: mode), chatRequest: request, state: state,
        emit: { deltas.append($0) })
    return (deltas, outcome)
}
