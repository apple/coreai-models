// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// Tokenizer that returns `unknownTokenId` for absent tokens, reproducing the
/// swift-transformers behaviour on GPT-2-lineage models (SmolLM2, etc.).
private struct UnkFallbackTokenizer: Tokenizer {
    let knownTokens: [String: Int]
    let reverseMap: [Int: String]

    init(tokens: [String: Int]) {
        self.knownTokens = tokens
        self.reverseMap = Dictionary(uniqueKeysWithValues: tokens.map { ($0.value, $0.key) })
    }

    var bosToken: String? { nil }
    var bosTokenId: Int? { nil }
    var eosToken: String? { "<|endoftext|>" }
    var eosTokenId: Int? { knownTokens["<|endoftext|>"] }
    var unknownToken: String? { "<|endoftext|>" }
    var unknownTokenId: Int? { knownTokens["<|endoftext|>"] }

    func convertTokenToId(_ token: String) -> Int? {
        knownTokens[token] ?? unknownTokenId
    }

    func convertIdToToken(_ id: Int) -> String? {
        reverseMap[id]
    }

    func encode(text: String) -> [Int] { [] }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokens: [Int]) -> String { "" }
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { "" }
    func tokenize(text: String) -> [String] { [] }
    func convertTokensToIds(_ tokens: [String]) -> [Int?] { tokens.map { convertTokenToId($0) } }
    func convertIdsToTokens(_ ids: [Int]) -> [String?] { ids.map { convertIdToToken($0) } }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws
        -> [Int]
    { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(messages: [[String: String]]) throws -> [Int] { [] }
}

@Suite("Marker probe: unk-token round-trip guard")
struct VocabProbeTests {
    @Test("unk-only tokenizer: probes fall back, no false capabilities")
    func unkOnlyTokenizerRejects() {
        let tok = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0])

        // convertTokenToId returns 0 (unk) for everything — vocabContains must reject
        #expect(tok.convertTokenToId("<|eom|>") == 0)
        #expect(!tok.vocabContains("<|eom|>"))

        let format = detectThinkingFormat(using: tok)
        guard case .tagPair(let open, _) = format else {
            Issue.record("Expected tagPair fallback, got agentic")
            return
        }
        #expect(open == "<think>")
        #expect(detectToolCallFormat(using: tok) == nil)
    }

    @Test("genuine tokens: agentic and tool markers detected")
    func genuineTokensDetected() {
        let tok = UnkFallbackTokenizer(tokens: [
            "<|endoftext|>": 0, "<|eom|>": 1, "<|eot|>": 2, "<|message|>": 3,
            "<tool_call>": 4, "</tool_call>": 5,
        ])

        let format = detectThinkingFormat(using: tok)
        guard case .agentic = format else {
            Issue.record("Expected agentic format")
            return
        }
        #expect(detectToolCallFormat(using: tok)?.openMarker == "<tool_call>")
    }
}

@Suite("Thinking format probe: Gemma channel markers")
struct ThinkingFormatProbeTests {
    private static let channel = ["<|channel>": 1, "<channel|>": 2]

    /// Whether the probe found no markers and gave its `<think>` fallback.
    private static func isFallback(_ format: ThinkTagParser.Format) -> Bool {
        guard case .tagPair(let open, let close) = format else { return false }
        return open == "<think>" && close == "</think>"
    }

    @Test("Gemma's channel markers give the channel format, with the open marker's thought label")
    func channelMarkersDetected() {
        let tok = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0].merging(Self.channel) { $1 })
        guard case .tagPair(let open, let close) = detectThinkingFormat(using: tok) else {
            Issue.record("Expected the channel tag pair")
            return
        }
        #expect(open == "<|channel>thought")
        #expect(close == "<channel|>")
    }

    @Test("Harmony's <|channel|> is a different token and gives the <think> fallback")
    func harmonyChannelNotDetected() {
        let tok = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0, "<|channel|>": 1])
        #expect(Self.isFallback(detectThinkingFormat(using: tok)))
    }

    @Test("Both channel markers are needed; one alone gives the <think> fallback")
    func oneChannelMarkerNotEnough() {
        let open = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0, "<|channel>": 1])
        let close = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0, "<channel|>": 1])
        #expect(Self.isFallback(detectThinkingFormat(using: open)))
        #expect(Self.isFallback(detectThinkingFormat(using: close)))
    }

    @Test("<think> still wins over the channel markers")
    func thinkTagsWinOverChannel() {
        let tok = UnkFallbackTokenizer(
            tokens: ["<|endoftext|>": 0, "<think>": 3, "</think>": 4].merging(Self.channel) {
                $1
            })
        guard case .tagPair(let open, _) = detectThinkingFormat(using: tok) else {
            Issue.record("Expected a tag pair")
            return
        }
        #expect(open == "<think>")
    }

    @Test("Agentic tokens still win over the channel markers")
    func agenticWinsOverChannel() {
        let tok = UnkFallbackTokenizer(
            tokens: ["<|endoftext|>": 0, "<|eom|>": 3, "<|eot|>": 4, "<|message|>": 5].merging(Self.channel) { $1 })
        guard case .agentic = detectThinkingFormat(using: tok) else {
            Issue.record("Expected agentic format")
            return
        }
    }

    @Test("supportsReasoning is true for the channel fixture, and false with no markers")
    func libraryCapability() {
        let channel = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0].merging(Self.channel) { $1 })
        #expect(CoreAILanguageModel.reasoningSupported(detectThinkingFormat(using: channel), tokenizer: channel))
        let plain = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0])
        #expect(!CoreAILanguageModel.reasoningSupported(detectThinkingFormat(using: plain), tokenizer: plain))
    }

    @Test("supportsReasoning follows the passed format's open marker, so <think> without </think> reasons")
    func libraryCapabilityOpenMarkerOnly() {
        let think = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0, "<think>": 1])
        #expect(CoreAILanguageModel.reasoningSupported(detectThinkingFormat(using: think), tokenizer: think))
        #expect(
            !CoreAILanguageModel.reasoningSupported(
                .tagPair(open: "<|reasoning_start|>", close: "<|reasoning_end|>"), tokenizer: think))
    }

    @Test("An unk-only tokenizer gets the <think> fallback, which does not count as reasoning")
    func unkOnlyHasNoFormat() {
        let tok = UnkFallbackTokenizer(tokens: ["<|endoftext|>": 0])
        let format = detectThinkingFormat(using: tok)
        #expect(Self.isFallback(format))
        #expect(!CoreAILanguageModel.reasoningSupported(format, tokenizer: tok))
    }
}

@Suite("agenticEndOfTurnTokenId")
struct AgenticEndOfTurnTokenIdTests {
    @Test("agentic format with present eot returns its id")
    func agenticReturnsId() {
        let tok = MockTokenizer(vocab: ["<|eot|>": 7, "<|eom|>": 8, "<|message|>": 9])
        let format = ThinkTagParser.Format.agentic(
            selfMarker: "to=self<|message|>",
            userMarker: "to=user<|message|>",
            endOfMessage: "<|eom|>",
            endOfTurn: "<|eot|>"
        )
        #expect(agenticEndOfTurnTokenId(thinkingFormat: format, tokenizer: tok) == 7)
    }

    @Test("non-agentic format returns nil")
    func nonAgenticReturnsNil() {
        let tok = MockTokenizer(vocab: ["<think>": 1, "</think>": 2])
        let format = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
        #expect(agenticEndOfTurnTokenId(thinkingFormat: format, tokenizer: tok) == nil)
    }

    @Test("agentic format with absent eot returns nil")
    func absentEotReturnsNil() {
        let tok = MockTokenizer(vocab: ["<|eom|>": 8, "<|message|>": 9])
        let format = ThinkTagParser.Format.agentic(
            selfMarker: "to=self<|message|>",
            userMarker: "to=user<|message|>",
            endOfMessage: "<|eom|>",
            endOfTurn: "<|eot|>"
        )
        #expect(agenticEndOfTurnTokenId(thinkingFormat: format, tokenizer: tok) == nil)
    }
}
