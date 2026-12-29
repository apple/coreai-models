// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

// MARK: - Streaming against every registry tokenizer family
//
// `StreamingTextDecoder` decodes a short window of recent tokens and streams the Unicode scalars past
// the decode of the window without the new token. That is exact when a token's text depends only on a
// little preceding context and no later token rewrites text already streamed. These tests check that
// assumption on a cut-down copy of each tokenizer family the model registry exports:
//
// | Fixture                           | Cut from     | Decoder                            | Also covers                    |
// | --------------------------------- | ------------ | ---------------------------------- | ------------------------------ |
// | `ByteLevelEmojiTokenizer`         | Qwen3        | ByteLevel                          | NFC, Qwen split regex          |
// | `QwenSplitTokenizer`              | Qwen3        | ByteLevel                          | no added tokens                |
// | `ByteLevelCleanupTokenizer`       | SmolLM3      | ByteLevel                          | `clean_up_tokenization_spaces` |
// | `MetaspaceByteFallbackTokenizer`  | Mistral v0.3 | Replace, ByteFallback, Fuse, Strip | Metaspace pre-tokenizer        |
// | `LlamaStripByteFallbackTokenizer` | Phi-3.5-mini | Replace, ByteFallback, Fuse, Strip | `LlamaTokenizer`, rstrip       |
// | `GraphemeByteFallbackTokenizer`   | Gemma 4      | Replace, ByteFallback, Fuse        |                                |
// | `GemmaAddedWhitespaceTokenizer`   | Gemma 3      | Replace, ByteFallback, Fuse        | whitespace and HTML tokens     |
//
// Each keeps the real normalizer, pre-tokenizer and decoder, the tokenizer_config.json settings, the 256
// byte tokens, the special tokens, and the tokens and merges its texts use, with their original ids. The
// other registry tokenizers share one of these decoders: SmolLM2, OLMo 2, Phi-4-mini and Muse Glimmer are
// byte-level BPE, Mixtral and Phi-3 have the Mistral and Phi-3.5 chain, Gemma 3n and EmbeddingGemma 2 the
// Gemma one.

enum FamilyFixture: String, CaseIterable, Sendable, CustomTestStringConvertible {
    case qwenByteLevel = "ByteLevelEmojiTokenizer"
    case qwenSplit = "QwenSplitTokenizer"
    case smolLM3Cleanup = "ByteLevelCleanupTokenizer"
    case mistralStrip = "MetaspaceByteFallbackTokenizer"
    case phiLlamaStrip = "LlamaStripByteFallbackTokenizer"
    case gemma4 = "GraphemeByteFallbackTokenizer"
    case gemma3AddedWhitespace = "GemmaAddedWhitespaceTokenizer"

    var testDescription: String { rawValue }

    func load() async throws -> any Tokenizer {
        try await AutoTokenizer.from(modelFolder: try #require(TestResources.url(for: rawValue)))
    }

    /// The ids of the fixture's tokenizer.json: model vocabulary, byte tokens and added tokens.
    func vocabulary() throws -> FixtureVocabulary {
        let url = try #require(TestResources.url(for: rawValue)).appending(path: "tokenizer.json")
        let json = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let model = try #require(json["model"] as? [String: Any])
        let vocab = try #require(model["vocab"] as? [String: Int])
        let added = try #require(json["added_tokens"] as? [[String: Any]])
        let addedTokens = added.compactMap { $0["content"] as? String }
        let byteFallback = model["byte_fallback"] as? Bool ?? false
        var byteIds: [Int] = []
        for byte in 0...255 {
            let symbol = byteFallback ? String(format: "<0x%02X>", byte) : String(byteLevelSymbols[byte])
            byteIds.append(try #require(vocab[symbol], "\(rawValue) has no token for byte \(byte)"))
        }
        let addedIds = added.compactMap { $0["id"] as? Int }
        return FixtureVocabulary(
            ids: Array(Set(vocab.values).union(addedIds)).sorted(), byteIds: byteIds, addedIds: addedIds,
            addedTokens: addedTokens)
    }
}

struct FixtureVocabulary {
    let ids: [Int]
    /// The token of each byte value: `<0xHH>` with byte fallback, the byte-level symbol otherwise.
    let byteIds: [Int]
    let addedIds: [Int]
    let addedTokens: [String]

    func bytes(_ values: [UInt8]) -> [Int] { values.map { byteIds[Int($0)] } }
}

/// GPT-2's byte-to-symbol table, which byte-level BPE vocabularies spell bytes with.
private let byteLevelSymbols: [Character] = {
    var bytes = Array(33...126) + Array(161...172) + Array(174...255)
    var symbols = bytes
    var unprintable = 0
    for byte in 0..<256 where !bytes.contains(byte) {
        bytes.append(byte)
        symbols.append(256 + unprintable)
        unprintable += 1
    }
    var table = [Character](repeating: " ", count: 256)
    for (byte, symbol) in zip(bytes, symbols) {
        table[byte] = Character(Unicode.Scalar(symbol)!)
    }
    return table
}()

/// Texts whose decode is not the concatenation of their tokens' decodes.
enum StressText: String, CaseIterable, Sendable, CustomTestStringConvertible {
    case leadingSpaces = " leading space\n after newline\n  two spaces"
    case multipleSpaces = "multiple   spaces    here  ."
    case indentation = "\tindented\n\t\ttwice\n    four spaces\n        eight"
    case cleanupPunctuation = "Hello , world . It 's fine , isn't it ? I don 't know , they 're here !"
    case emojiSequences =
        "emoji \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} family \u{1F3F3}\u{FE0F}\u{200D}\u{1F308} flag \u{1F44D}\u{1F3FD} ok"
    case combiningMarks = "combining e\u{0301} n\u{0303} a\u{0308}\u{0304} done"
    case cjk = "中文没有空格日本語のテキスト한국어"
    case crlf = "line one\r\nline two\r\n\r\nend"
    case replacementCharacter = "replacement \u{FFFD} char \u{FFFD}\u{FFFD} twice"
    case endsInReplacementCharacter = "the end \u{FFFD}"

    var testDescription: String { "\(self)" }
}

/// Token sequences that no encode produces.
enum ByteCase: String, CaseIterable, Sendable, CustomTestStringConvertible {
    case truncatedEmoji
    case strayContinuation
    case invalidBytes
    case truncatedAtEnd
    case emojiAroundSpecialToken
    case specialTokensInText
    case unknownIdsInsideCharacter

    var testDescription: String { rawValue }

    func ids(_ tokenizer: any Tokenizer, _ vocabulary: FixtureVocabulary) -> [Int] {
        func text(_ text: String) -> [Int] { tokenizer.encode(text: text, addSpecialTokens: false) }
        let emoji = Array("\u{1F600}".utf8)
        switch self {
        case .truncatedEmoji:
            return text("a") + vocabulary.bytes(Array(emoji.prefix(2))) + text(" b ") + vocabulary.bytes(emoji)
        case .strayContinuation:
            return text("a") + vocabulary.bytes([0x80, 0x80]) + text(" b\n c")
        case .invalidBytes:
            return text("x ") + vocabulary.bytes([0xFF, 0xC0, 0xFE]) + text(" y ")
                + vocabulary.bytes([0xED, 0xA0, 0x80])
                + text("z")
        case .truncatedAtEnd:
            return text("cut ") + vocabulary.bytes(Array(Array("\u{20AC}".utf8).prefix(2)))
        case .emojiAroundSpecialToken:
            // `QwenSplitTokenizer` has no added tokens; a whole character stands in.
            let special = vocabulary.addedIds.first ?? vocabulary.byteIds[Int(UInt8(ascii: "#"))]
            return text("pre") + vocabulary.bytes(Array(emoji.prefix(3))) + [special] + vocabulary.bytes(emoji)
                + [special] + text(" post")
        case .specialTokensInText:
            // Encode the added tokens' text so the tokenizer splits them out, as it does in a prompt.
            let added = vocabulary.addedTokens.prefix(8).map { "\($0)mid \u{1F44D}\n" }.joined()
            return text("start \(added) end")
        case .unknownIdsInsideCharacter:
            // Ids past the vocabulary (a model's padded embedding rows) decode to nothing. A run of them inside a
            // character holds the window past `maxHeldTokens` while its first bytes are still pending.
            let unknown = vocabulary.ids.max()! + 1_000
            return text("a") + vocabulary.bytes(Array(emoji.prefix(2))) + Array(repeating: unknown, count: 20)
                + vocabulary.bytes(Array(emoji.dropFirst(2))) + text(" b")
        }
    }
}

/// The deltas, the text joined after each one, and what `flush()` returned.
struct StreamedRun {
    var deltas: [String] = []
    var prefixes: [String] = []
    var flushed = ""

    var text: String { deltas.joined() + flushed }

    init(_ ids: [Int], tokenizer: any Tokenizer) {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        var joined = ""
        for id in ids {
            if let delta = decoder.append(Int32(id)) {
                deltas.append(delta)
                joined += delta
            }
            prefixes.append(joined)
        }
        flushed = decoder.flush()
    }
}

/// Checks that the stream joins to the full decode and never emits text that the full decode does not
/// start with, which a later token would have to retract. Compares Unicode scalars.
private func expectStreamsFullDecode(
    _ ids: [Int], tokenizer: any Tokenizer, sourceLocation: SourceLocation = #_sourceLocation
) {
    let run = StreamedRun(ids, tokenizer: tokenizer)
    let full = tokenizer.decode(tokens: ids)
    #expect(
        Array(run.text.unicodeScalars) == Array(full.unicodeScalars),
        "streamed \(run.text.debugDescription), full decode \(full.debugDescription)", sourceLocation: sourceLocation)
    if let step = run.prefixes.firstIndex(where: { !full.unicodeScalars.starts(with: $0.unicodeScalars) }) {
        Issue.record(
            "step \(step) streamed \(run.prefixes[step].debugDescription), not a prefix of \(full.debugDescription)",
            sourceLocation: sourceLocation)
    }
}

/// Forwards to a tokenizer and records the length of every `decode` call.
struct CountingTokenizer: Tokenizer {
    let base: any Tokenizer
    let log = DecodeLog()

    var bosToken: String? { base.bosToken }
    var bosTokenId: Int? { base.bosTokenId }
    var eosToken: String? { base.eosToken }
    var eosTokenId: Int? { base.eosTokenId }
    var unknownToken: String? { base.unknownToken }
    var unknownTokenId: Int? { base.unknownTokenId }
    var hasChatTemplate: Bool { base.hasChatTemplate }

    func tokenize(text: String) -> [String] { base.tokenize(text: text) }
    func encode(text: String) -> [Int] { base.encode(text: text) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] {
        base(text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokens: [Int]) -> String {
        log.record(tokens.count)
        return base.decode(tokens: tokens)
    }
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        log.record(tokens.count)
        return base.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens)
    }
    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertTokensToIds(_ tokens: [String]) -> [Int?] { base.convertTokensToIds(tokens) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    func convertIdsToTokens(_ ids: [Int]) -> [String?] { base.convertIdsToTokens(ids) }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { try base.applyChatTemplate(messages: messages) }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools)
    }
    func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, chatTemplate: chatTemplate)
    }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, chatTemplate: chatTemplate)
    }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt,
            truncation: truncation, maxLength: maxLength, tools: tools)
    }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt,
            truncation: truncation, maxLength: maxLength, tools: tools, additionalContext: additionalContext)
    }
}

/// Seeded token sequences drawn from a fixture's whole vocabulary: any id, special and added tokens,
/// whole and cut-off UTF-8 sequences spelled in byte tokens, invalid bytes, and encoded text.
private func randomSequence(
    seed: UInt64, count: Int, tokenizer: any Tokenizer, vocabulary: FixtureVocabulary
) -> [Int] {
    var state = seed &* 0x9E37_79B9_7F4A_7C15 &+ 1
    func next(_ bound: Int) -> Int {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Int(state >> 33) % bound
    }
    let scalars: [String] = [
        "a", " ", "\n", "\r", "\t", "\u{00E9}", "\u{0301}", "\u{20AC}", "中", "\u{FFFD}", "\u{1F600}", "\u{200D}",
    ]
    let texts = StressText.allCases.map(\.rawValue)
    var ids: [Int] = []
    while ids.count < count {
        switch next(10) {
        case 0..<4:
            ids.append(vocabulary.ids[next(vocabulary.ids.count)])
        case 4, 5:
            let bytes = Array(scalars[next(scalars.count)].utf8)
            ids += vocabulary.bytes(next(5) == 0 ? Array(bytes.prefix(1 + next(bytes.count))) : bytes)
        case 6 where !vocabulary.addedIds.isEmpty:
            ids.append(vocabulary.addedIds[next(vocabulary.addedIds.count)])
        case 7:
            ids += vocabulary.bytes([[0xFF, 0x80, 0xC0, 0xF0, 0xED][next(5)]])
        default:
            let text = texts[next(texts.count)]
            let words = text.split(separator: " ", omittingEmptySubsequences: false)
            let start = next(words.count)
            let piece = words[start..<min(words.count, start + 1 + next(3))].joined(separator: " ")
            ids += tokenizer.encode(text: (next(2) == 0 ? " " : "") + piece, addSpecialTokens: false)
        }
    }
    return ids
}

@Suite("Streaming text decoder on registry tokenizer families")
struct StreamingTokenizerFamilyTests {
    @Test("Stress texts stream the full decode", arguments: FamilyFixture.allCases, StressText.allCases)
    func stressText(_ fixture: FamilyFixture, _ text: StressText) async throws {
        let tokenizer = try await fixture.load()
        let ids = tokenizer.encode(text: text.rawValue, addSpecialTokens: false)
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
        // Mid-reply: the same text after an earlier sentence and a newline.
        expectStreamsFullDecode(
            tokenizer.encode(text: "Earlier.\n" + text.rawValue, addSpecialTokens: false), tokenizer: tokenizer)
    }

    @Test(
        "Byte and special token sequences stream the full decode", arguments: FamilyFixture.allCases, ByteCase.allCases)
    func byteCase(_ fixture: FamilyFixture, _ byteCase: ByteCase) async throws {
        let tokenizer = CountingTokenizer(base: try await fixture.load())
        let ids = byteCase.ids(tokenizer, try fixture.vocabulary())
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
        let lengths = tokenizer.log.lengths.dropLast()  // the reference decode
        #expect((lengths.max() ?? 0) <= StreamingTextDecoder.maxHeldTokens + 1)
    }

    /// Random sequences put tokens next to each other that no encode does: a special token inside a
    /// character, a `▁` token after a byte token, runs of invalid bytes before whole words.
    @Test("Random token sequences stream the full decode, never retracting text", arguments: FamilyFixture.allCases)
    func randomSequences(_ fixture: FamilyFixture) async throws {
        let base = try await fixture.load()
        let vocabulary = try fixture.vocabulary()
        for seed in UInt64(1)...100 {
            let tokenizer = CountingTokenizer(base: base)
            let ids = randomSequence(seed: seed, count: 400, tokenizer: base, vocabulary: vocabulary)
            expectStreamsFullDecode(ids, tokenizer: tokenizer)
            let lengths = tokenizer.log.lengths.dropLast()  // the reference decode
            #expect(lengths.max()! <= StreamingTextDecoder.maxHeldTokens + 1, "seed \(seed)")
            #expect(lengths.reduce(0, +) <= 10 * ids.count, "seed \(seed)")
        }
    }

    @Test("Each step decodes a bounded window of a long reply", arguments: FamilyFixture.allCases)
    func boundedDecodeWork(_ fixture: FamilyFixture) async throws {
        let tokenizer = CountingTokenizer(base: try await fixture.load())
        let text = String(repeating: StressText.allCases.map(\.rawValue).joined(separator: "\n"), count: 10)
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        #expect(ids.count > 1000)
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
        let lengths = tokenizer.log.lengths.dropLast()
        #expect(lengths.max()! <= StreamingTextDecoder.maxHeldTokens + 1)
        #expect(lengths.reduce(0, +) <= 6 * ids.count)
    }

    /// Mistral, Mixtral and Phi-3 end their decoder with `Strip`, which removes one leading space of every
    /// decode, so also of the window's. It strips whole Characters: a lone `▁` decodes to nothing, but
    /// `▁` and a combining mark decode to the space and the mark, one Character.
    @Test(
        "A Strip decoder removes only the reply's leading space",
        arguments: [FamilyFixture.mistralStrip, .phiLlamaStrip])
    func stripDecoder(_ fixture: FamilyFixture) async throws {
        let tokenizer = try await fixture.load()
        let vocabulary = try fixture.vocabulary()
        let space = try #require(tokenizer.convertTokenToId("\u{2581}"))
        let ids =
            [space, space] + vocabulary.bytes([0x61]) + [space] + vocabulary.bytes([0x0A]) + [space, space]
            + vocabulary.bytes([0x63])
        #expect(tokenizer.decode(tokens: ids) == " a \n  c")
        // The first `▁` is the stripped space, the second streams.
        #expect(StreamedRun(ids, tokenizer: tokenizer).prefixes.prefix(2) == ["", " "])
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
    }

    /// The stream once emitted the space before the mark twice: after `▁` alone it kept a window that
    /// decodes to nothing, and the mark then brought the stripped space back.
    @Test(
        "A Strip decoder streams a combining mark after a space once",
        arguments: [FamilyFixture.mistralStrip, .phiLlamaStrip])
    func stripDecoderCombiningMark(_ fixture: FamilyFixture) async throws {
        let tokenizer = try await fixture.load()
        let vocabulary = try fixture.vocabulary()
        let space = try #require(tokenizer.convertTokenToId("\u{2581}"))
        let mark = Array("\u{0301}".utf8)
        let ids = vocabulary.bytes([0x61]) + [space] + vocabulary.bytes(mark) + [space, space] + vocabulary.bytes(mark)
        #expect(Array(tokenizer.decode(tokens: ids).unicodeScalars) == Array("a \u{0301}  \u{0301}".unicodeScalars))
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
        // At the start of a reply, the stripped `▁` and the mark are one Character, which `Strip` keeps.
        expectStreamsFullDecode([space] + vocabulary.bytes(mark) + vocabulary.bytes([0x61]), tokenizer: tokenizer)
    }

    @Test(
        "A Strip decoder keeps the next word's leading space after a run of unknown IDs",
        arguments: [FamilyFixture.mistralStrip, .phiLlamaStrip])
    func stripDecoderAfterUnknownIds(_ fixture: FamilyFixture) async throws {
        let tokenizer = try await fixture.load()
        let vocabulary = try fixture.vocabulary()
        let space = try #require(tokenizer.convertTokenToId("\u{2581}"))
        let unknown = vocabulary.ids.max()! + 1_000
        let ids =
            vocabulary.bytes([0x61])
            + Array(repeating: unknown, count: 12)
            + [space] + vocabulary.bytes([0x74])
            + [space] + vocabulary.bytes([0x73])
        #expect(tokenizer.decode(tokens: ids) == "a t s")
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
    }
}

// MARK: - clean_up_tokenization_spaces
//
// SmolLM3's tokenizer_config.json sets `clean_up_tokenization_spaces`. Its rules (" ." → ".", " 's" →
// "'s", ...) remove a space that a later token decides about: `Ġ'` streams " '" before `s` turns it into
// "'s". swift-transformers 1.4.0 skips the clean-up for BPE models, as transformers does, so the setting
// has no effect on any registry LLM. These tests pin both halves.

@Suite("Streaming and clean_up_tokenization_spaces")
struct StreamingCleanupTests {
    /// The cleanup-sensitive text, encoded as SmolLM3 does: `Ġ'` + `s`, `Ġ.`, `Ġ,`.
    private static let text = StressText.cleanupPunctuation.rawValue

    @Test("swift-transformers does not clean up a BPE decode, so SmolLM3 streams exactly")
    func bpeSkipsCleanup() async throws {
        let tokenizer = try await FamilyFixture.smolLM3Cleanup.load()
        let ids = tokenizer.encode(text: Self.text, addSpecialTokens: false)
        // If this fails, swift-transformers now honors the setting for BPE, and the known issue below
        // applies to SmolLM3.
        #expect(tokenizer.decode(tokens: ids) == Self.text)
        expectStreamsFullDecode(ids, tokenizer: tokenizer)
    }

    @Test("A clean-up decode retracts a streamed space")
    func forcedCleanup() async throws {
        let source = try #require(TestResources.url(for: FamilyFixture.smolLM3Cleanup.rawValue))
        let directory = FileManager.default.temporaryDirectory.appending(path: "StreamingCleanup-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.copyItem(
            at: source.appending(path: "tokenizer.json"), to: directory.appending(path: "tokenizer.json"))
        let configURL = source.appending(path: "tokenizer_config.json")
        var config = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        config["clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"] = true
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appending(path: "tokenizer_config.json"))
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)

        let ids = tokenizer.encode(text: Self.text, addSpecialTokens: false)
        try #require(tokenizer.decode(tokens: ids) == "Hello, world. It's fine, isn't it? I don 't know, they're here!")
        withKnownIssue(
            """
            clean_up_tokenization_spaces is not local: `Ġ'` streams " '", then `s` makes the full decode "'s". \
            No registry LLM is affected: swift-transformers skips the clean-up for BPE.
            """
        ) {
            expectStreamsFullDecode(ids, tokenizer: tokenizer)
        }
    }
}
