// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// The deltas `StreamingTextDecoder` returns must concatenate to the decoded text. MockTokenizer
/// emits one token per UTF-8 byte, so every multi-byte character spans several tokens.
@Suite("Streaming text decoder")
struct StreamingTextDecoderTests {
    private let tokenizer = MockTokenizer()

    /// Feeds `text` one byte-token at a time and joins the deltas.
    private func streamed(_ text: String) -> String {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        return tokenizer.encode(text: text).compactMap { decoder.append(Int32($0)) }.joined() + decoder.flush()
    }

    @Test(
        "Deltas concatenate to the decoded text",
        arguments: [
            "plain ascii",
            "a \u{1F600} b",
            "\u{1F600}\u{1F600} twice",
            "caf\u{00E9} au lait",
            "cafe\u{0301} au lait",
            "family \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} ok",
            "\u{0B95}\u{0BB3}\u{0BBF}\u{0BB2}\u{0BCD} tamil",
            "line one\r\nline two\r\n",
        ])
    func concatenates(text: String) {
        #expect(streamed(text) == text)
    }

    @Test("Text after a multi-token character keeps streaming")
    func continuesAfterMultiTokenCharacter() {
        #expect(streamed("ok \u{1F44D} and the rest") == "ok \u{1F44D} and the rest")
    }

    @Test("A partial UTF-8 sequence yields nil until the character completes")
    func holdsPartialSequence() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let bytes = Array("\u{1F600}".utf8)
        for byte in bytes.dropLast() {
            #expect(decoder.append(Int32(byte)) == nil)
        }
        #expect(decoder.append(Int32(bytes.last!)) == "\u{1F600}")
    }

    @Test("A generated U+FFFD does not stop the stream")
    func generatedReplacementCharacter() {
        #expect(streamed("a \u{FFFD} b \u{1F600} c") == "a \u{FFFD} b \u{1F600} c")
    }

    @Test("A reply that ends in U+FFFD is streamed by flush")
    func flushesTrailingReplacementCharacter() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let deltas = tokenizer.encode(text: "end \u{FFFD}").compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() == "end ")
        #expect(decoder.flush() == "\u{FFFD}")
    }

    @Test("A run of U+FFFD streams before flush")
    func streamsReplacementCharacterRun() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        // 0xFF never occurs in UTF-8, so each token decodes to a final U+FFFD of its own.
        let deltas = [UInt8](repeating: 0xFF, count: 5).map { decoder.append(Int32($0)) }
        #expect(deltas.contains { $0 != nil })
        #expect(deltas.compactMap { $0 }.joined() + decoder.flush() == String(repeating: "\u{FFFD}", count: 5))
    }

    @Test(
        "A character split over two or three tokens streams only once complete",
        arguments: ["\u{00E9}", "\u{20AC}"])
    func holdsShortPartialSequence(character: String) {
        let bytes = Array(character.utf8)

        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        #expect(decoder.append(Int32(UInt8(ascii: "a"))) == "a")
        for byte in bytes.dropLast() {
            #expect(decoder.append(Int32(byte)) == nil)
        }
        #expect(decoder.append(Int32(bytes.last!)) == character)
        #expect(decoder.flush() == "")

        // After a run of U+FFFD, the tokens before the last may stream earlier U+FFFD, never the character.
        decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let run = [UInt8](repeating: 0xFF, count: 5)
        let heldDeltas = (run + bytes.dropLast()).compactMap { decoder.append(Int32($0)) }
        #expect(heldDeltas.allSatisfy { delta in delta.unicodeScalars.allSatisfy { $0 == "\u{FFFD}" } })
        let last = decoder.append(Int32(bytes.last!))
        #expect(last?.hasSuffix(character) == true)
        let output = heldDeltas.joined() + (last ?? "") + decoder.flush()
        #expect(output == String(repeating: "\u{FFFD}", count: 5) + character)
    }

    @Test("Runs of U+FFFD stream without duplicated or lost text")
    func replacementCharacterRunsConcatenate() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let run = [UInt8](repeating: 0xFF, count: 5)
        var tokens = Array("a ".utf8) + run + Array("\u{1F600} b ".utf8)
        tokens += [0x80, 0x80]
        tokens += Array("\u{FFFD}".utf8)
        tokens += run.dropLast()
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        let flushed = decoder.flush()
        #expect(deltas.joined() + flushed == tokenizer.decode(tokens: tokens.map(Int.init)))
        // Only the U+FFFD that an incomplete sequence could still change wait for flush.
        #expect(flushed.unicodeScalars.count <= 3)
    }

    @Test("Flush returns nothing when no text is held back")
    func flushAfterCompleteText() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        _ = tokenizer.encode(text: "a \u{1F600}").compactMap { decoder.append(Int32($0)) }
        #expect(decoder.flush() == "")
    }

    @Test("A sequence cut off at the token limit is flushed as the full decode renders it")
    func flushesCutOffSequence() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("hi ".utf8) + Array("\u{1F600}".utf8).prefix(2)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() + decoder.flush() == tokenizer.decode(tokens: tokens.map(Int.init)))
    }

    @Test("Text after a stray continuation byte keeps streaming")
    func strayContinuationByte() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("a".utf8) + [0x80] + Array(" b \u{1F600} c".utf8)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() == tokenizer.decode(tokens: tokens.map(Int.init)))
        #expect(deltas.last == "c")
    }

    @Test("The \\n of a \\r\\n split across two tokens is streamed")
    func keepsNewlineAfterCarriageReturn() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        #expect(decoder.append(Int32(UInt8(ascii: "x"))) == "x")
        #expect(decoder.append(Int32(UInt8(ascii: "\r"))) == "\r")
        #expect(decoder.append(Int32(UInt8(ascii: "\n"))) == "\n")
    }

    @Test("A reply after reasoning that contains an emoji is not lost")
    func reasoningWithEmoji() {
        var parser = ThinkTagParser(open: "<think>", close: "</think>")
        let events = parser.consume(streamed("<think>\u{1F914} hmm</think>The answer is 4.")) + parser.flush()
        var reasoning = ""
        var reply = ""
        for event in events {
            switch event {
            case .reasoning(let text): reasoning += text
            case .text(let text): reply += text
            }
        }
        #expect(reasoning == "\u{1F914} hmm")
        #expect(reply == "The answer is 4.")
    }

    @Test("Each step decodes a bounded window, however long the reply")
    func boundedDecodeWork() {
        let log = DecodeLog()
        let tokenizer = MockTokenizer(decodeLog: log)
        var tokens = Array(String(repeating: "word \u{1F600} caf\u{00E9} \u{FFFD} ", count: 100).utf8)
        tokens += [UInt8](repeating: 0xFF, count: 200) + Array(" tail".utf8)

        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let streamed = tokens.compactMap { decoder.append(Int32($0)) }.joined() + decoder.flush()
        #expect(streamed == tokenizer.decode(tokens: tokens.map(Int.init)))

        let lengths = log.lengths.dropLast()  // the reference decode above
        #expect(lengths.max()! <= StreamingTextDecoder.maxHeldTokens + 1)
        #expect(lengths.reduce(0, +) <= 10 * tokens.count)
    }

    @Test("Out-of-vocabulary IDs after a partial character keep decode work bounded")
    func unknownIdsAfterPartialCharacterStayBounded() {
        let log = DecodeLog()
        let tokenizer = MockTokenizer(decodeLog: log)
        let emoji = Array("\u{1F600}".utf8).map(Int32.init)
        let ids: [Int32] = Array(emoji.prefix(2)) + Array(repeating: 300, count: 1_000) + Array(emoji.dropFirst(2))

        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let streamed = ids.compactMap { decoder.append($0) }.joined() + decoder.flush()
        #expect(streamed == "\u{1F600}")
        #expect(log.lengths.max()! <= StreamingTextDecoder.maxHeldTokens + 1)
        #expect(log.lengths.reduce(0, +) <= 20)
    }

    /// Byte streams that mix ASCII, invalid bytes, stray continuation bytes, cut-off sequences and
    /// whole characters, so the held window is trimmed in every state.
    @Test("Random byte streams concatenate to the decoded text", arguments: 1...20)
    func randomByteStreams(seed: UInt64) {
        var state = seed
        func next(_ bound: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(state >> 33) % bound
        }
        let pieces: [[UInt8]] = [
            Array("a".utf8), Array(" ".utf8), Array("\u{00E9}".utf8), Array("\u{20AC}".utf8),
            Array("\u{1F600}".utf8), Array("\u{FFFD}".utf8), [0xFF], [0x80], [0xF0, 0x9F], [0xE2],
        ]
        var tokens: [UInt8] = []
        while tokens.count < 600 {
            let piece = pieces[next(pieces.count)]
            tokens += Array(repeating: piece, count: 1 + next(next(4) == 0 ? 30 : 3)).joined()
        }

        let log = DecodeLog()
        let tokenizer = MockTokenizer(decodeLog: log)
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        let flushed = decoder.flush()
        #expect(log.lengths.max()! <= StreamingTextDecoder.maxHeldTokens + 1)
        #expect(
            Array((deltas.joined() + flushed).unicodeScalars)
                == Array(tokenizer.decode(tokens: tokens.map(Int.init)).unicodeScalars))
        #expect(flushed.unicodeScalars.count <= 3)
    }

    /// `QwenSplitTokenizer` has Qwen3's 256 byte-level tokens, so each emoji spans several tokens.
    @Test("A byte-level BPE tokenizer streams the text after an emoji")
    func qwenByteLevel() async throws {
        let tokenizer = try await AutoTokenizer.from(
            modelFolder: try #require(TestResources.url(for: "QwenSplitTokenizer")))
        let text = "ok \u{1F44D} and \u{1F914}\r\nnext line"
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        #expect(ids.count > text.unicodeScalars.count)

        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        #expect(ids.compactMap { decoder.append(Int32($0)) }.joined() == text)
    }
}
