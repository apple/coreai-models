// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// Stop strings against a tokenizer whose tokens do not line up with them.
@Suite("StopSequenceDecoder")
struct StopSequenceDecoderTests {
    /// One token per byte, then `pieces`, each one token.
    private struct Vocabulary {
        let tokenizer: any Tokenizer
        let pieces: [String]

        init(_ pieces: [String]) async throws {
            let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: "", additionalSpecialTokens: pieces)
            defer { try? FileManager.default.removeItem(at: directory) }
            self.tokenizer = try await AutoTokenizer.from(modelFolder: directory)
            self.pieces = pieces
        }

        /// The token of a piece, or the byte tokens of any other text.
        func ids(_ text: String) -> [Int32] {
            if let index = pieces.firstIndex(of: text) {
                return [Int32(ByteLevelTokenizerFixture.firstAdditionalTokenId + index)]
            }
            return tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
        }
    }

    private struct Reply {
        var results: [GenerationResult] = []
        var stop: String?
        var ids: [Int32] = []
        var text: String { results.map(\.text).joined() }
    }

    private func decode(_ tokens: [Int32], tokenizer: any Tokenizer, stops: StopSequences) -> Reply {
        let store = TokenIdStore()
        var decoder = StopSequenceDecoder(tokenizer: tokenizer, stops: stops, tokenIds: store)
        var reply = Reply()
        for token in tokens {
            reply.stop = decoder.append(InferenceOutput(tokenId: token))
            while reply.stop == nil, let result = decoder.nextResult() { reply.results.append(result) }
            if reply.stop != nil { break }
        }
        while let result = decoder.flush() { reply.results.append(result) }
        reply.stop = reply.stop ?? decoder.stopAtFlush
        reply.ids = store.ids(from: 0)
        return reply
    }

    @Test(
        "A stop string ends the reply even when it is only part of a token",
        arguments: [
            (["Hi", ".\n\n", "More"], "\n", "Hi."),
            (["the", " END", "x"], "END", "the "),
            (["ca", "f\u{E9}", "s"], "\u{E9}", "caf"),
            (["a", " EN", "D of", " it"], "END", "a "),
            (["a\r", "\n", "b"], "\n", "a\r"),
        ])
    func stopInsideTokens(pieces: [String], stop: String, expected: String) async throws {
        let vocabulary = try await Vocabulary(pieces)
        let tokens = pieces.flatMap(vocabulary.ids)
        let stops = StopSequences(for: vocabulary.tokenizer, texts: [stop], additionalEosTokenIds: [])
        let reply = decode(tokens, tokenizer: vocabulary.tokenizer, stops: stops)
        #expect(Array(reply.text.utf8) == Array(expected.utf8))
        #expect(reply.stop == stop)
        #expect(reply.ids == Array(tokens.prefix(reply.ids.count)))
    }

    @Test("The reply is cut where the whole text would be, however it is split into tokens")
    func matchesWholeText() async throws {
        let pieces = ["ab", "aba", " ab", "ba", "b\r\n", "\n\n", "f\u{E9}", "\u{E9}a"]
        let vocabulary = try await Vocabulary(pieces)
        let words = pieces + ["a", "b", " ", "\n", "\u{E9}"]
        let stopSets = [
            ["aba"], ["abab", "bb"], ["\u{E9}"], ["\n"], ["b", "ab"], ["\n\n", "a\u{E9}"], ["ba b", "aa"],
        ]
        var rng = SeededRandomNumberGenerator(seed: 7)
        for stops in stopSets {
            for _ in 0..<300 {
                let chosen = (0..<12).map { _ in words.randomElement(using: &rng)! }
                let tokens = chosen.flatMap(vocabulary.ids)
                let text = Array(chosen.joined().utf8)
                // The stop that ends first; of two that end together, the longer.
                let match = stops.compactMap { stop -> Range<Int>? in
                    let stop = Array(stop.utf8)
                    let start = text.indices.first { text[$0...].starts(with: stop) }
                    return start.map { $0..<($0 + stop.count) }
                }.min { ($0.upperBound, $0.lowerBound) < ($1.upperBound, $1.lowerBound) }

                let reply = decode(
                    tokens, tokenizer: vocabulary.tokenizer, stops: StopSequences(sequences: [], texts: stops))
                #expect(
                    Array(reply.text.utf8) == Array(text[..<(match?.lowerBound ?? text.count)]), "\(chosen) \(stops)")
                #expect(reply.stop.map { Array($0.utf8) } == match.map { Array(text[$0]) }, "\(chosen) \(stops)")
                #expect(reply.ids == Array(tokens.prefix(reply.ids.count)))
                if match == nil { #expect(reply.ids == tokens) }
            }
        }
    }

    @Test("A single-token stop matches by ID, so a reply can spell out its text")
    func eosByID() async throws {
        let vocabulary = try await Vocabulary(["<end>"])
        let end = vocabulary.ids("<end>")
        let spelled = "a<end>".utf8.map { Int32($0) }.flatMap { byte in
            vocabulary.ids(String(UnicodeScalar(UInt8(byte))))
        }
        let reply = decode(
            spelled + end, tokenizer: vocabulary.tokenizer, stops: StopSequences(sequences: [end]))
        #expect(reply.text == "a<end>")
        #expect(reply.stop == "<end>")
        #expect(reply.ids == spelled + end)
    }

    @Test("A token sequence matches by ID: its text written with other tokens does not end the reply")
    func sequenceByID() async throws {
        let vocabulary = try await Vocabulary(["User", "SuperUser"])
        let stop = vocabulary.ids("User") + vocabulary.ids(":")
        let tokens =
            vocabulary.ids("SuperUser") + vocabulary.ids(":") + vocabulary.ids(" ") + stop + vocabulary.ids("x")
        let reply = decode(tokens, tokenizer: vocabulary.tokenizer, stops: StopSequences(sequences: [stop]))
        #expect(reply.text == "SuperUser: ")
        #expect(reply.stop == "User:")
        #expect(reply.ids == Array(tokens.dropLast()))
    }

    @Test("Tokens held for a sequence that does not finish are text again, and can be part of a stop string")
    func heldTokensAreText() async throws {
        let vocabulary = try await Vocabulary(["<end>"])
        let stops = StopSequences(sequences: [vocabulary.ids("abc")], texts: ["bx"])
        let cut = decode(vocabulary.ids("abxy"), tokenizer: vocabulary.tokenizer, stops: stops)
        #expect(cut.text == "a")
        #expect(cut.stop == "bx")
        #expect(cut.ids == vocabulary.ids("abx"))

        // At the end of the reply too.
        let whole = decode(vocabulary.ids("zab"), tokenizer: vocabulary.tokenizer, stops: stops)
        #expect(whole.text == "zab")
        #expect(whole.stop == nil)
        #expect(whole.ids == vocabulary.ids("zab"))

        let ended = decode(
            vocabulary.ids("zab"), tokenizer: vocabulary.tokenizer,
            stops: StopSequences(sequences: [vocabulary.ids("abc")], texts: ["ab"]))
        #expect(ended.text == "z")
        #expect(ended.stop == "ab")
        #expect(ended.ids == vocabulary.ids("zab"))
    }

    @Test("A stop with no text of its own still matches by ID")
    func sequenceWithoutText() {
        // MockTokenizer knows ids 0-255.
        let reply = decode(
            [104, 300, 301, 105], tokenizer: MockTokenizer(), stops: StopSequences(sequences: [[300, 301]]))
        #expect(reply.text == "h")
        #expect(reply.stop == "")
        #expect(reply.ids == [104, 300, 301])
    }

    @Test("Empty stop strings are dropped")
    func emptyStop() {
        let stops = StopSequences(for: MockTokenizer(), texts: ["", "END"], additionalEosTokenIds: [7])
        #expect(stops.texts == ["END"])
        #expect(stops.sequences == [[2], [7]])
        #expect(stops.count == 3 && !stops.isEmpty)
        #expect(!StopSequences(sequences: [], texts: ["END"]).isEmpty)
    }

    @Test("A grammar gets the stop strings that are one token, and no stop string is matched as text under it")
    func constrainedStops() {
        // MockTokenizer has one token per byte; with a BOS it would put one before each string.
        let tokenizer = MockTokenizer(prependsBos: true)
        let stops = StopSequences(for: tokenizer, texts: ["!", "END", "\u{2}", "!"], additionalEosTokenIds: [7])
        #expect(stops.singleTokenStopIds == [2, 7, 33])
        #expect(stops.constrained.sequences == [[2], [7], [33]])
        #expect(stops.constrained.texts.isEmpty)
        #expect(stops.sequences == [[2], [7]])
        #expect(StopSequences(sequences: [[5, 6], [8]], texts: ["!"]).singleTokenStopIds == [8])
    }
}
