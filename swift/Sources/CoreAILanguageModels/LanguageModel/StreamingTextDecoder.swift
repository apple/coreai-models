// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Turns generated token IDs into text deltas for a FoundationModels channel.
///
/// Decoding the whole reply at every step costs O(N²), so each step decodes only a short window:
/// the newest tokens that decode on their own to complete text, plus the new token. In the steady
/// state that is the previous token, which SentencePiece needs to restore the next token's leading
/// space. When the previous token ends a character that byte-level BPE split across several
/// tokens, it does not decode on its own, so the window reaches back to where the character starts.
/// A one-token window there would start every later decode with U+FFFD, and the stream would
/// never emit again.
struct StreamingTextDecoder {
    private let tokenizer: any Tokenizer
    private var window: [Int] = []
    private var windowText = ""

    init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// The text that `token` adds, or `nil` when it adds none. A decode that ends in U+FFFD, which
    /// an incomplete UTF-8 sequence that a later token completes decodes to, adds only the text
    /// before its last few U+FFFD (see `finalDelta(of:)`).
    mutating func append(_ token: Int32) -> String? {
        window.append(Int(token))
        let text = tokenizer.decode(tokens: window)
        // Check the end of the whole decode, not only the new text: some tokenizers emit one U+FFFD
        // per decode of an incomplete sequence rather than one per byte, so two partial tokens in a
        // row can decode to the same text and leave no new text to check. A U+FFFD before the end
        // is final (a generated U+FFFD, a stray continuation byte), and the next token streams it.
        guard !Self.isIncomplete(text) else { return finalDelta(of: text) }

        let delta = Self.delta(from: windowText, to: text)

        // Keep the shortest suffix of the window that decodes to complete text. The whole window
        // just did, so the search always ends.
        for start in window.indices.reversed() {
            let suffix = Array(window[start...])
            let suffixText = start == window.startIndex ? text : tokenizer.decode(tokens: suffix)
            if !Self.isIncomplete(suffixText) {
                window = suffix
                windowText = suffixText
                break
            }
        }
        return delta
    }

    /// The text held back since the last delta, as the full decode renders it. Call once after the
    /// last token: the last U+FFFD of a reply that ends in U+FFFD (generated, or a sequence cut off
    /// by the token limit) are otherwise never streamed.
    mutating func flush() -> String {
        let delta = Self.delta(from: windowText, to: tokenizer.decode(tokens: window))
        window = []
        windowText = ""
        return delta
    }

    /// The new text of a decode that ends in U+FFFD, up to its last three U+FFFD. An incomplete
    /// UTF-8 sequence is at most three bytes and decodes to at most one U+FFFD per byte, so only
    /// those can still become a different character; any U+FFFD before them is final (generated,
    /// or invalid bytes) and streams now rather than at `flush()`. The window keeps its tokens
    /// until a decode ends in complete text, and `windowText` holds the part already streamed.
    private mutating func finalDelta(of text: String) -> String? {
        let pending = text.unicodeScalars.reversed().prefix(Self.maxIncompleteSequenceBytes)
            .prefix(while: { $0 == "\u{FFFD}" }).count
        let settled = String(String.UnicodeScalarView(text.unicodeScalars.dropLast(pending)))
        let delta = Self.delta(from: windowText, to: settled)
        guard !delta.isEmpty else { return nil }
        windowText = settled
        return delta
    }

    /// The most bytes a UTF-8 sequence can hold while a later byte can still complete it.
    private static let maxIncompleteSequenceBytes = 3

    /// Compares Unicode scalars, not Characters: a token can join the previous Character (the \n of
    /// a \r\n, a combining mark, a ZWJ sequence), and a Character diff then drops it.
    private static func delta(from old: String, to new: String) -> String {
        let common = zip(new.unicodeScalars, old.unicodeScalars).prefix(while: { $0 == $1 }).count
        return String(String.UnicodeScalarView(new.unicodeScalars.dropFirst(common)))
    }

    private static func isIncomplete(_ text: String) -> Bool {
        text.unicodeScalars.last == "\u{FFFD}"
    }
}
