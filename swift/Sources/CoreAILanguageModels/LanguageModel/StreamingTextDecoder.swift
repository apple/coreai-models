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

    /// The text that `token` adds, or `nil` while the decode ends in U+FFFD, which an incomplete
    /// UTF-8 sequence that a later token completes decodes to.
    mutating func append(_ token: Int32) -> String? {
        window.append(Int(token))
        let text = tokenizer.decode(tokens: window)
        // Check the end of the whole decode, not only the new text: some tokenizers emit one U+FFFD
        // per decode of an incomplete sequence rather than one per byte, so two partial tokens in a
        // row can decode to the same text and leave no new text to check. A U+FFFD before the end
        // is final (a generated U+FFFD, a stray continuation byte), and the next token streams it.
        guard !Self.isIncomplete(text) else { return nil }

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
    /// last token: a reply that ends in U+FFFD (generated, or a sequence cut off by the token limit)
    /// is otherwise never streamed.
    mutating func flush() -> String {
        let delta = Self.delta(from: windowText, to: tokenizer.decode(tokens: window))
        window = []
        windowText = ""
        return delta
    }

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
