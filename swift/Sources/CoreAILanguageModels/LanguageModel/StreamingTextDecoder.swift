// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Turns generated token IDs into streamed text deltas. Every site that streams text uses it: the
/// decoding strategies, the FoundationModels and VLM adapters, and llm-runner's speculative and VLM
/// output. Joined with `flush()`, the deltas are the decode of all the tokens at once.
///
/// Decoding the whole reply at every step costs O(N²), so each step decodes only a short window:
/// the newest tokens that decode on their own to complete, non-empty text, plus the new token. In
/// the steady state that is the previous token, which SentencePiece needs to restore the next
/// token's leading space. When the previous token ends a character that byte-level BPE split across several
/// tokens, it does not decode on its own, so the window reaches back to where the character starts.
/// A one-token window there would start every later decode with U+FFFD, and the stream would
/// never emit again. A run of decodes that end in U+FFFD (see `finalDelta(of:)`) is the one case
/// where the window keeps growing; `trimHeldWindow(pending:)` caps it.
package struct StreamingTextDecoder {
    private let tokenizer: any Tokenizer
    private var window: [Int] = []
    private var windowText = ""

    package init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// The text that `token` adds, or `nil` when it adds none. A decode that ends in U+FFFD, which
    /// an incomplete UTF-8 sequence that a later token completes decodes to, adds only the text
    /// before its last few U+FFFD (see `finalDelta(of:)`).
    package mutating func append(_ token: Int32) -> String? {
        window.append(Int(token))
        let text = tokenizer.decode(tokens: window)
        // Check the end of the whole decode, not only the new text: some tokenizers emit one U+FFFD
        // per decode of an incomplete sequence rather than one per byte, so two partial tokens in a
        // row can decode to the same text and leave no new text to check. A U+FFFD before the end
        // is final (a generated U+FFFD, a stray continuation byte), and the next token streams it.
        guard !Self.isIncomplete(text) else { return finalDelta(of: text) }

        let delta = Self.delta(from: windowText, to: text)

        // Keep the shortest suffix of the window that decodes to complete text that is not empty. The
        // whole window just decoded to complete text, so the search always ends. A suffix that decodes
        // to nothing can still change: the `Strip` decoder of Mistral and Phi-3 drops the space a lone
        // `▁` decodes to, but not when a combining mark follows, because it strips whole Characters and
        // the mark joins the space into one. The stream would then emit that space a second time. The
        // window keeps an empty suffix only when no suffix of up to `keptHeldTokens` tokens has text
        // (ids outside the vocabulary decode to nothing), so it stays bounded.
        var shortest: (tokens: [Int], text: String)?
        for start in window.indices.reversed() {
            let suffix = Array(window[start...])
            let suffixText = start == window.startIndex ? text : tokenizer.decode(tokens: suffix)
            guard !Self.isIncomplete(suffixText) else { continue }
            if !suffixText.isEmpty || shortest == nil {
                shortest = (suffix, suffixText)
            }
            if !suffixText.isEmpty || suffix.count >= Self.keptHeldTokens {
                break
            }
        }
        if let shortest {
            window = shortest.tokens
            windowText = shortest.text
        }
        return delta
    }

    /// The text held back since the last delta, as the full decode renders it. Call once after the
    /// last token: the last U+FFFD of a reply that ends in U+FFFD (generated, or a sequence cut off
    /// by the token limit) are otherwise never streamed.
    package mutating func flush() -> String {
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
        let pending = Self.pendingCount(of: text)
        let settled = String(String.UnicodeScalarView(text.unicodeScalars.dropLast(pending)))
        let delta = Self.delta(from: windowText, to: settled)
        if !delta.isEmpty {
            windowText = settled
        }
        trimHeldWindow(pending: pending)
        return delta.isEmpty ? nil : delta
    }

    /// Bounds the window while decodes keep ending in U+FFFD (generated, or invalid bytes), which
    /// otherwise grows it by one token per step and makes each decode longer. Only the last
    /// `pending` U+FFFD are still unstreamed, and they come from the last few tokens, so past
    /// `maxHeldTokens` the window keeps its last `keptHeldTokens` that decode to text. Their decode can start with
    /// U+FFFD for a character cut in two, but that start is the same in every later decode of the
    /// window, so `windowText` becomes that decode without its pending U+FFFD.
    private mutating func trimHeldWindow(pending: Int) {
        guard window.count > Self.maxHeldTokens else { return }
        // Count only tokens that decode to text on their own. One that decodes to nothing (an id past the
        // vocabulary) carries no bytes, so a run of them could otherwise push a pending sequence's first bytes out.
        var start = window.endIndex
        var withText = 0
        while start > window.startIndex, withText < Self.keptHeldTokens {
            start -= 1
            if !tokenizer.decode(tokens: [window[start]]).isEmpty { withText += 1 }
        }
        guard start > window.startIndex else { return }
        let kept = Array(window[start...])
        let keptScalars = tokenizer.decode(tokens: kept).unicodeScalars
        guard keptScalars.count >= pending, keptScalars.suffix(pending).allSatisfy({ $0 == "\u{FFFD}" }) else {
            return
        }
        window = kept
        windowText = String(String.UnicodeScalarView(keptScalars.dropLast(pending)))
    }

    /// The trailing U+FFFD of `text` that a later token can still turn into a different character.
    private static func pendingCount(of text: String) -> Int {
        text.unicodeScalars.reversed().prefix(maxIncompleteSequenceBytes).prefix(while: { $0 == "\u{FFFD}" }).count
    }

    /// The most bytes a UTF-8 sequence can hold while a later byte can still complete it.
    private static let maxIncompleteSequenceBytes = 3

    /// The longest window that decodes to text ending in U+FFFD before `trimHeldWindow` cuts it.
    /// Longer than any character split over byte tokens, so the trim only runs for U+FFFD runs.
    static let maxHeldTokens = 16

    /// The tokens a trimmed window keeps: enough for the bytes of up to three pending U+FFFD (two
    /// final, one incomplete sequence of up to three bytes) and the tokens before them.
    private static let keptHeldTokens = 8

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
