// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Decodes generated tokens to text and ends the reply at the first stop. Every loop that ends at
/// more than an EOS token uses it, so they all stop at the same place.
///
/// Stop strings match the decoded text, whatever tokens the model wrote them with, and so do token
/// sequences longer than one token. Single tokens (EOS) match by ID: a reply can spell out the text of
/// one without ending there.
///
/// After each `append(_:)`, call `nextResult()` until it returns nil. At the end of the reply, do the
/// same with `flush()`.
package struct StopSequenceDecoder: Sendable {
    private let tokenizer: any Tokenizer
    /// The stops matched by ID: single tokens, and sequences that do not decode to whole characters.
    private let idStops: StopSequences
    /// UTF-8, because a stop can begin or end inside a Character: the "\n" of "\r\n", a combining mark.
    private let textStops: [[UInt8]]
    private let yieldsEmptyText: Bool
    private let tokenIds: TokenIdStore?
    private var decoder: StreamingTextDecoder
    private var recentTokens: [Int32] = []

    /// Tokens not returned yet, each with the text it added.
    private var queue: [(output: InferenceOutput, text: String)] = []
    /// How many tokens at the front of `queue` cannot be part of a stop.
    private var safeCount = 0
    /// The text of the other tokens in `queue`.
    private var held: [UInt8] = []
    /// The tokens of the stop that ended the reply. They add no text, only their IDs.
    private var stopTokens: [Int32] = []
    private var matchedText = false

    package init(tokenizer: any Tokenizer, stops: StopSequences) {
        self.init(tokenizer: tokenizer, stops: stops, tokenIds: nil)
    }

    /// - Parameters:
    ///   - tokenIds: Records each token's ID when its result is returned, and the stop's IDs at the end.
    ///   - yieldsEmptyText: Return a result for a token that adds no text too.
    init(tokenizer: any Tokenizer, stops: StopSequences, tokenIds: TokenIdStore?, yieldsEmptyText: Bool = false) {
        var ids: [[Int32]] = []
        var texts = stops.texts
        for sequence in stops.sequences {
            let text = sequence.count > 1 ? tokenizer.decode(tokens: sequence.map(Int.init)) : ""
            if text.isEmpty || text.unicodeScalars.contains("\u{FFFD}") {
                ids.append(sequence)
            } else {
                texts.append(text)
            }
        }
        self.tokenizer = tokenizer
        self.idStops = StopSequences(sequences: ids)
        self.textStops = texts.map { Array($0.utf8) }
        self.yieldsEmptyText = yieldsEmptyText
        self.tokenIds = tokenIds
        self.decoder = StreamingTextDecoder(tokenizer: tokenizer)
    }

    /// Adds a generated token. Returns the text of the stop it completes, or nil.
    package mutating func append(_ output: InferenceOutput) -> String? {
        if idStops.maxLength > 0 {
            recentTokens.append(output.tokenId)
            if recentTokens.count > idStops.maxLength { recentTokens.removeFirst() }
            if let stop = idStops.matchedSequence(recentTokens: recentTokens) {
                appendStopToken(output.tokenId)
                return tokenizer.decode(tokens: stop.map(Int.init))
            }
        }

        let text = decoder.append(output.tokenId) ?? ""
        queue.append((output, text))
        let end = held.count
        held += text.utf8
        if let stop = matchedStop(after: end) {
            return stop
        }

        let candidate = held.indices.first { start in
            textStops.contains { $0.count > held.count - start && $0.starts(with: held[start...]) }
        }
        let candidateLength = held.count - (candidate ?? held.count)
        // A token is returned whole, so it waits if any of its text can be part of a stop.
        while safeCount < queue.count {
            let length = queue[safeCount].text.utf8.count
            guard held.count - length >= candidateLength else { break }
            held.removeFirst(length)
            safeCount += 1
        }
        return nil
    }

    /// Adds a token that ends the reply and is no part of its text.
    mutating func appendStopToken(_ token: Int32) {
        stopTokens.append(token)
    }

    /// The next token's text, once it cannot be part of a stop.
    package mutating func nextResult() -> GenerationResult? {
        while safeCount > 0 {
            let (output, text) = queue.removeFirst()
            safeCount -= 1
            tokenIds?.append(output.tokenId)
            if yieldsEmptyText || !text.isEmpty {
                return GenerationResult(text: text, tokenId: output.tokenId, rawLogits: output.logits)
            }
        }
        return nil
    }

    /// The rest of the reply once no more tokens follow: an unfinished stop string is ordinary text.
    package mutating func flush() -> GenerationResult? {
        safeCount = queue.count
        held = []
        if let result = nextResult() { return result }
        let text = matchedText ? "" : decoder.flush()
        if !text.isEmpty { return GenerationResult(text: text, tokenId: 0, rawLogits: nil) }
        recordRemainingIds()
        return nil
    }

    /// Records the IDs of the tokens whose results the caller will not read, after an error or an
    /// early exit.
    mutating func recordRemainingIds() {
        for (output, _) in queue { tokenIds?.append(output.tokenId) }
        for token in stopTokens { tokenIds?.append(token) }
        queue = []
        safeCount = 0
        stopTokens = []
    }

    /// Cuts the reply at the stop string that ends first in `held`, looking only at ends past `end`.
    /// Of several that end there, the longest wins. The first end does not depend on how the text is
    /// split into tokens.
    private mutating func matchedStop(after end: Int) -> String? {
        guard !textStops.isEmpty else { return nil }
        for end in held.indices.dropFirst(end).map({ $0 + 1 }) {
            let matches = textStops.filter { held[..<end].suffix($0.count).elementsEqual($0) }
            guard let stop = matches.max(by: { $0.count < $1.count }) else { continue }
            cutHeldText(at: end - stop.count)
            return String(decoding: stop, as: UTF8.self)
        }
        return nil
    }

    private mutating func cutHeldText(at cut: Int) {
        var start = 0
        while safeCount < queue.count {
            let text = queue[safeCount].text.utf8
            guard start + text.count <= cut else {
                if start < cut {
                    queue[safeCount].text = String(decoding: text.prefix(cut - start), as: UTF8.self)
                    safeCount += 1
                }
                break
            }
            start += text.count
            safeCount += 1
        }
        stopTokens = queue[safeCount...].map(\.output.tokenId)
        queue.removeSubrange(safeCount...)
        held = []
        matchedText = true
    }
}
