// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// A request as tokens: the row, each label's marker position, and the trailing words dropped.
struct EncodedRequest: Sendable, Equatable {
    var inputIds: [Int]
    var labelPositions: [Int]
    var droppedWords: Int
}

/// Writes tasks and a text as one token row (C5), as the `gliner2` package does for
/// `classify_text`.
struct RequestEncoder: Sendable {
    /// Token ids of a piece of text, without special tokens.
    typealias Tokenize = @Sendable (String) -> [Int]

    let block: DecisionBlock
    let tokenize: Tokenize
    private let wordPattern: NSRegularExpression
    private let markerPattern: NSRegularExpression
    private let markerIds: [String: Int]

    init(block: DecisionBlock, tokenize: @escaping Tokenize) throws {
        self.block = block
        self.tokenize = tokenize
        wordPattern = try NSRegularExpression(pattern: block.text.wordPattern, options: [.caseInsensitive])
        // Longest first, so a marker that is a prefix of another never splits it.
        let texts = block.markers.values.map(\.text).sorted { $0.count > $1.count }
        markerPattern = try NSRegularExpression(
            pattern: texts.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
        // `DecisionBlock` refuses empty and repeated marker texts.
        markerIds = Dictionary(uniqueKeysWithValues: block.markers.values.map { ($0.text, $0.id) })
    }

    /// The task's pieces (C5): `(`, `[P]`, the prompt, `(`, then `[L]` and each label, `)`, `)`.
    func pieces(_ task: DecisionTask) -> [String] {
        // An empty question is no question, as in the `gliner2` package.
        var prompt = task.prompt.flatMap { $0.isEmpty ? nil : "\(task.name): \($0)" } ?? task.name
        let description = block.markers["description"]!.text
        for label in task.labels {
            if let text = task.descriptions[label] { prompt += " \(description) \(label): \(text)" }
        }
        var pieces = ["(", block.markers["prompt"]!.text, prompt, "("]
        for label in task.labels { pieces += [block.markers["label"]!.text, label] }
        return pieces + [")", ")"]
    }

    /// Whether C5 appends a `.` to `text`.
    func appendsPeriod(_ text: String) -> Bool {
        block.text.appendPeriod && !(text.hasSuffix(".") || text.hasSuffix("!") || text.hasSuffix("?"))
    }

    /// The text's words (C5): a `.` appended unless it ends a sentence, split, lowercased.
    func words(_ text: String) -> [String] {
        let text = appendsPeriod(text) ? text + "." : text
        let ns = text as NSString
        return wordPattern.matches(in: text, range: NSRange(location: 0, length: ns.length)).map {
            let word = ns.substring(with: $0.range)
            // NSString lowercasing applies the final-sigma rule, as Python's `str.lower` does.
            return block.text.lowercaseWords ? (word as NSString).lowercased : word
        }
    }

    /// A piece's ids: marker text takes its marker id and is never tokenized.
    func ids(_ piece: String) -> [Int] {
        let ns = piece as NSString
        var out: [Int] = []
        var last = 0
        for match in markerPattern.matches(in: piece, range: NSRange(location: 0, length: ns.length)) {
            if match.range.location > last {
                out += tokenize(ns.substring(with: NSRange(location: last, length: match.range.location - last)))
            }
            out.append(markerIds[ns.substring(with: match.range)]!)
            last = match.range.location + match.range.length
        }
        if last < ns.length { out += tokenize(ns.substring(from: last)) }
        return out
    }

    /// Writes `tasks` and `text` as one row; trailing words are dropped to fit the longest function.
    /// `droppedWords` counts the caller's words, not an appended `.`.
    ///
    /// - Throws: `DecisionError.requestTooLarge` for no tasks, more labels than any function has,
    ///   or tasks that alone do not fit the longest function.
    func encode(text: String, tasks: [DecisionTask]) throws -> EncodedRequest {
        guard !tasks.isEmpty else { throw DecisionError.requestTooLarge("a request needs at least one task") }
        let labels = tasks.reduce(0) { $0 + $1.labels.count }
        guard labels <= block.maxLabels else {
            throw DecisionError.requestTooLarge("\(labels) labels; the bundle holds \(block.maxLabels)")
        }
        let maxTokens = block.maxTokens
        var ids: [Int] = []
        var positions: [Int] = []
        for (index, task) in tasks.enumerated() {
            if index > 0 { ids.append(block.markerId("sep_struct")) }
            let pieces = pieces(task)
            for (p, piece) in pieces.enumerated() {
                // The `[L]` pieces: every second piece from the fifth, before the closing `)`, `)`.
                if p >= 4 && p < pieces.count - 2 && p % 2 == 0 { positions.append(ids.count) }
                ids += self.ids(piece)
            }
        }
        ids.append(block.markerId("sep_text"))
        guard ids.count <= maxTokens else {
            throw DecisionError.requestTooLarge("the tasks take \(ids.count) tokens; the bundle holds \(maxTokens)")
        }
        let words = words(text)
        // The appended `.` is the last word; leaving it out drops none of the caller's text.
        let added = appendsPeriod(text) && words.last == "." ? 1 : 0
        var dropped = 0
        for (w, word) in words.enumerated() {
            let wordIds = self.ids(word)
            if ids.count + wordIds.count > maxTokens {
                dropped = words.count - w - added
                break
            }
            ids += wordIds
        }
        return EncodedRequest(inputIds: ids, labelPositions: positions, droppedWords: dropped)
    }
}
