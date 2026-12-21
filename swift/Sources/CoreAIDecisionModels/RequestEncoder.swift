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
    /// Text written by id, not tokenized: the tokenizer's added tokens and the markers (whose
    /// ids come from the block).
    private let tokenIds: [String: Int]
    /// Added tokens a task's pieces may not hold (``AddedTokens/unmatched``).
    private let unmatched: Set<String>

    /// - Parameter addedTokens: the tokenizer's added tokens, content to id; each is written by id
    ///   wherever it appears in a piece, as the Hugging Face tokenizer does.
    init(block: DecisionBlock, addedTokens: AddedTokens = AddedTokens(), tokenize: @escaping Tokenize) throws {
        self.block = block
        self.tokenize = tokenize
        wordPattern = try NSRegularExpression(
            pattern: Self.pythonClasses(block.text.wordPattern), options: [.caseInsensitive])
        // `DecisionBlock` refuses empty and repeated marker texts; a marker's id is the block's.
        var ids = addedTokens.ids.filter { !$0.key.isEmpty }
        unmatched = addedTokens.unmatched.subtracting(block.markers.values.map(\.text))
        for marker in block.markers.values { ids[marker.text] = marker.id }
        tokenIds = ids
        // Longest first, so a token that is a prefix of another never splits it.
        let texts = ids.keys.sorted { $0.count > $1.count }
        markerPattern = try NSRegularExpression(
            pattern: texts.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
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

    /// A piece's ids: a marker or added token takes its id and is never tokenized.
    func ids(_ piece: String) -> [Int] {
        let ns = piece as NSString
        var out: [Int] = []
        var last = 0
        for match in markerPattern.matches(in: piece, range: NSRange(location: 0, length: ns.length)) {
            if match.range.location > last {
                out += tokenize(ns.substring(with: NSRange(location: last, length: match.range.location - last)))
            }
            out.append(tokenIds[ns.substring(with: match.range)]!)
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
            if let token = unmatched.first(where: { token in pieces.contains { $0.contains(token) } }) {
                throw DecisionError.invalidTask(
                    "task '\(task.name)' holds '\(token)', which this runtime cannot tokenize as the reference does")
            }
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

    /// `pattern` with `\w`, `\W`, `\s` and `\S` written out as Python's `re` reads them, which is
    /// how the `gliner2` package splits words: `\w` is a letter, a number of any kind (`²`, `₂`,
    /// `½`) or `_`, and `\s` also holds U+001C-U+001F. ICU's own `\w` drops the other numbers and
    /// adds connector punctuation (`‿`). Nested sets keep each class valid inside `[...]` too.
    static func pythonClasses(_ pattern: String) -> String {
        let classes: [Character: String] = [
            "w": #"[\p{L}\p{N}_]"#, "W": #"[^\p{L}\p{N}_]"#,
            "s": #"[\s\x{1c}-\x{1f}]"#, "S": #"[^\s\x{1c}-\x{1f}]"#,
        ]
        var out = ""
        var escaped = false
        for character in pattern {
            if escaped {
                escaped = false
                out += classes[character] ?? "\\\(character)"
            } else if character == "\\" {
                escaped = true
            } else {
                out.append(character)
            }
        }
        if escaped { out += "\\" }
        return out
    }
}
