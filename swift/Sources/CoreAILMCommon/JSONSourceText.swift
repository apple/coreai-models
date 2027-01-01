// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// The text of a value inside a JSON document, exactly as the document writes it.
///
/// `Codable` doesn't keep the order of an object's keys: a decoder's keyed container lists them in no
/// particular order, and a decoded `Dictionary` iterates in an order that changes from one process
/// to the next. Where the order matters, as in a JSON schema whose `properties` order is the order a
/// grammar generates them in, the value is taken from the source text instead.
///
/// A decoder carries the source in its `userInfo` under ``userInfoKey``. A type that needs a value's
/// text reads it with ``text(at:in:)`` and its own `codingPath`. Outside this module, a request is
/// decoded this way through ``ChatCompletionRequest/init(json:)``.
enum JSONSourceText {
    /// Where a `JSONDecoder` keeps the document it is decoding, as `Data`.
    static let userInfoKey = CodingUserInfoKey(rawValue: "CoreAILMCommon.JSONSourceText")!

    /// Deepest nesting followed, the same as `JSONDecoder`'s.
    static let maxDepth = 512

    /// The text of the value at `path` in `json`, or nil when it can't be found as `JSONDecoder` would
    /// find it.
    ///
    /// `json` is a UTF-8 document that `JSONDecoder` has accepted, as it is when read from a decoder's
    /// `userInfo`; this follows the document only as far as the path needs and does not validate it.
    /// A key in `path` matches an object member by its unescaped name; every coding path that reaches
    /// here is made of object keys. Nil when a key on the path appears more than once in its object,
    /// since the value and the text could then come from different members, and when the document
    /// nests deeper than `JSONDecoder` reads.
    static func text(at path: [any CodingKey], in json: Data) -> String? {
        var bytes = [UInt8](json)
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { bytes.removeFirst(3) }
        var scanner = Scanner(bytes: bytes)
        scanner.skipWhitespace()
        guard let range = scanner.find(path[...], depth: 0) else { return nil }
        return String(decoding: bytes[range], as: UTF8.self)
    }

    /// The text of each element of the array at `path` in `json`, in order, found as ``text(at:in:)``
    /// finds a value. Nil when the value there is not an array. The document is read once, however
    /// many elements the array has.
    static func elementTexts(at path: [any CodingKey], in json: Data) -> [String]? {
        var bytes = [UInt8](json)
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { bytes.removeFirst(3) }
        var scanner = Scanner(bytes: bytes)
        scanner.skipWhitespace()
        guard let range = scanner.find(path[...], depth: 0) else { return nil }
        scanner.index = range.lowerBound
        return scanner.elementRanges(depth: path.count)?.map { String(decoding: bytes[$0], as: UTF8.self) }
    }

    /// A JSON decoder whose decoding has `json` to hand as its source text.
    static func decoder(for json: Data) -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.userInfo[userInfoKey] = json
        return decoder
    }

    /// The bytes JSON counts as whitespace.
    static let whitespace: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D]

    fileprivate struct Scanner {
        let bytes: [UInt8]
        var index = 0

        init(bytes: [UInt8]) { self.bytes = bytes }

        mutating func skipWhitespace() {
            while index < bytes.count, JSONSourceText.whitespace.contains(bytes[index]) { index += 1 }
        }

        private func at(_ ascii: Unicode.Scalar) -> Bool {
            index < bytes.count && bytes[index] == UInt8(ascii: ascii)
        }

        /// The range of the value at `path` below the value starting at `index`.
        mutating func find(_ path: ArraySlice<any CodingKey>, depth: Int) -> Range<Int>? {
            guard let key = path.first else {
                let start = index
                guard skipValue(depth: depth) else { return nil }
                return start..<index
            }
            guard depth < JSONSourceText.maxDepth, index < bytes.count else { return nil }
            if at("{") { return findMember(key.stringValue, rest: path.dropFirst(), depth: depth + 1) }
            return nil
        }

        /// The range of each element of the array starting at `index`.
        mutating func elementRanges(depth: Int) -> [Range<Int>]? {
            guard at("["), depth < JSONSourceText.maxDepth else { return nil }
            index += 1
            var ranges: [Range<Int>] = []
            while true {
                skipWhitespace()
                if at("]") { return ranges }
                let start = index
                guard skipValue(depth: depth + 1) else { return nil }
                ranges.append(start..<index)
                skipWhitespace()
                if at(",") {
                    index += 1
                } else if !at("]") {
                    return nil
                }
            }
        }

        /// The value starting at `index`, moving past it. Nil for a key repeated in an object, a value
        /// nested deeper than `maxDepth`, and text that is not a value.
        mutating func orderedValue(depth: Int, maxDepth: Int) -> OrderedJSON? {
            skipWhitespace()
            if at("\"") { return stringRange().flatMap(unescaped).map(OrderedJSON.string) }
            if at("{") {
                guard depth < maxDepth else { return nil }
                index += 1
                var members: [OrderedJSON.Member] = []
                var keys: Set<String> = []
                while true {
                    skipWhitespace()
                    if at("}") {
                        index += 1
                        return .object(members)
                    }
                    guard let key = stringRange().flatMap(unescaped), keys.insert(key).inserted else { return nil }
                    skipWhitespace()
                    guard at(":") else { return nil }
                    index += 1
                    guard let value = orderedValue(depth: depth + 1, maxDepth: maxDepth) else { return nil }
                    members.append(OrderedJSON.Member(key: key, value: value))
                    skipWhitespace()
                    if at(",") {
                        index += 1
                    } else if !at("}") {
                        return nil
                    }
                }
            }
            if at("[") {
                guard depth < maxDepth else { return nil }
                index += 1
                var elements: [OrderedJSON] = []
                while true {
                    skipWhitespace()
                    if at("]") {
                        index += 1
                        return .array(elements)
                    }
                    guard let value = orderedValue(depth: depth + 1, maxDepth: maxDepth) else { return nil }
                    elements.append(value)
                    skipWhitespace()
                    if at(",") {
                        index += 1
                    } else if !at("]") {
                        return nil
                    }
                }
            }
            let start = index
            guard skipValue(depth: depth) else { return nil }
            let text = String(decoding: bytes[start..<index], as: UTF8.self)
            switch text {
            case "true": return .bool(true)
            case "false": return .bool(false)
            case "null": return .null
            default:
                if let integer = Int(text) { return .integer(integer) }
                // A number past Double's range reads as infinity, which is no JSON value.
                return Double(text).flatMap { $0.isFinite ? .number($0) : nil }
            }
        }

        private mutating func findMember(
            _ name: String, rest: ArraySlice<any CodingKey>, depth: Int
        ) -> Range<Int>? {
            index += 1
            var found: Range<Int>?
            var matches = 0
            while true {
                skipWhitespace()
                if at("}") {
                    index += 1
                    // A repeated key: the decoded value and this text might not be the same member.
                    return matches == 1 ? found : nil
                }
                guard let keyRange = stringRange() else { return nil }
                skipWhitespace()
                guard at(":") else { return nil }
                index += 1
                skipWhitespace()
                // Every member is read, not just up to the first match: a later one with the same
                // name is the one `JSONDecoder` may have decoded instead.
                if unescaped(keyRange) == name {
                    matches += 1
                    var inner = Scanner(bytes: bytes)
                    inner.index = index
                    found = inner.find(rest, depth: depth)
                }
                guard skipValue(depth: depth) else { return nil }
                skipWhitespace()
                if at(",") {
                    index += 1
                } else if !at("}") {
                    return nil
                }
            }
        }

        /// Moves past one value. False when it can't: the text ends, or nests too deep.
        private mutating func skipValue(depth: Int) -> Bool {
            guard index < bytes.count else { return false }
            if at("\"") { return stringRange() != nil }
            if at("{") || at("[") {
                guard depth < JSONSourceText.maxDepth else { return false }
                let isObject = at("{")
                let close = isObject ? UInt8(ascii: "}") : UInt8(ascii: "]")
                index += 1
                while true {
                    skipWhitespace()
                    guard index < bytes.count else { return false }
                    if bytes[index] == close {
                        index += 1
                        return true
                    }
                    if isObject {
                        guard stringRange() != nil else { return false }
                        skipWhitespace()
                        guard at(":") else { return false }
                        index += 1
                        skipWhitespace()
                    }
                    guard skipValue(depth: depth + 1) else { return false }
                    skipWhitespace()
                    if at(",") {
                        index += 1
                    } else if !(index < bytes.count && bytes[index] == close) {
                        return false
                    }
                }
            }
            // A number, true, false or null: everything up to the next delimiter.
            let start = index
            let delimiters: Set<UInt8> = [UInt8(ascii: ","), UInt8(ascii: "}"), UInt8(ascii: "]")]
            while index < bytes.count, !delimiters.contains(bytes[index]),
                !JSONSourceText.whitespace.contains(bytes[index])
            {
                index += 1
            }
            return index > start
        }

        /// The range of the string starting at `index`, quotes included, and moves past it.
        private mutating func stringRange() -> Range<Int>? {
            guard at("\"") else { return nil }
            let start = index
            index += 1
            while index < bytes.count {
                switch bytes[index] {
                case UInt8(ascii: "\\"):
                    index += 2
                case UInt8(ascii: "\""):
                    index += 1
                    return start..<index
                default:
                    index += 1
                }
            }
            return nil
        }

        /// The string a quoted, possibly escaped, key stands for.
        private func unescaped(_ range: Range<Int>) -> String? {
            let raw = bytes[range]
            guard raw.contains(UInt8(ascii: "\\")) else {
                return String(decoding: raw.dropFirst().dropLast(), as: UTF8.self)
            }
            return try? JSONDecoder().decode(String.self, from: Data(raw))
        }
    }
}

/// A JSON value read from its text, with what a decoded value loses: the order of an object's keys,
/// and whether a number was written as an integer. Hugging Face's `apply_chat_template` passes a
/// tool definition and a past call's arguments to the chat template with both, so llm-server reads
/// them this way.
package indirect enum OrderedJSON: Equatable, Sendable {
    case object([Member])
    case array([OrderedJSON])
    case string(String)
    case integer(Int)
    case number(Double)
    case bool(Bool)
    case null

    package struct Member: Equatable, Sendable {
        package let key: String
        package let value: OrderedJSON

        package init(key: String, value: OrderedJSON) {
            self.key = key
            self.value = value
        }
    }

    /// Reads `text`, JSON that `JSONDecoder` accepts; like ``JSONSourceText``, this does not validate
    /// it. Nil when an object repeats a key, since a decoder could have kept either member, when the
    /// text nests deeper than `maxDepth`, and when it is not one value.
    package init?(_ text: String, maxDepth: Int) {
        var scanner = JSONSourceText.Scanner(bytes: Array(text.utf8))
        guard let value = scanner.orderedValue(depth: 0, maxDepth: maxDepth) else { return nil }
        scanner.skipWhitespace()
        guard scanner.index == scanner.bytes.count else { return nil }
        self = value
    }

    /// A decoded value, which has no key order, with its keys sorted, as a chat template gets them.
    init(sortingKeysOf value: JSONValue) {
        switch value {
        case .object(let members):
            self = .object(
                members.sorted { $0.key < $1.key }
                    .map { Member(key: $0.key, value: OrderedJSON(sortingKeysOf: $0.value)) })
        case .array(let elements): self = .array(elements.map(OrderedJSON.init(sortingKeysOf:)))
        case .string(let string): self = .string(string)
        case .number(let number): self = Int(exactly: number).map(OrderedJSON.integer) ?? .number(number)
        case .bool(let bool): self = .bool(bool)
        case .null: self = .null
        }
    }

    /// The member `key` of an object. Nil when there is none, and for any other value.
    package subscript(key: String) -> OrderedJSON? {
        guard case .object(let members) = self else { return nil }
        return members.first { $0.key == key }?.value
    }

    /// The value as JSON text without spaces, each object's keys in their order.
    package var text: String {
        var text = ""
        write(into: &text)
        return text
    }

    /// Appends ``text`` to `text`. One buffer for the whole value: a string built per level and copied
    /// into its parent would cost the size times the depth.
    private func write(into text: inout String) {
        switch self {
        case .object(let members):
            text += "{"
            for (index, member) in members.enumerated() {
                if index > 0 { text += "," }
                Self.write(member.key, into: &text)
                text += ":"
                member.value.write(into: &text)
            }
            text += "}"
        case .array(let elements):
            text += "["
            for (index, element) in elements.enumerated() {
                if index > 0 { text += "," }
                element.write(into: &text)
            }
            text += "]"
        case .string(let string): Self.write(string, into: &text)
        case .integer(let integer): text += String(integer)
        case .number(let number): text += "\(number)"
        case .bool(let bool): text += bool ? "true" : "false"
        case .null: text += "null"
        }
    }

    private static func write(_ string: String, into text: inout String) {
        text += "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": text += "\\\""
            case "\\": text += "\\\\"
            case _ where scalar.value < 0x20:
                let digits = String(scalar.value, radix: 16)
                text += "\\u" + String(repeating: "0", count: 4 - digits.count) + digits
            default: text.unicodeScalars.append(scalar)
            }
        }
        text += "\""
    }
}

extension ToolDefinition {
    /// Deepest nesting of a tool read as the client wrote it.
    package static let maxWrittenDepth = 128
}

extension [ToolDefinition] {
    /// The tools as the client wrote them, each object's keys in its order, for the prompt and for a
    /// forced call's schema, so both show the parameters in one order. Nil when a tool has no
    /// `sourceText`, repeats a key or nests deeper than ``ToolDefinition/maxWrittenDepth``: the
    /// decoded tools, whose keys are sorted, are then used for all of them.
    package var written: [OrderedJSON]? {
        let written = compactMap { $0.sourceText.flatMap { OrderedJSON($0, maxDepth: ToolDefinition.maxWrittenDepth) } }
        return written.count == count ? written : nil
    }
}

extension ChatCompletionRequest {
    /// Decodes a request body, keeping each `json_schema`'s and each tool's text as the client wrote it.
    package init(json: Data) throws {
        self = try JSONSourceText.decoder(for: json).decode(Self.self, from: json)
    }
}
