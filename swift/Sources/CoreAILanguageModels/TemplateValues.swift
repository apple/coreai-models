// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Jinja

/// Values for chat templates that need more than the request's own types.
package enum TemplateValues {
    /// A past tool call as an entry in a chat template's `tool_calls`: `id`, `type`, then
    /// `function` with `name` before `arguments`, in OpenAI's order. A Swift dictionary would reach
    /// the template with its keys sorted, and Mistral's template writes `function` with `tojson`.
    ///
    /// The arguments are the value they encode. Clients send them as a JSON string, as the OpenAI
    /// API does, but chat templates are written for an object: some write each argument (Qwen3.5's
    /// `arguments|items`), some refuse anything that is not a mapping, and some `tojson` it, which
    /// would encode a string twice (Qwen2.5, gpt-oss). An object's keys come sorted, as swift-jinja
    /// decodes a `Value`, so the same arguments render the same way on every request, which is what
    /// reusing a prompt's prefix needs. No arguments at all (an empty string, as some clients send
    /// for a tool that takes none) are an empty object. Arguments that are not JSON, or that nest
    /// deeper than ``maxArgumentDepth``, stay the string they came as.
    package static func toolCall(id: String, name: String, arguments: String) -> Value {
        let parsed = arguments.allSatisfy(\.isWhitespace) ? .object([:]) : Self.arguments(arguments)
        let function: OrderedDictionary<String, Value> = [
            "name": .string(name), "arguments": parsed ?? .string(arguments),
        ]
        let call: OrderedDictionary<String, Value> = [
            "id": .string(id), "type": .string("function"), "function": .object(function),
        ]
        return .object(call)
    }

    /// A tool definition as the client wrote it, `sourceText`, for a chat template's `tools`: the keys
    /// in the client's order and each number an integer or a float as written, which is what Hugging
    /// Face's `apply_chat_template` passes on. A client sends the same text on every request, so the
    /// rendered tools stay the same and a prompt's prefix can be reused.
    ///
    /// A function with no description, or a null one, gets an empty one, for templates that write it
    /// without checking. Nil when the text is not an object with a `function` object, repeats a key
    /// (the decoded tool and this text could then disagree) or nests deeper than ``maxArgumentDepth``;
    /// the caller then builds the tool from the decoded values.
    package static func tool(sourceText: String) -> Value? {
        guard nestingDepth(of: sourceText) <= maxArgumentDepth else { return nil }
        var parser = OrderedJSONParser(bytes: Array(sourceText.utf8))
        guard case .object(var tool)? = parser.parseDocument(),
            case .object(var function)? = tool[.string("function")]
        else { return nil }
        if function[.string("description")] ?? .null == .null {
            function[.string("description")] = .string("")
            tool[.string("function")] = .object(function)
        }
        return .object(tool)
    }

    /// Parses an input JSON string into a deterministic format suitable for re-use across multiple requests.
    /// The input JSON is validated, then re-emitted into a compact and formatted (sorted, no whitespace)
    /// output so equivalent inputs always emit the same output value.
    package static func canonicalJSON(_ json: String) -> String? {
        guard let parsedValue = Self.arguments(json) else { return nil }
        let dumpsOptions = JSON.DumpsOptions(ensureASCII: false, sortKeys: true, separators: (",", ":"))
        return try? JSON.dumps(parsedValue, options: dumpsOptions)
    }

    /// The deepest nesting of arrays and objects decoded. Decoding recurses once per level, and
    /// templates render on Swift concurrency threads, whose stacks are small; real tool arguments
    /// nest a few levels.
    static let maxArgumentDepth = 128

    /// A tool call's `arguments` string as the value it encodes. Nil when it is not JSON or nests
    /// deeper than ``maxArgumentDepth``.
    static func arguments(_ json: String) -> Value? {
        guard nestingDepth(of: json) <= maxArgumentDepth else { return nil }
        return try? JSONDecoder().decode(Value.self, from: Data(json.utf8))
    }

    /// How deeply `json`'s arrays and objects nest, not counting brackets inside strings.
    static func nestingDepth(of json: String) -> Int {
        var depth = 0
        var deepest = 0
        var inString = false
        var escaped = false
        for byte in json.utf8 {
            if inString {
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            switch byte {
            case UInt8(ascii: "\""): inString = true
            case UInt8(ascii: "["), UInt8(ascii: "{"):
                depth += 1
                deepest = max(deepest, depth)
            case UInt8(ascii: "]"), UInt8(ascii: "}"): depth -= 1
            default: break
            }
        }
        return deepest
    }
}

/// Reads JSON that `JSONDecoder` has already accepted, keeping what a decoded value loses: the order
/// of an object's keys, and whether a number was written as an integer. Nil for a repeated key, and
/// for text it cannot read.
private struct OrderedJSONParser {
    let bytes: [UInt8]
    var index = 0

    private static let whitespace: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D]

    private func at(_ ascii: Unicode.Scalar) -> Bool {
        index < bytes.count && bytes[index] == UInt8(ascii: ascii)
    }

    private mutating func skipWhitespace() {
        while index < bytes.count, Self.whitespace.contains(bytes[index]) { index += 1 }
    }

    /// The whole text as one value.
    mutating func parseDocument() -> Value? {
        guard let value = parseValue() else { return nil }
        skipWhitespace()
        return index == bytes.count ? value : nil
    }

    private mutating func parseValue() -> Value? {
        skipWhitespace()
        if at("{") { return parseObject() }
        if at("[") { return parseArray() }
        if at("\"") { return parseString().map(Value.string) }
        let start = index
        while index < bytes.count, !Self.whitespace.contains(bytes[index]), !at(","), !at("}"), !at("]") {
            index += 1
        }
        let text = String(decoding: bytes[start..<index], as: UTF8.self)
        switch text {
        case "true": return .boolean(true)
        case "false": return .boolean(false)
        case "null": return .null
        default:
            if let int = Int(text) { return .int(int) }
            return Double(text).map(Value.double)
        }
    }

    private mutating func parseObject() -> Value? {
        index += 1
        var object = OrderedDictionary<ObjectKey, Value>()
        while true {
            skipWhitespace()
            if at("}") {
                index += 1
                return .object(object)
            }
            guard let key = parseString() else { return nil }
            skipWhitespace()
            guard at(":") else { return nil }
            index += 1
            guard let value = parseValue(), object.updateValue(value, forKey: .string(key)) == nil else {
                return nil
            }
            skipWhitespace()
            // `JSONDecoder` takes a comma before the closing brace, so this does too.
            if at(",") {
                index += 1
            } else if !at("}") {
                return nil
            }
        }
    }

    private mutating func parseArray() -> Value? {
        index += 1
        var array: [Value] = []
        while true {
            skipWhitespace()
            if at("]") {
                index += 1
                return .array(array)
            }
            guard let value = parseValue() else { return nil }
            array.append(value)
            skipWhitespace()
            if at(",") {
                index += 1
            } else if !at("]") {
                return nil
            }
        }
    }

    private mutating func parseString() -> String? {
        guard at("\"") else { return nil }
        let start = index
        index += 1
        var escaped = false
        while index < bytes.count {
            switch bytes[index] {
            case UInt8(ascii: "\\"):
                escaped = true
                index += 2
            case UInt8(ascii: "\""):
                index += 1
                let raw = bytes[start..<index]
                guard escaped else { return String(decoding: raw.dropFirst().dropLast(), as: UTF8.self) }
                return try? JSONDecoder().decode(String.self, from: Data(raw))
            default:
                index += 1
            }
        }
        return nil
    }
}
