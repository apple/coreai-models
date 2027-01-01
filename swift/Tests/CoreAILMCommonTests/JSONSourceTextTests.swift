// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

@Suite("JSONSourceText")
struct JSONSourceTextTests {
    struct Key: CodingKey {
        var stringValue: String
        var intValue: Int?
        init(_ name: String) { stringValue = name }
        init(index: Int) {
            stringValue = "\(index)"
            intValue = index
        }
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { self.init(index: intValue) }
    }

    private func text(_ json: String, _ path: [any CodingKey]) -> String? {
        JSONSourceText.text(at: path, in: Data(json.utf8))
    }

    @Test("A nested value comes back exactly as written, key order and spacing included")
    func nestedValueAsWritten() {
        let json = #"{"a": 1, "b": {"z": [1, 2], "y" : {"x":true}}, "c": "d"}"#
        #expect(text(json, [Key("b")]) == #"{"z": [1, 2], "y" : {"x":true}}"#)
        #expect(text(json, [Key("b"), Key("y")]) == #"{"x":true}"#)
        #expect(text(json, [Key("c")]) == #""d""#)
        #expect(text(json, []) == json)
    }

    @Test("An array's elements come back one by one as written; a value that is no array gives nil")
    func arrayElements() {
        let json = #"{"a": {"b": [[1, "],"], {"c" : [2]} , 3 , "x",]}, "d": [], "e": 1}"#
        func elements(_ path: [any CodingKey]) -> [String]? {
            JSONSourceText.elementTexts(at: path, in: Data(json.utf8))
        }
        #expect(elements([Key("a"), Key("b")]) == [#"[1, "],"]"#, #"{"c" : [2]}"#, "3", #""x""#])
        #expect(elements([Key("d")]) == [])
        #expect(elements([Key("e")]) == nil)
        #expect(elements([Key("a")]) == nil)
        #expect(elements([Key("missing")]) == nil)
        #expect(JSONSourceText.elementTexts(at: [Key("a")], in: Data(#"{"a": [1, {"b": 2}"#.utf8)) == nil)
    }

    @Test("A value read from its text keeps the order of its keys and its integers and floats")
    func orderedValue() {
        let text = #" {"b": [1, 1.0, -3, 1e2, true, null, "x\"\u00e9"], "a" : {"z": {}, "y": [],}, } "#
        func member(_ key: String, _ value: OrderedJSON) -> OrderedJSON.Member { .init(key: key, value: value) }
        #expect(
            OrderedJSON(text, maxDepth: 8)
                == .object([
                    member(
                        "b",
                        .array([
                            .integer(1), .number(1), .integer(-3), .number(100), .bool(true), .null, .string("x\"é"),
                        ])),
                    member("a", .object([member("z", .object([])), member("y", .array([]))])),
                ]))
        #expect(OrderedJSON("12345678901234567890", maxDepth: 8) == .number(12_345_678_901_234_567_890))
    }

    @Test(
        "A repeated key, text past one value, text that is no value, or nesting past the limit gives nil",
        arguments: [
            #"{"a": 1, "a": 2}"#, #"{"a": {"b": 1, "b": 1}}"#, #"{"a": 1} x"#, #"{"a": }"#, #"{"a" 1}"#, #"[1 2]"#,
            #"{"a": 1"#, "tru", "", "[[[1]]]", "1e400", "[-1e999]",
        ])
    func orderedValueRefused(text: String) {
        #expect(OrderedJSON(text, maxDepth: 2) == nil)
    }

    /// A fixed sequence of numbers, so a failure can be run again.
    private struct Generator: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private static let characters: [Character] = [
        "a", "b", "\"", "\\", "/", " ", "{", "]", ",", ":", "\n", "\u{1}", "é", "😀",
    ]

    private func randomString(_ rng: inout Generator) -> String {
        String((0..<Int.random(in: 0...4, using: &rng)).map { _ in Self.characters.randomElement(using: &rng)! })
    }

    private func randomValue(depth: Int, _ rng: inout Generator) -> OrderedJSON {
        switch Int.random(in: 0..<(depth < 3 ? 8 : 6), using: &rng) {
        case 0: return .null
        case 1: return .bool(Bool.random(using: &rng))
        case 2: return .integer(Int.random(in: -1000...1000, using: &rng))
        case 3: return .integer([Int.min, Int.max, 0].randomElement(using: &rng)!)
        case 4: return .number([0.5, -2.25, 1, 1e20, 1e-7, 123_456.789, -0.0].randomElement(using: &rng)!)
        case 5: return .string(randomString(&rng))
        case 6: return .array((0..<Int.random(in: 0...3, using: &rng)).map { _ in randomValue(depth: depth + 1, &rng) })
        default:
            var keys: Set<String> = []
            var members: [OrderedJSON.Member] = []
            for _ in 0..<Int.random(in: 0...3, using: &rng) {
                let key = randomString(&rng)
                if keys.insert(key).inserted {
                    members.append(.init(key: key, value: randomValue(depth: depth + 1, &rng)))
                }
            }
            return .object(members)
        }
    }

    /// `value` as JSON text, with spacing and escapes chosen at random.
    private func write(_ value: OrderedJSON, _ rng: inout Generator) -> String {
        func space() -> String { ["", " ", "\n", "\t "].randomElement(using: &rng)! }
        func quoted(_ string: String) -> String {
            var text = "\""
            for scalar in string.unicodeScalars {
                switch scalar {
                case "\"": text += "\\\""
                case "\\": text += "\\\\"
                case "\n": text += "\\n"
                case _ where scalar.value < 0x20 || (scalar.isASCII && Bool.random(using: &rng)):
                    text += "\\u00" + (scalar.value < 0x10 ? "0" : "") + String(scalar.value, radix: 16)
                default: text.unicodeScalars.append(scalar)
                }
            }
            return text + "\""
        }
        switch value {
        case .null: return "null"
        case .bool(let bool): return bool ? "true" : "false"
        case .integer(let integer): return "\(integer)"
        case .number(let number): return "\(number)"
        case .string(let string): return quoted(string)
        case .array(let elements):
            return "[" + space() + elements.map { write($0, &rng) + space() }.joined(separator: "," + space()) + "]"
        case .object(let members):
            let written = members.map { quoted($0.key) + space() + ":" + space() + write($0.value, &rng) + space() }
            return "{" + space() + written.joined(separator: "," + space()) + "}"
        }
    }

    /// `value` as `JSONSerialization` gives it, to compare the two readers.
    private func foundationObject(_ value: OrderedJSON) -> Any {
        switch value {
        case .null: return NSNull()
        case .bool(let bool): return bool
        case .integer(let integer): return integer
        case .number(let number): return number
        case .string(let string): return string
        case .array(let elements): return elements.map(foundationObject)
        case .object(let members):
            return Dictionary(uniqueKeysWithValues: members.map { ($0.key, foundationObject($0.value)) })
        }
    }

    @Test("Random values written with any spacing and escapes read back as written, and as Foundation reads them")
    func orderedValueRoundTrip() throws {
        for seed in UInt64(0)..<400 {
            var rng = Generator(state: seed)
            let value = randomValue(depth: 0, &rng)
            let text = " " + write(value, &rng) + "\n"
            #expect(OrderedJSON(text, maxDepth: 16) == value, "seed \(seed): \(text)")
            #expect(OrderedJSON(value.text, maxDepth: 16) == value, "seed \(seed): \(value.text)")
            let reference = try JSONSerialization.jsonObject(with: Data(text.utf8), options: .fragmentsAllowed)
            #expect((foundationObject(value) as AnyObject).isEqual(reference), "seed \(seed): \(text)")
            // The request's tools, as the server finds them.
            let body = Data(("{\"tools\":" + text + "}").utf8)
            if case .array(let elements) = value {
                let texts = try #require(JSONSourceText.elementTexts(at: [Key("tools")], in: body), "seed \(seed)")
                #expect(texts.map { OrderedJSON($0, maxDepth: 16) } == elements, "seed \(seed): \(text)")
            } else {
                #expect(JSONSourceText.elementTexts(at: [Key("tools")], in: body) == nil)
            }
        }
    }

    @Test("A value is written without spaces in its key order; a decoded value is written with its keys sorted")
    func orderedValueText() {
        let text = #"{"b":[1,1.0,-3,true,null,"x\"\\\u0001\u00e9/"],"a":{"z":{},"y":[]}}"#
        let written = #"{"b":[1,1.0,-3,true,null,"x\"\\\u0001\#u{E9}/"],"a":{"z":{},"y":[]}}"#
        #expect(OrderedJSON(text, maxDepth: 8)?.text == written)
        #expect(OrderedJSON(text, maxDepth: 8)?["a"]?["y"] == .array([]))
        #expect(OrderedJSON(text, maxDepth: 8)?["b"]?["a"] == nil)
        let decoded = JSONValue.object(["b": .number(2), "a": .object(["d": .null, "c": .number(0.5)])])
        #expect(OrderedJSON(sortingKeysOf: decoded).text == #"{"a":{"c":0.5,"d":null},"b":2}"#)
    }

    @Test("Damaged text is refused or read as Foundation reads it, and never read past its end")
    func orderedValueDamagedText() throws {
        let replacements = Array("{}[]\",:\\ e-.0tn".utf8)
        for seed in UInt64(0)..<400 {
            var rng = Generator(state: seed)
            var bytes = Array(write(randomValue(depth: 0, &rng), &rng).utf8)
            for _ in 0..<Int.random(in: 1...3, using: &rng) where !bytes.isEmpty {
                let at = Int.random(in: 0..<bytes.count, using: &rng)
                if Bool.random(using: &rng) {
                    bytes.remove(at: at)
                } else {
                    bytes[at] = replacements.randomElement(using: &rng)!
                }
            }
            let text = String(decoding: bytes, as: UTF8.self)
            _ = JSONSourceText.elementTexts(at: [Key("a")], in: Data(("{\"a\":" + text).utf8))
            _ = JSONSourceText.text(at: [Key("a"), Key("b")], in: Data(text.utf8))
            guard let value = OrderedJSON(text, maxDepth: 16),
                let reference = try? JSONSerialization.jsonObject(with: Data(text.utf8), options: .fragmentsAllowed)
            else { continue }
            #expect((foundationObject(value) as AnyObject).isEqual(reference), "seed \(seed): \(text)")
        }
    }

    @Test("Nesting up to the limit is read")
    func orderedValueAtTheLimit() {
        #expect(OrderedJSON("[[1]]", maxDepth: 2) == .array([.array([.integer(1)])]))
    }

    @Test("Strings holding braces, quotes and escapes don't end a value early")
    func stringsAreOpaque() {
        let json = #"{"s": "a } ] \" , {", "t": {"u": "\\"}, "v": 3}"#
        #expect(text(json, [Key("t")]) == #"{"u": "\\"}"#)
        #expect(text(json, [Key("v")]) == "3")
    }

    @Test("An escaped key matches by its unescaped name")
    func escapedKey() {
        #expect(text(#"{"na\u006de": [true, null]}"#, [Key("name")]) == "[true, null]")
    }

    @Test("A key repeated on the path gives nil, so the text can't disagree with the decoded value")
    func repeatedKeyOnThePath() {
        #expect(text(#"{"a": 1, "a": {"b": 2}}"#, [Key("a")]) == nil)
        #expect(text(#"{"a": {"b": 1}, "a": {"b": 2}}"#, [Key("a"), Key("b")]) == nil)
        // A repeat off the path doesn't matter.
        #expect(text(#"{"x": 1, "x": 2, "a": [3]}"#, [Key("a")]) == "[3]")
    }

    @Test("A trailing comma or a byte order mark, which JSONDecoder accepts, doesn't stop the lookup")
    func lenientInput() {
        #expect(text(#"{"a": [1, 2,], "b": {"c": 3,},}"#, [Key("b")]) == #"{"c": 3,}"#)
        let bom = Data([0xEF, 0xBB, 0xBF] + Array(#"{"a": 7}"#.utf8))
        #expect(JSONSourceText.text(at: [Key("a")], in: bom) == "7")
    }

    @Test("A string ending in a backslash at the end of the text, or nesting past JSONDecoder's limit, gives nil")
    func truncatedAndDeep() {
        #expect(text(#"{"a": "x\"#, [Key("a")]) == nil)
        let deep = String(repeating: "[", count: 600) + String(repeating: "]", count: 600)
        #expect(text(#"{"a": "# + deep + #", "b": 1}"#, [Key("b")]) == nil)
    }

    @Test("A missing key or malformed text gives nil")
    func missingOrMalformed() {
        #expect(text(#"{"a": 1}"#, [Key("b")]) == nil)
        #expect(text(#"{"a": 1}"#, [Key("a"), Key("b")]) == nil)
        #expect(text(#"{"a": {"b": 1"#, [Key("a")]) == nil)
        #expect(text(#"{"a" 1}"#, [Key("a")]) == nil)
    }

    // MARK: - A response format's schema

    static let schema =
        #"{"type": "object", "properties": {"zeta": {"type": "string"}, "name": {"type": "string"}, "#
        + #""age": {"type": "integer"}}, "required": ["zeta", "name", "age"]}"#
    static let body =
        #"{"messages":[{"role":"user","content":"Hi"}],"#
        + #""response_format":{"type":"json_schema","json_schema":{"name":"p","schema":"# + schema + "}}}"

    @Test("A request decoded as the server decodes it keeps the schema's text, so its properties keep their order")
    func schemaKeepsItsOrder() throws {
        let request = try ChatCompletionRequest(json: Data(Self.body.utf8))
        #expect(request.responseFormat?.extractedSchema == Self.schema)
    }

    @Test("A request decoded as the server decodes it keeps each tool's text; decoded without its source, none")
    func toolsKeepTheirText() throws {
        let first = #"{"type": "function", "function": {"name": "b", "parameters": {"z": 1.0, "a": 2}}}"#
        let second = #"{"function":{"description":"d","name":"a"},"type":"function"}"#
        let body = #"{"tools": [\#(first), \#(second)], "messages": [{"role": "user", "content": "Hi"}]}"#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        #expect(request.tools?.map(\.sourceText) == [first, second])
        #expect(request.tools?.map(\.function.name) == ["b", "a"])
        let plain = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8))
        #expect(plain.tools?.map(\.sourceText) == [nil, nil])
        // The text is not part of the tool when it is encoded again.
        let encoded = try JSONEncoder().encode(try #require(request.tools?.first))
        #expect(!String(decoding: encoded, as: UTF8.self).contains("sourceText"))
    }

    @Test("A schema written with trailing commas comes back as written, for the grammar session to make strict")
    func trailingCommasAreKept() throws {
        let body =
            #"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"schema":"#
            + #"{"type":"object","properties":{"a":{"type":"string"}},}}}}"#
        let data = Data(body.utf8)
        let request = try JSONSourceText.decoder(for: data).decode(ChatCompletionRequest.self, from: data)
        #expect(request.responseFormat?.extractedSchema == #"{"type":"object","properties":{"a":{"type":"string"}},}"#)
    }

    @Test("A schema with a repeated key is the decoded one, re-encoded, rather than another member's text")
    func repeatedSchemaFallsBack() throws {
        let body =
            #"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"#
            + #""schema":{"b":1,"a":2},"schema":{"c":3}}}}"#
        let data = Data(body.utf8)
        let request = try JSONSourceText.decoder(for: data).decode(ChatCompletionRequest.self, from: data)
        #expect(request.responseFormat?.jsonSchema?.schemaText == nil)
        // The first `schema`, as JSONDecoder keeps it, with its keys sorted.
        #expect(request.responseFormat?.extractedSchema == #"{"a":2,"b":1}"#)
    }

    @Test("Without its source, a schema is re-encoded with sorted keys, the same every time")
    func schemaWithoutSourceIsSorted() throws {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.body.utf8))
        let schema = try #require(request.responseFormat?.extractedSchema)
        #expect(
            schema
                == #"{"properties":{"age":{"type":"integer"},"name":{"type":"string"},"zeta":{"type":"string"}},"#
                + #""required":["zeta","name","age"],"type":"object"}"#)
        #expect(request.responseFormat?.jsonSchema?.schemaText == nil)
    }

    @Test("A replay line keeps its schema's order too")
    func replayKeepsTheOrder() throws {
        let line = #"{"id":"j","request":"# + Self.body + "}"
        let requests = try ReplayIO.parseRequests(line)
        guard case .chat(let request) = try #require(requests.first).body else {
            Issue.record("expected a chat request")
            return
        }
        #expect(request.responseFormat?.extractedSchema == Self.schema)
    }
}
