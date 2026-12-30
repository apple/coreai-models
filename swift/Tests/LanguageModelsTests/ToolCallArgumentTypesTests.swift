// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels
import Synchronization
import Testing

@testable import CoreAILanguageModels

/// Claude Code's Write, Edit and Bash tools, cut down to the parameters the recorded calls used.
private let claudeCodeSchemaText: [(String, String)] = [
    (
        "Write",
        #"{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"]}"#
    ),
    (
        "Edit",
        #"{"type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean","default":false}},"required":["file_path","old_string","new_string"]}"#
    ),
    (
        "Bash",
        #"{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string"},"run_in_background":{"type":"boolean"},"timeout":{"type":"number"}},"required":["command"]}"#
    ),
]

/// `text`, a JSON object, decoded.
private func jsonObject(_ text: String) -> [String: Any]? {
    try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
}

private let claudeCodeTypes = ToolArgumentTypes(
    schemas: claudeCodeSchemaText.map { (name: $0.0, parameters: jsonObject($0.1)) })

/// A Qwen3-Coder call as its chat template lays it out: each tag on its own line.
private func qwen3CoderCall(_ name: String, _ parameters: [(String, String)], closesLast: Bool = true) -> String {
    var text = "<tool_call>\n<function=\(name)>\n"
    for (index, (key, value)) in parameters.enumerated() {
        text += "<parameter=\(key)>\n\(value)\n"
        if closesLast || index < parameters.count - 1 { text += "</parameter>\n" }
    }
    return text + "</function>\n</tool_call>"
}

/// The calls `text` holds, as name and decoded arguments, streamed in `chunk`-character pieces.
private func calls(
    in text: String, format: ToolCallParser.Format = .json, open: String = "<tool_call>",
    close: String = "</tool_call>", types: ToolArgumentTypes = claudeCodeTypes, chunk: Int = 7
) throws -> [(name: String, args: [String: Any])] {
    var parser = ToolCallParser(openMarker: open, closeMarker: close, format: format, argumentTypes: types)
    var events: [ToolCallParser.Event] = []
    var rest = Substring(text)
    while !rest.isEmpty {
        events += parser.consume(String(rest.prefix(chunk)))
        rest = rest.dropFirst(chunk)
    }
    events += parser.flush()
    return try events.compactMap { event in
        guard case .toolCall(_, let name, let argsJSON) = event else { return nil }
        let args = try #require(try JSONSerialization.jsonObject(with: Data(argsJSON.utf8)) as? [String: Any])
        return (name, args)
    }
}

private func onlyCall(
    in text: String, format: ToolCallParser.Format = .json, open: String = "<tool_call>",
    close: String = "</tool_call>", types: ToolArgumentTypes = claudeCodeTypes
) throws -> [String: Any] {
    let found = try calls(in: text, format: format, open: open, close: close, types: types)
    try #require(found.count == 1)
    return found[0].args
}

@Suite("Tool-call arguments read by the offered tools' schemas")
struct ToolCallArgumentTypesTests {
    // Replays of calls Claude Code refused (InputValidationError) when Qwen3-Coder-30B-A3B ran behind llm-server.

    @Test("Write content that is a number stays a string (count-dataset-tokens)")
    func numericContent() throws {
        let args = try onlyCall(
            in: qwen3CoderCall("Write", [("content", "9366754"), ("file_path", "/app/answer.txt")]))
        #expect(args["content"] as? String == "9366754")
        #expect(args["file_path"] as? String == "/app/answer.txt")
    }

    @Test("Write content that is JSON stays the text as written (db-wal-recovery)")
    func jsonContent() throws {
        let body = """
            [
              {"id": 1, "name": "apple", "value": 100},
              {"id": 2, "name": "banana", "value": 200}
            ]
            """
        let args = try onlyCall(in: qwen3CoderCall("Write", [("file_path", "/app/recovered.json"), ("content", body)]))
        #expect(args["content"] as? String == body)
        let object = #"{"a": 1}"#
        #expect(try onlyCall(in: qwen3CoderCall("Write", [("content", object)]))["content"] as? String == object)
    }

    @Test("Edit replace_all False and Bash run_in_background True are booleans (overfull-hbox, kv-store-grpc)")
    func capitalizedBooleans() throws {
        let edit = try onlyCall(
            in: qwen3CoderCall(
                "Edit",
                [
                    ("file_path", "/app/input.tex"), ("old_string", "And, after boasting"),
                    ("new_string", "And, after bragging"), ("replace_all", "False"),
                ]))
        #expect(edit["replace_all"] as? Bool == false)
        let bash = try onlyCall(
            in: qwen3CoderCall(
                "Bash",
                [
                    ("command", "cd /app && python server.py"), ("description", "Run the KV store server"),
                    ("run_in_background", "True"),
                ]))
        #expect(bash["run_in_background"] as? Bool == true)
        for (text, value) in [("TRUE", true), ("false", false), ("1", true), ("0", false)] {
            let args = try onlyCall(in: qwen3CoderCall("Bash", [("command", "ls"), ("run_in_background", text)]))
            #expect(args["run_in_background"] as? Bool == value, "\(text)")
        }
    }

    @Test("A boolean that is not one stays a string, for the client to refuse")
    func notABoolean() throws {
        let args = try onlyCall(in: qwen3CoderCall("Bash", [("command", "ls"), ("run_in_background", "maybe")]))
        #expect(args["run_in_background"] as? String == "maybe")
    }

    @Test("File content keeps its final newline and an old_string its indentation")
    func whitespaceIsTheValues() throws {
        let content = try onlyCall(in: qwen3CoderCall("Write", [("file_path", "/a.py"), ("content", "print(1)\n")]))
        #expect(content["content"] as? String == "print(1)\n")
        let edit = try onlyCall(
            in: qwen3CoderCall("Edit", [("old_string", "    x = 1\n    y = 2"), ("new_string", "\tx = 3 ")]))
        #expect(edit["old_string"] as? String == "    x = 1\n    y = 2")
        #expect(edit["new_string"] as? String == "\tx = 3 ")
        // Only one newline on each side belongs to the format; written inline, the value has none to drop.
        let inline = "<tool_call><function=Write><parameter=content>\n\nx\n\n</parameter></function></tool_call>"
        #expect(try onlyCall(in: inline)["content"] as? String == "\nx\n")
        let bare = "<tool_call><function=Write><parameter=content> x </parameter></function></tool_call>"
        #expect(try onlyCall(in: bare)["content"] as? String == " x ")
    }

    @Test("A parameter with no </parameter> after it ends at the next parameter or at </function>")
    func missingParameterClose() throws {
        let last = try onlyCall(
            in: qwen3CoderCall("Write", [("file_path", "/app/a.txt"), ("content", "hello")], closesLast: false))
        #expect(last["file_path"] as? String == "/app/a.txt")
        #expect(last["content"] as? String == "hello")
        // The value's final newline stays, as it does before a next parameter.
        let newline = try onlyCall(in: qwen3CoderCall("Write", [("content", "hello\n")], closesLast: false))
        #expect(newline["content"] as? String == "hello\n")
        let next = try onlyCall(
            in: "<tool_call>\n<function=Write>\n<parameter=content>\nhello\n\n"
                + "<parameter=file_path>\n/a\n</function>\n</tool_call>")
        #expect(next["content"] as? String == "hello\n")

        let middle =
            "<tool_call>\n<function=Edit>\n<parameter=old_string>\nfoo\n<parameter=new_string>\nbar\n"
            + "<parameter=replace_all>\nTrue\n</function>\n</tool_call>"
        let edit = try onlyCall(in: middle)
        #expect(edit["old_string"] as? String == "foo")
        #expect(edit["new_string"] as? String == "bar")
        #expect(edit["replace_all"] as? Bool == true)
        // A </parameter> later does not pull the next parameter in: a closed value stops before a line that
        // starts with <parameter=, as vLLM's parser does.
        let closedLater = try onlyCall(
            in: "<tool_call>\n<function=Edit>\n<parameter=old_string>\nfoo\n<parameter=new_string>\nbar\n"
                + "</parameter>\n</function>\n</tool_call>")
        #expect(closedLater["old_string"] as? String == "foo")
        #expect(closedLater["new_string"] as? String == "bar")
    }

    @Test("A closed value keeps parameter tag text it holds, in XML and ATEM")
    func closedValueHoldsParameterText() throws {
        let xml = try onlyCall(in: qwen3CoderCall("Write", [("content", "Use <parameter=NAME> tags.")]))
        #expect(xml["content"] as? String == "Use <parameter=NAME> tags.")
        #expect(xml.count == 1)
        // A value that holds a whole parameter ends at its first </parameter>, as before, with no argument added.
        let nested = try onlyCall(
            in: qwen3CoderCall("Write", [("content", "Docs: write <parameter=x>v</parameter> in the call")]))
        #expect(nested["content"] as? String == "Docs: write <parameter=x>v")
        #expect(nested["x"] == nil)

        let atem = """
            <atem:function_calls><atem:invoke name="Write">\
            <atem:parameter name="content">Use <atem:parameter name="k"> tags.</atem:parameter>\
            </atem:invoke></atem:function_calls>
            """
        let found = try calls(in: atem, format: .atem, open: "<atem:function_calls>", close: "</atem:function_calls>")
        try #require(found.count == 1)
        #expect(found[0].args["content"] as? String == #"Use <atem:parameter name="k"> tags."#)
        #expect(found[0].args.count == 1)
    }

    @Test("Without a schema the value is trimmed and guessed, as before schemas were read")
    func noSchemaGuesses() throws {
        let call = qwen3CoderCall(
            "Other",
            [("count", "5"), ("tags", #"["a","b"]"#), ("flag", "true"), ("text", "two words\n"), ("city", "  Paris  ")])
        let args = try onlyCall(in: call)
        #expect(args["count"] as? Int == 5)
        #expect(args["tags"] as? [String] == ["a", "b"])
        #expect(args["flag"] as? Bool == true)
        #expect(args["text"] as? String == "two words")
        #expect(args["city"] as? String == "Paris")
        // A known tool's undeclared parameter is guessed too.
        #expect(try onlyCall(in: qwen3CoderCall("Write", [("mode", "7")]))["mode"] as? Int == 7)
        let atem = """
            <atem:function_calls><atem:invoke name="Other">\
            <atem:parameter name="city">
              Paris
            </atem:parameter></atem:invoke></atem:function_calls>
            """
        let found = try calls(in: atem, format: .atem, open: "<atem:function_calls>", close: "</atem:function_calls>")
        #expect(found.first?.args["city"] as? String == "Paris")
    }

    @Test("A parameter with an anyOf choice that names no type, such as a $ref, is guessed")
    func refChoiceIsUnknown() throws {
        let schema = #"""
            {"type":"object","$defs":{"Address":{"type":"object","properties":{"city":{"type":"string"}}}},
             "properties":{"address":{"anyOf":[{"$ref":"#/$defs/Address"},{"type":"null"}]},
               "home":{"$ref":"#/$defs/Address"},"note":{"anyOf":[{"type":"string"},{"type":"null"}]}}}
            """#
        let types = ToolArgumentTypes(schemas: [(name: "t", parameters: jsonObject(schema))])
        #expect(types.types(ofParameter: "address", inTool: "t") == nil)
        #expect(types.types(ofParameter: "home", inTool: "t") == nil)
        #expect(types.types(ofParameter: "note", inTool: "t") == [.string, .null])
        let args = try onlyCall(in: qwen3CoderCall("t", [("address", #"{"city": "Paris"}"#)]), types: types)
        #expect((args["address"] as? [String: Any])?["city"] as? String == "Paris")
    }

    @Test("Each schema type converts, in vLLM's order when a parameter allows several")
    func schemaTypes() throws {
        let schema = #"""
            {"type":"object","properties":{
              "n":{"type":"integer"},"x":{"type":"number"},"o":{"type":"object"},"a":{"type":"array"},
              "maybe":{"type":["string","null"]},"either":{"anyOf":[{"type":"integer"},{"type":"string"}]},
              "level":{"enum":[1,2,3]},"mode":{"enum":["fast","slow"]}}}
            """#
        let types = ToolArgumentTypes(schemas: [(name: "t", parameters: jsonObject(schema))])
        #expect(types.types(ofParameter: "maybe", inTool: "t") == [.string, .null])
        #expect(types.types(ofParameter: "either", inTool: "t") == [.integer, .string])
        #expect(types.types(ofParameter: "level", inTool: "t") == [.integer])
        #expect(types.types(ofParameter: "mode", inTool: "t") == [.string])
        #expect(types.types(ofParameter: "missing", inTool: "t") == nil)
        #expect(types.types(ofParameter: "n", inTool: "other") == nil)

        let call = qwen3CoderCall(
            "t",
            [
                ("n", " 42 "), ("x", "2.5"), ("o", #"{"k": [1]}"#), ("a", "[1, 2]"), ("maybe", "null"),
                ("either", "abc"), ("level", "2"), ("mode", "7"),
            ])
        let args = try onlyCall(in: call, types: types)
        #expect(args["n"] as? Int == 42)
        #expect(args["x"] as? Double == 2.5)
        #expect((args["o"] as? [String: Any])?["k"] as? [Int] == [1])
        #expect(args["a"] as? [Int] == [1, 2])
        #expect(args["maybe"] is NSNull)
        #expect(args["either"] as? String == "abc")
        #expect(args["level"] as? Int == 2)
        #expect(args["mode"] as? String == "7")

        // Text that is not its type stays a string: an array for an object, a decimal for an integer, infinity.
        let wrong = try onlyCall(
            in: qwen3CoderCall("t", [("o", "[1]"), ("n", "1.5"), ("x", "1e400")]), types: types)
        #expect(wrong["o"] as? String == "[1]")
        #expect(wrong["n"] as? String == "1.5")
        #expect(wrong["x"] as? String == "1e400")
        // Hex is text for a number, as Python's float leaves it.
        let hex = try onlyCall(in: qwen3CoderCall("t", [("x", "0x10")]), types: types)
        #expect(hex["x"] as? String == "0x10")
    }

    @Test("Type names are read as vLLM reads them: trimmed, any case, with its aliases")
    func schemaTypeAliases() throws {
        let schema = #"""
            {"type":"object","properties":{"s":{"type":"str"},"i":{"type":" INT64 "},"f":{"type":"double"},
              "b":{"type":"bool"},"d":{"type":"dict"},"l":{"type":["list","null"]},"u":{"type":"uuid"}}}
            """#
        let types = ToolArgumentTypes(schemas: [(name: "t", parameters: jsonObject(schema))])
        #expect(types.types(ofParameter: "s", inTool: "t") == [.string])
        #expect(types.types(ofParameter: "i", inTool: "t") == [.integer])
        #expect(types.types(ofParameter: "f", inTool: "t") == [.number])
        #expect(types.types(ofParameter: "b", inTool: "t") == [.boolean])
        #expect(types.types(ofParameter: "d", inTool: "t") == [.object])
        #expect(types.types(ofParameter: "l", inTool: "t") == [.array, .null])
        #expect(types.types(ofParameter: "u", inTool: "t") == nil)
        let args = try onlyCall(in: qwen3CoderCall("t", [("s", "42"), ("b", "False")]), types: types)
        #expect(args["s"] as? String == "42")
        #expect(args["b"] as? Bool == false)
    }

    @Test("ATEM arguments follow the same rules")
    func atem() throws {
        let block = """
            <atem:function_calls>
            <atem:invoke name="Edit">
            <atem:parameter name="old_string">  a = 1
            </atem:parameter>
            <atem:parameter name="new_string">42</atem:parameter>
            <atem:parameter name="replace_all">False</atem:parameter>
            </atem:invoke>
            <atem:invoke name="Write">
            <atem:parameter name="file_path">/a.json</atem:parameter>
            <atem:parameter name="content">[1, 2]
            </atem:invoke>
            </atem:function_calls>
            """
        let found = try calls(
            in: block, format: .atem, open: "<atem:function_calls>", close: "</atem:function_calls>")
        try #require(found.count == 2)
        #expect(found[0].args["old_string"] as? String == "  a = 1")
        #expect(found[0].args["new_string"] as? String == "42")
        #expect(found[0].args["replace_all"] as? Bool == false)
        // The value with no </atem:parameter> ends at </atem:invoke>.
        #expect(found[1].args["file_path"] as? String == "/a.json")
        #expect(found[1].args["content"] as? String == "[1, 2]")
    }

    @Test("FM: a tool's GenerationSchema gives its parameter types")
    func generationSchema() throws {
        let root = DynamicGenerationSchema(
            name: "Arguments",
            properties: [
                .init(name: "command", schema: .init(type: String.self)),
                .init(name: "run_in_background", schema: .init(type: Bool.self), isOptional: true),
                .init(name: "timeout", schema: .init(type: Int.self), isOptional: true),
            ])
        let tool = Transcript.ToolDefinition(
            name: "Bash", description: "Run a command",
            parameters: try GenerationSchema(root: root, dependencies: []))
        let types = CoreAILanguageModel.CoreAIExecutor.toolArgumentTypes([.init(tool)])
        #expect(types.types(ofParameter: "command", inTool: "Bash") == [.string])
        #expect(types.types(ofParameter: "run_in_background", inTool: "Bash") == [.boolean])
        #expect(types.types(ofParameter: "timeout", inTool: "Bash") == [.integer])
    }

    @Test("onBlock sees each block's text as written, closed or not, and the calls read from it")
    func blockObserver() throws {
        let seen = Mutex<[ToolCallParser.Block]>([])
        var parser = ToolCallParser(
            format: .xmlFunction, argumentTypes: claudeCodeTypes,
            onBlock: { block in seen.withLock { $0.append(block) } })
        let first = "\n<function=Write>\n<parameter=content>\n7\n</function>\n"
        let cut = "\n<function=Bash>\n<parameter=command>\nls"
        _ = parser.consume("text <tool_call>" + first + "</tool_call> more <tool_call>" + cut)
        _ = parser.flush()
        let blocks = seen.withLock { $0 }
        try #require(blocks.count == 2)
        #expect(blocks[0].text == first)
        #expect(blocks[0].isClosed)
        guard case .toolCall(_, let name, let argsJSON) = try #require(blocks[0].calls.first) else {
            Issue.record("not a call")
            return
        }
        #expect(name == "Write")
        #expect(argsJSON == #"{"content":"7"}"#)
        #expect(blocks[1].text == cut)
        #expect(!blocks[1].isClosed)
        #expect(blocks[1].calls.isEmpty)
    }

    @Test("onBlock sees a bare <function=…> call, closed by </tool_call> or cut off by the end of the stream")
    func blockObserverBareFunction() throws {
        let seen = Mutex<[ToolCallParser.Block]>([])
        var parser = ToolCallParser(
            format: .xmlFunction, argumentTypes: claudeCodeTypes,
            onBlock: { block in seen.withLock { $0.append(block) } })
        let first = "<function=Write>\n<parameter=content>\n7\n</parameter>\n</function>\n"
        let cut = "<function=Bash>\n<parameter=command>\nls"
        _ = parser.consume("text\n" + first + "</tool_call>\n" + cut)
        _ = parser.flush()
        let blocks = seen.withLock { $0 }
        try #require(blocks.count == 2)
        #expect(blocks[0].text == first)
        #expect(blocks[0].isClosed)
        #expect(blocks[0].calls.count == 1)
        #expect(blocks[1].text == cut)
        #expect(!blocks[1].isClosed)
        #expect(blocks[1].calls.isEmpty)
    }

    @Test("onBlock: a newline-closed block the stream ends inside is not closed, and its call is read")
    func newlineClosedBlockAtEnd() throws {
        let seen = Mutex<[ToolCallParser.Block]>([])
        var parser = ToolCallParser(
            openMarker: "[TOOL_CALLS]", closeMarker: "\n", onBlock: { block in seen.withLock { $0.append(block) } })
        _ = parser.consume(#"[TOOL_CALLS][{"name":"f","arguments":{}}]\#n[TOOL_CALLS][{"name":"g","arguments":{}}]"#)
        _ = parser.flush()
        let blocks = seen.withLock { $0 }
        try #require(blocks.count == 2)
        #expect(blocks.map(\.isClosed) == [true, false])
        #expect(blocks.map(\.calls.count) == [1, 1])
    }
}
