// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

private func firstToolCall(_ events: [ToolCallParser.Event]) -> (name: String, args: String)? {
    for case .toolCall(_, let name, let args) in events { return (name, args) }
    return nil
}

/// A mock engine that keeps the prompt of each generation.
private final class PromptRecordingEngine: MockEngine, @unchecked Sendable {
    var prompts: [[TokenId]] = []

    override func generate(
        with input: [TokenId],
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        prompts.append(input)
        return try await super.generate(
            with: input, samplingConfiguration: samplingConfiguration, inferenceOptions: inferenceOptions)
    }
}

private func runParser(_ input: String, open: String, close: String, format: ToolCallParser.Format)
    -> [ToolCallParser.Event]
{
    var parser = ToolCallParser(openMarker: open, closeMarker: close, format: format)
    return parser.consume(input) + parser.flush()
}

@Suite("Tool-call dialects: Phi + Qwen3-Coder")
struct ToolCallDialectTests {
    // Phi emits JSON inside <|tool_call|> markers, which the detector must now recognize.
    @Test("detects the <|tool_call|> marker family (Phi)")
    func detectsPhiMarkers() {
        let tok = MockTokenizer(vocab: ["<|tool_call|>": 1, "<|/tool_call|>": 2])
        let d = detectToolCallFormat(using: tok)
        #expect(d?.openMarker == "<|tool_call|>")
        #expect(d?.closeMarker == "<|/tool_call|>")
        if case .json = d?.format {} else { Issue.record("expected .json format for Phi markers") }
        // Phi renders tools from the system message.
        #expect(d?.toolsInSystemMessage == true)
    }

    // Existing JSON <tool_call> detection must be unchanged (Qwen3).
    @Test("still detects <tool_call> as JSON (Qwen3 unaffected)")
    func detectsJSONMarkers() {
        let tok = MockTokenizer(vocab: ["<tool_call>": 1, "</tool_call>": 2])
        let d = detectToolCallFormat(using: tok)
        #expect(d?.openMarker == "<tool_call>")
        // Qwen3 uses top-level tools, not a system-message key.
        #expect(d?.toolsInSystemMessage == false)
    }

    // Tool injection is scoped to the Phi dialect via applyToolsToSystemMessage.
    @Test("applyToolsToSystemMessage attaches to an existing system message")
    func toolsAttachToExistingSystem() {
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "hi"],
            ["role": "user", "content": "q"],
        ]
        let out = applyToolsToSystemMessage(messages, toolsJSON: "[TOOLS]")
        #expect(out.count == 2)
        #expect((out[0]["role"] as? String) == "system")
        #expect((out[0]["tools"] as? String) == "[TOOLS]")
        #expect((out[0]["content"] as? String) == "hi")
    }

    @Test("applyToolsToSystemMessage attaches to a developer message passed to the template as it is")
    func toolsAttachToDeveloper() {
        let messages: [[String: any Sendable]] = [
            ["role": "developer", "content": "hi"],
            ["role": "user", "content": "q"],
        ]
        let out = applyToolsToSystemMessage(messages, toolsJSON: "[TOOLS]")
        #expect(out.count == 2)
        #expect((out[0]["tools"] as? String) == "[TOOLS]")
    }

    @Test("applyToolsToSystemMessage synthesizes a system message when none exists")
    func toolsSynthesizeSystem() {
        let messages: [[String: any Sendable]] = [["role": "user", "content": "q"]]
        let out = applyToolsToSystemMessage(messages, toolsJSON: "[TOOLS]")
        #expect(out.count == 2)
        #expect((out[0]["role"] as? String) == "system")
        #expect((out[0]["tools"] as? String) == "[TOOLS]")
        #expect((out[1]["role"] as? String) == "user")
    }

    // Shared guard: injects only when specs present and the dialect reads system-message tools.
    @Test("injectToolsIntoSystemMessageIfNeeded injects when flag + specs present")
    func injectHelperInjects() {
        let messages: [[String: any Sendable]] = [["role": "user", "content": "q"]]
        let specs: [[String: any Sendable]] = [
            ["type": "function", "function": ["name": "add", "description": "adds"]]
        ]
        let detection = ToolCallDetection(
            openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json,
            toolsInSystemMessage: true)
        let out = injectToolsIntoSystemMessageIfNeeded(messages, toolSpecs: specs, detection: detection)
        #expect(out.count == 2)
        #expect((out[0]["role"] as? String) == "system")
        #expect((out[0]["tools"] as? String) == toolsJSONForSystemMessage(specs))
    }

    @Test("injectToolsIntoSystemMessageIfNeeded is a no-op when flag false or specs nil")
    func injectHelperNoOp() {
        let messages: [[String: any Sendable]] = [["role": "user", "content": "q"]]
        let specs: [[String: any Sendable]] = [["type": "function", "function": ["name": "add"]]]
        // Flag false (Qwen3-style): untouched.
        let qwen = ToolCallDetection(
            openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json,
            toolsInSystemMessage: false)
        let outFlagFalse = injectToolsIntoSystemMessageIfNeeded(messages, toolSpecs: specs, detection: qwen)
        #expect(outFlagFalse.count == 1)
        #expect(outFlagFalse.first?["tools"] == nil)
        // No specs: untouched even when the flag is set.
        let phi = ToolCallDetection(
            openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json,
            toolsInSystemMessage: true)
        let outNoSpecs = injectToolsIntoSystemMessageIfNeeded(messages, toolSpecs: nil, detection: phi)
        #expect(outNoSpecs.count == 1)
        #expect(outNoSpecs.first?["tools"] == nil)
        // No detection: untouched.
        let outNoDetection = injectToolsIntoSystemMessageIfNeeded(messages, toolSpecs: specs, detection: nil)
        #expect(outNoDetection.count == 1)
    }

    // Qwen3-Coder XML function body via the explicit .xmlFunction format.
    @Test("parses Qwen3-Coder <function=…> XML (explicit format)")
    func parsesXMLFunctionExplicit() {
        let input =
            "<tool_call><function=add>"
            + "<parameter=a>1</parameter><parameter=b>2</parameter>"
            + "</function></tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .xmlFunction))
        #expect(call?.name == "add")
        #expect(call?.args == #"{"a":1,"b":2}"#)
    }

    // XML params must coerce to their JSON-schema types, not stringify.
    @Test("XML function params coerce numeric/bool/array (not stringified)")
    func xmlFunctionParamCoercion() {
        let input =
            "<tool_call><function=configure>"
            + "<parameter=count>5</parameter>"
            + "<parameter=ratio>1.5</parameter>"
            + "<parameter=enabled>true</parameter>"
            + "<parameter=tags>[\"a\",\"b\"]</parameter>"
            + "</function></tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .xmlFunction))
        #expect(call?.args == #"{"count":5,"enabled":true,"ratio":1.5,"tags":["a","b"]}"#)
    }

    // The model's own `arguments` text is what the client gets back, so the client's history matches what was
    // generated: key order, unescaped slashes and number spelling all survive.
    @Test("JSON arguments keep the model's key order, unescaped slashes and number spelling")
    func jsonArgumentsAsWritten() {
        let input =
            #"<tool_call>{"name": "edit", "arguments": {"path": "/a/b.py", "old": "x", "new": "y"}}</tool_call>"#
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.name == "edit")
        #expect(call?.args == #"{"path": "/a/b.py", "old": "x", "new": "y"}"#)

        let floats = #"<tool_call>{"name":"read","arguments":{"path":"a.py","offset":1.0,"limit":20}}</tool_call>"#
        let read = firstToolCall(runParser(floats, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(read?.args == #"{"path":"a.py","offset":1.0,"limit":20}"#)
    }

    // The model's text is found by the literal `"arguments":`, so these shapes fall back to re-encoding.
    @Test("Arguments the text can't give back are re-encoded: an escaped key, a key after arguments")
    func jsonArgumentsReencodedWhenTextIsAmbiguous() throws {
        for body in [
            #"{"name": "f", "\u0061rguments": {"b": 1, "a": "x/y"}}"#,
            #"{"name": "f", "arguments": {"b": 1, "a": "x/y"}, "id": "c1"}"#,
        ] {
            let call = firstToolCall(
                runParser("<tool_call>\(body)</tool_call>", open: "<tool_call>", close: "</tool_call>", format: .json))
            let actual = try JSONSerialization.jsonObject(with: Data((call?.args ?? "").utf8)) as? NSDictionary
            #expect(actual == ["b": 1, "a": "x/y"])
            #expect(call?.args.contains("x/y") == true)
        }
    }

    @Test("A trailing comma in the model's arguments is re-encoded as valid JSON")
    func jsonTrailingCommaReencoded() throws {
        let cases: [(body: String, expected: NSDictionary)] = [
            (#"{"name": "f", "arguments": {"path": "a.py",}}"#, ["path": "a.py"]),
            (#"{"name": "f", "arguments": {"xs": [1, 2,]}}"#, ["xs": [1, 2]]),
        ]
        for (body, expected) in cases {
            let call = firstToolCall(
                runParser("<tool_call>\(body)</tool_call>", open: "<tool_call>", close: "</tool_call>", format: .json))
            #expect(call?.args.range(of: #",\s*[}\]]"#, options: .regularExpression) == nil)
            let actual = try JSONSerialization.jsonObject(with: Data((call?.args ?? "").utf8)) as? NSDictionary
            #expect(actual == expected)
        }
    }

    @Test("The decoded-object check rejects a slice from a later key that contains \"arguments\"")
    func jsonArgumentsKeyContainingArguments() throws {
        let body = #"{"name": "f", "\u0061rguments": {"a": 1}, "x\"arguments": {"b": 2}}"#
        let call = firstToolCall(
            runParser("<tool_call>\(body)</tool_call>", open: "<tool_call>", close: "</tool_call>", format: .json))
        let actual = try JSONSerialization.jsonObject(with: Data((call?.args ?? "").utf8)) as? NSDictionary
        #expect(actual == ["a": 1])
    }

    @Test("A tool named arguments still gets its arguments as written")
    func jsonArgumentsWhenNameIsArguments() {
        let input = #"<tool_call>{"name": "arguments", "arguments": {"z": 1, "a": 2.0}}</tool_call>"#
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.args == #"{"z": 1, "a": 2.0}"#)
    }

    @Test("A repeated arguments key is re-encoded from the decoded value")
    func jsonRepeatedArgumentsKeyReencoded() throws {
        let body = #"{"name": "f", "arguments": {"a": 1}, "arguments": {"b": 2}}"#
        let input = "<tool_call>\(body)</tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        let whole = try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
        let expected = whole?["arguments"] as? NSDictionary
        let actual = try JSONSerialization.jsonObject(with: Data((call?.args ?? "").utf8)) as? NSDictionary
        #expect(actual != nil && actual == expected)
    }

    // Foundation keeps a repeated key's first value and Python's json its last, so the text the client gets back
    // must not repeat a key: it is re-encoded from the value the server decoded.
    @Test("A key repeated inside the arguments is re-encoded, at any depth and however it is escaped")
    func jsonRepeatedInnerKeyReencoded() throws {
        let cases: [(arguments: String, expected: NSDictionary)] = [
            (#"{"a": 1, "a": 2}"#, ["a": 1]),
            (#"{"p": {"x": "/1", "x": "/2"}}"#, ["p": ["x": "/1"]]),
            (#"{"q": [{"k": 1, "k": 2}]}"#, ["q": [["k": 1]]]),
            (#"{"a": 1, "\u0061": 2}"#, ["a": 1]),
        ]
        for (arguments, expected) in cases {
            for body in [
                #"{"name": "f", "arguments": \#(arguments)}"#, #"[{"name": "f", "arguments": \#(arguments)}]"#,
            ] {
                let call = firstToolCall(
                    runParser(
                        "<tool_call>\(body)</tool_call>", open: "<tool_call>", close: "</tool_call>", format: .json))
                let args = try #require(call?.args)
                #expect(!ToolCallParser.hasRepeatedKey(args), "\(body)")
                let actual = try JSONSerialization.jsonObject(with: Data(args.utf8)) as? NSDictionary
                #expect(actual == expected, "\(body)")
            }
        }

        let quoted = #"{"name": "f", "arguments": "{\"a\": 1, \"a\": 2}"}"#
        let call = firstToolCall(
            runParser("<tool_call>\(quoted)</tool_call>", open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.args == #"{"a":1}"#)
    }

    @Test("The same key in sibling objects, or key-like strings in values, are not repeats")
    func jsonSiblingKeysKeptAsWritten() {
        for arguments in [
            #"{"x": {"a": 1}, "y": {"a": 2}}"#,
            #"{"a": ["a", "a"], "b": "a\": 1, \"a"}"#,
            #"{"xs": [{"k": 1}, {"k": 2}]}"#,
        ] {
            let input = #"<tool_call>{"name": "f", "arguments": \#(arguments)}</tool_call>"#
            let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
            #expect(call?.args == arguments)
        }
    }

    // Array elements aren't split out of the text, so each call's arguments are re-encoded.
    @Test("A Mistral array re-encodes each call's arguments, with slashes unescaped")
    func jsonArrayArgumentsReencoded() throws {
        let input = #"[{"name":"b","arguments":{"z":1,"a":"/x"}},{"name":"c","arguments":{"k":2.0}}]"#
        let calls = ToolCallParser.parseJSONToolCalls(from: input).compactMap { event -> (String, String)? in
            if case .toolCall(_, let name, let args) = event { return (name, args) }
            return nil
        }
        #expect(calls.count == 2)
        #expect(calls.first?.0 == "b")
        let first = try JSONSerialization.jsonObject(with: Data((calls.first?.1 ?? "").utf8)) as? NSDictionary
        #expect(first == ["z": 1, "a": "/x"])
        #expect(calls.first?.1.contains("/x") == true)
        #expect(calls.last?.0 == "c")
    }

    // A decimal too large for Double used to coerce to infinity, and serializing it raised an
    // uncaught NSException that ended the process. It must stay a string instead.
    @Test("XML function param out of Double range stays a string")
    func xmlFunctionParamOutOfRangeStaysString() {
        let input =
            "<tool_call><function=configure>"
            + "<parameter=big>1.5e400</parameter>"
            + "<parameter=ratio>1.5</parameter>"
            + "</function></tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.name == "configure")
        #expect(call?.args == #"{"big":"1.5e400","ratio":1.5}"#)
    }

    @Test("XML function params that are not JSON number literals stay strings")
    func xmlFunctionParamNonJSONNumbersStayStrings() {
        let input =
            "<tool_call><function=lookup>"
            + "<parameter=zip>02134</parameter>"
            + "<parameter=offset>+5</parameter>"
            + "<parameter=half>.5</parameter>"
            + "<parameter=whole>5.</parameter>"
            + "<parameter=count>-3</parameter>"
            + "<parameter=ratio>0.25</parameter>"
            + "</function></tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .xmlFunction))
        #expect(
            call?.args == #"{"count":-3,"half":".5","offset":"+5","ratio":0.25,"whole":"5.","zip":"02134"}"#)
    }

    // JSON-first routing: a JSON call whose argument text contains `<function=` must parse as
    // JSON, not be misrouted to the XML fallback.
    @Test("JSON call with <function= in arg text parses as JSON (not misrouted)")
    func jsonArgContainingFunctionTagNotMisrouted() {
        let input = #"<tool_call>{"name":"write","arguments":{"code":"<function=foo>"}}</tool_call>"#
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.name == "write")
        #expect(call?.args == #"{"code":"<function=foo>"}"#)
    }

    // Qwen3-Coder shares Qwen3's <tool_call> markers, so it is detected as .json; the JSON
    // parser must fall back to XML rather than dropping the call.
    @Test("JSON path falls back to XML for <function=…> bodies (Qwen3-Coder)")
    func jsonFallsBackToXML() {
        let input = "<tool_call><function=lookup><parameter=q>swift</parameter></function></tool_call>"
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.name == "lookup")
        #expect(call?.args == #"{"q":"swift"}"#)
    }

    // The plain JSON body must still parse (Qwen3 regression guard).
    @Test("JSON <tool_call>{…} still parses (Qwen3 regression)")
    func jsonStillParses() {
        let input = #"<tool_call>{"name":"add","arguments":{"a":1}}</tool_call>"#
        let call = firstToolCall(runParser(input, open: "<tool_call>", close: "</tool_call>", format: .json))
        #expect(call?.name == "add")
        #expect(call?.args == #"{"a":1}"#)
    }

    // A string `arguments` passes through decoded, and a call with none gets `{}`.
    @Test("A string arguments value passes through decoded, and missing arguments are {}")
    func nonObjectArguments() {
        let none = #"<tool_call>{"name":"ls"}</tool_call>"#
        #expect(firstToolCall(runParser(none, open: "<tool_call>", close: "</tool_call>", format: .json))?.args == "{}")
        let string = #"<tool_call>{"name":"cd","arguments":"/a/b"}</tool_call>"#
        #expect(
            firstToolCall(runParser(string, open: "<tool_call>", close: "</tool_call>", format: .json))?.args
                == "/a/b")
    }

    // toolsJSONForSystemMessage serializes with sorted keys so server and FM paths match.
    @Test("toolsJSONForSystemMessage serializes tool specs with sorted keys")
    func toolsJSONSortedKeys() {
        let specs: [[String: any Sendable]] = [
            ["type": "function", "function": ["name": "add", "description": "adds"]]
        ]
        let json = toolsJSONForSystemMessage(specs)
        #expect(json == #"[{"function":{"description":"adds","name":"add"},"type":"function"}]"#)
    }

    // FM path: a Phi-style detection folds tools into a synthesized system message.
    @Test("FM makeTokens injects tools into the system message for Phi")
    func fmInjectsToolsForPhi() throws {
        let tok = CapturingTokenizer()
        let detection = ToolCallDetection(
            openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json,
            toolsInSystemMessage: true)
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [.prompt(makePrompt("hi"))],
            using: tok,
            tools: [makeToolDef()],
            toolCallDetection: detection)
        let system = tok.capturedMessages.first { ($0["role"] as? String) == "system" }
        #expect(system != nil)
        #expect((system?["tools"] as? String) == toolsJSONForSystemMessage(tok.capturedTools ?? []))
        #expect(tok.capturedTools?.isEmpty == false)
    }

    // FM path: a Qwen3-style detection leaves tools at the top level only.
    @Test("FM makeTokens keeps tools top-level for Qwen3")
    func fmTopLevelForQwen3() throws {
        let tok = CapturingTokenizer()
        let detection = ToolCallDetection(
            openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json,
            toolsInSystemMessage: false)
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [.prompt(makePrompt("hi"))],
            using: tok,
            tools: [makeToolDef()],
            toolCallDetection: detection)
        let system = tok.capturedMessages.first { ($0["role"] as? String) == "system" }
        #expect(system == nil)
        #expect(tok.capturedTools?.isEmpty == false)
    }

    // FM path: a reasoning effort reaches the template as `additionalContext`.
    @Test("FM makeTokens threads a reasoning effort into additionalContext")
    func fmThreadsReasoningEffort() throws {
        let tok = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [.prompt(makePrompt("hi"))],
            using: tok,
            reasoningEffort: "high")
        #expect((tok.capturedAdditionalContext?["reasoning_effort"] as? String) == "high")
        #expect((tok.capturedAdditionalContext?["enable_thinking"] as? Bool) == true)
    }

    // FM path: "none" disables thinking and omits reasoning_effort.
    @Test("FM makeTokens maps none to enable_thinking false")
    func fmThreadsNoneReasoning() throws {
        let tok = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [.prompt(makePrompt("hi"))],
            using: tok,
            reasoningEffort: "none")
        #expect((tok.capturedAdditionalContext?["enable_thinking"] as? Bool) == false)
        #expect(tok.capturedAdditionalContext?["reasoning_effort"] == nil)
    }

    // FM path: no reasoning effort passes no additionalContext.
    @Test("FM makeTokens passes nil additionalContext without a reasoning effort")
    func fmNoReasoningNoContext() throws {
        let tok = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [.prompt(makePrompt("hi"))],
            using: tok)
        #expect(tok.capturedAdditionalContext == nil)
    }

    // FM path: a past call and its result reach a template that drops them as the server writes them.
    @Test("FM makeTokens writes a past call and its result as the server does")
    func fmToolHistoryMatchesServer() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let detection = ToolHistoryTemplates.detection
        let toolHistory = ToolHistoryRendering.resolve(mode: .auto, tokenizer: tokenizer, detection: detection)
        let call = Transcript.ToolCall(
            id: "c1", toolName: "get_weather", arguments: try GeneratedContent(json: #"{"city":"Paris"}"#))
        let output = Transcript.ToolOutput(
            id: "c1", toolName: "get_weather", segments: [.text(Transcript.TextSegment(content: "18C, sunny"))])
        let tokens = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [
                .prompt(makePrompt("What's the weather in Paris?")), .toolCalls(Transcript.ToolCalls([call])),
                .toolOutput(output),
            ],
            using: tokenizer,
            toolCallDetection: detection,
            toolHistory: toolHistory)
        #expect(
            tokenizer.decode(tokens: tokens) == """
                <|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n\
                <|im_start|>assistant\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\
                <|im_end|>\n<|im_start|>user\n<tool_response>\n18C, sunny\n</tool_response><|im_end|>\n
                """)
    }

    // FM wiring: the model's resolved rendering reaches the session's prompt.
    @Test("An FM session writes a past call in markers with the model's tool history")
    func fmSessionUsesModelToolHistory() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let directory = FileManager.default.temporaryDirectory.appending(
            path: "ToolCallDialectTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let metadata = """
            {"metadata_version": "0.2", "kind": "llm", "name": "scripted", "assets": {"main": "model.aimodel"},
             "language": {"tokenizer": "scripted", "vocab_size": 1000, "max_context_length": 4096}}
            """
        try metadata.write(to: directory.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        let bundle = try LanguageModelBundle(at: directory)
        let configuration = CoreAILanguageModel.CoreAIExecutor.Configuration(
            url: directory, variant: nil, kvCacheStrategy: .auto, modelIdentifier: bundle.name,
            samplingConfig: .greedy, vocabSize: bundle.vocabSize, prefillChunkSize: nil,
            prefillChunkThreshold: nil)
        let engine = PromptRecordingEngine(tokens: [49], vocabSize: nil)
        let resources = ModelResources { engine }
        ModelResources.register(resources, for: configuration)
        let model = CoreAILanguageModel(
            configuration: configuration, bundle: bundle, tokenizer: tokenizer, resources: resources,
            maxWhitespaceCount: nil)
        #expect(model.toolHistory.mode == .markersAndResponse)

        let call = Transcript.ToolCall(
            id: "c1", toolName: "get_weather", arguments: try GeneratedContent(json: #"{"city":"Paris"}"#))
        let output = Transcript.ToolOutput(
            id: "c1", toolName: "get_weather", segments: [.text(Transcript.TextSegment(content: "18C, sunny"))])
        let transcript = Transcript(entries: [
            .prompt(makePrompt("What's the weather in Paris?")), .toolCalls(Transcript.ToolCalls([call])),
            .toolOutput(output),
        ])
        let session = LanguageModelSession(model: model, transcript: transcript)
        _ = try await session.respond(to: "Thanks", options: GenerationOptions(maximumResponseTokens: 1))
        let prompt = tokenizer.decode(tokens: (engine.prompts.last ?? []).map { Int($0) })
        #expect(prompt.contains("<tool_call>") && prompt.contains("<tool_response>"))
    }

    // FM's off switch: `.template` leaves a past call and its result to the template.
    @Test("FM makeTokens with the template rendering leaves past calls and results to the template")
    func fmToolHistoryOff() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let call = Transcript.ToolCall(
            id: "c1", toolName: "get_weather", arguments: try GeneratedContent(json: #"{"city":"Paris"}"#))
        let output = Transcript.ToolOutput(
            id: "c1", toolName: "get_weather", segments: [.text(Transcript.TextSegment(content: "18C, sunny"))])
        let tokens = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [
                .prompt(makePrompt("What's the weather in Paris?")), .toolCalls(Transcript.ToolCalls([call])),
                .toolOutput(output),
            ],
            using: tokenizer,
            toolCallDetection: ToolHistoryTemplates.detection,
            toolHistory: .template)
        let prompt = tokenizer.decode(tokens: tokens)
        #expect(!prompt.contains("<tool_call>") && !prompt.contains("<tool_response>"))
        #expect(prompt.contains("18C, sunny"))
    }

    @Test("FM makeTokens writes a past call before tools are injected into a new system message")
    func fmToolHistoryBeforeToolInjection() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCallsWithSystem, tokens: ["<|tool_call|>", "<|/tool_call|>"])
        let phi = ToolCallDetection(
            openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json, toolsInSystemMessage: true)
        let toolHistory = ToolHistoryRendering.resolve(mode: .markers, tokenizer: tokenizer, detection: phi)
        let call = Transcript.ToolCall(
            id: "c1", toolName: "get_weather", arguments: try GeneratedContent(json: #"{"city":"Paris"}"#))
        let output = Transcript.ToolOutput(
            id: "c1", toolName: "get_weather", segments: [.text(Transcript.TextSegment(content: "18C, sunny"))])
        let tokens = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [
                .prompt(makePrompt("What's the weather in Paris?")), .toolCalls(Transcript.ToolCalls([call])),
                .toolOutput(output),
            ],
            using: tokenizer,
            tools: [makeToolDef()],
            toolCallDetection: phi,
            toolHistory: toolHistory)
        #expect(
            tokenizer.decode(tokens: tokens).contains(
                "<|im_start|>assistant\n<|tool_call|>\n{\"name\": \"get_weather\""))
    }

    private func makePrompt(_ text: String) -> Transcript.Prompt {
        Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: text))])
    }

    private func makeToolDef() -> Transcript.ToolDefinition {
        let schema = try! GenerationSchema(
            root: DynamicGenerationSchema(name: "args", properties: []), dependencies: [])
        return Transcript.ToolDefinition(name: "lookup", description: "look things up", parameters: schema)
    }

    @Test("parseJSONToolCalls reads one call, an array of calls, and nothing from a truncated or non-call reply")
    func jsonToolCallsReads() {
        func calls(_ json: String) -> [(name: String, args: String)] {
            ToolCallParser.parseJSONToolCalls(from: json).compactMap { event in
                if case .toolCall(_, let name, let args) = event { return (name, args) }
                return nil
            }
        }
        let one = calls(#"{"name":"get_weather","arguments":{"city":"Paris"}}"#)
        #expect(one.count == 1 && one[0].name == "get_weather" && one[0].args == #"{"city":"Paris"}"#)

        let two = calls(#"[{"name":"a","arguments":{}},{"name":"b","arguments":{"x":1}}]"#)
        #expect(two.map(\.name) == ["a", "b"])

        let noArguments = calls(#"{"name":"f"}"#)
        #expect(noArguments.count == 1 && noArguments[0].args == "{}")

        #expect(calls(#"{"name":"f","argu"#).isEmpty)
        #expect(calls(#""hello""#).isEmpty)
    }

    @Test("openMarkerTokenId is the marker's one vocabulary id, and nil for a marker written as several tokens")
    func openMarkerTokenIdLookup() {
        let qwen = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)
        let tokenizer = MockTokenizer(vocab: ["<tool_call>": 7, "</tool_call>": 8])
        #expect(qwen.openMarkerTokenId(in: tokenizer) == 7)

        // `<function=` is written as several tokens: no single id to ban.
        let xml = ToolCallDetection(openMarker: "<function=", closeMarker: "</function>", format: .json)
        #expect(xml.openMarkerTokenId(in: tokenizer) == nil)
    }
}
