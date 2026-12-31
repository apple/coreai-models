// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreGraphics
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

    @Test("FM makeTokens passes each turn's reasoning to the template apart from its content")
    func fmPassesReasoningHistory() throws {
        func segments(_ text: String) -> [Transcript.Segment] {
            text.isEmpty ? [] : [.text(Transcript.TextSegment(content: text))]
        }
        func reasoning(_ text: String) -> Transcript.Entry {
            .reasoning(Transcript.Reasoning(segments: segments(text)))
        }
        func response(_ text: String) -> Transcript.Entry {
            .response(Transcript.Response(assetIDs: [], segments: segments(text)))
        }
        let call = Transcript.ToolCall(id: "c1", toolName: "lookup", arguments: try GeneratedContent(json: "{}"))
        let output = Transcript.ToolOutput(id: "c1", toolName: "lookup", segments: segments("ok"))
        let tok = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [
                .prompt(makePrompt("one")), reasoning("cut off"),
                .prompt(makePrompt("two")), reasoning("check "), reasoning("first"), response(""),
                .toolCalls(Transcript.ToolCalls([call])), .toolOutput(output),
                reasoning("answer"), response("Done"), response("More"),
            ],
            using: tok)
        #expect(
            tok.capturedMessages.map { $0["role"] as? String }
                == ["user", "user", "assistant", "tool", "assistant", "assistant"])
        #expect(
            tok.capturedMessages.map { $0["reasoning_content"] as? String }
                == [nil, nil, "check first", nil, "answer", nil])
        #expect(
            tok.capturedMessages.map { $0["content"] as? String } == ["one", "two", "", "ok", "Done", "More"])
        #expect(tok.capturedMessages[2]["tool_calls"] != nil)
    }

    @Test("FM makeTokens leaves out reasoning it cannot read")
    func fmSkipsUnreadableReasoning() throws {
        let context = try #require(
            CGContext(
                data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let image = Transcript.Segment.attachment(.init(content: .image(.init(try #require(context.makeImage())))))
        let tok = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [
                .prompt(makePrompt("one")),
                .reasoning(Transcript.Reasoning(segments: [.text(.init(content: "look")), image])),
                .response(Transcript.Response(assetIDs: [], segments: [.text(.init(content: "Done"))])),
            ],
            using: tok)
        #expect(tok.capturedMessages.map { $0["content"] as? String } == ["one", "Done"])
        #expect(tok.capturedMessages[1]["reasoning_content"] == nil)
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
