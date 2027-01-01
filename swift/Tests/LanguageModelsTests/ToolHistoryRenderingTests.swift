// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// Chat templates for the tool-history tests, written on one line so their newlines are the `\n` escapes.
enum ToolHistoryTemplates {
    /// Drops `tool_calls` and renders role `tool` as a user turn, as SmolLM3's template does.
    static let dropsCalls =
        "{% for m in messages %}{% set c = m.content if m.content is string else '' %}"
        + "{% if m.role == 'user' or m.role == 'tool' %}<|im_start|>user\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ c }}<|im_end|>\n{% endif %}{% endfor %}"

    /// Renders each past call but renders role `tool` as a plain user turn.
    static let rendersCallsToolAsUser =
        "{% for m in messages %}{% set c = m.content if m.content is string else '' %}"
        + "{% if m.role == 'user' or m.role == 'tool' %}<|im_start|>user\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ c }}"
        + "{% for tc in m.tool_calls or [] %}<tool_call>\n{{ tc.function | tojson }}\n</tool_call>{% endfor %}"
        + "<|im_end|>\n{% endif %}{% endfor %}"

    /// Drops `tool_calls` and renders role `tool` as its own turn.
    static let dropsCallsToolTurn =
        "{% for m in messages %}{% set c = m.content if m.content is string else '' %}"
        + "{% if m.role == 'user' %}<|im_start|>user\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'tool' %}<|im_start|>tool\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ c }}<|im_end|>\n{% endif %}{% endfor %}"

    /// `dropsCalls` with `<tool_response>` in fixed text, which is not a wrap.
    static let dropsCallsMarkerInPreamble =
        "Results arrive as <tool_response>...</tool_response>.\n" + dropsCalls

    /// `dropsCalls` plus a system turn, for dialects that inject tools into the system message.
    static let dropsCallsWithSystem =
        "{% for m in messages %}{% set c = m.content if m.content is string else '' %}"
        + "{% if m.role == 'system' %}<|im_start|>system\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'user' or m.role == 'tool' %}<|im_start|>user\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ c }}<|im_end|>\n{% endif %}{% endfor %}"

    /// Renders each past call and wraps each tool result, as Qwen's template does.
    static let rendersHistory =
        "{% for m in messages %}{% if m.role == 'assistant' and m.tool_calls %}<|im_start|>assistant\n"
        + "{% for tc in m.tool_calls %}<tool_call>\n{{ tc.function | tojson }}\n</tool_call>{% endfor %}<|im_end|>\n"
        + "{% elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
        + "{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}"

    /// Fails on a tool result, so the probe cannot render.
    static let throwsOnToolResult =
        "{% for m in messages %}{% if m.role == 'tool' %}{{ raise_exception('no tools') }}{% endif %}"
        + "{{ m.content }}{% endfor %}"

    static let callMarkers = ["<tool_call>", "</tool_call>"]
    static let responseMarkers = ["<tool_response>", "</tool_response>"]
    static let detection = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)

    /// The tokenizer for `template`, with `tokens` as one-token vocabulary entries.
    static func tokenizer(_ template: String, tokens: [String]) async throws -> any Tokenizer {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template, additionalSpecialTokens: tokens)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try await AutoTokenizer.from(modelFolder: directory)
    }
}

@Suite("Tool history rendering")
struct ToolHistoryRenderingTests {
    private let callPair = MarkerPair(open: "<tool_call>", close: "</tool_call>")
    private let responsePair = MarkerPair(open: "<tool_response>", close: "</tool_response>")

    private var rendering: ToolHistoryRendering {
        ToolHistoryRendering(callMarkers: callPair, responseMarkers: responsePair, summary: "test")
    }

    // MARK: - pythonStyleJSON

    @Test("pythonStyleJSON re-spaces like json.dumps and keeps key order and string bytes")
    func pythonStyleJSONSpacing() {
        #expect(ToolHistoryRendering.pythonStyleJSON(#"{"path":"a.py"}"#) == #"{"path": "a.py"}"#)
        #expect(
            ToolHistoryRendering.pythonStyleJSON(#"{"a":{"b":[1,2]},"c":"x, y: z"}"#)
                == #"{"a": {"b": [1, 2]}, "c": "x, y: z"}"#)
        #expect(ToolHistoryRendering.pythonStyleJSON(#"{"q":"say \"hi\", ok"}"#) == #"{"q": "say \"hi\", ok"}"#)
        #expect(ToolHistoryRendering.pythonStyleJSON(#"{ "a" : 1 }"#) == #"{"a": 1}"#)
        #expect(ToolHistoryRendering.pythonStyleJSON("{}") == "{}")
    }

    // A `"` followed by a combining mark, ZWJ or emoji modifier is one `Character` but two scalars.
    @Test("pythonStyleJSON keeps strings that start with a combining mark, ZWJ or skin-tone modifier intact")
    func pythonStyleJSONCombiningMarks() {
        for mark in ["\u{0301}", "\u{200D}", "\u{1F3FD}", "\u{FE0F}"] {
            let json = "{\"q\":\"\(mark)x, y\",\"n\":1}"
            #expect(ToolHistoryRendering.pythonStyleJSON(json) == "{\"q\": \"\(mark)x, y\", \"n\": 1}")
        }
    }

    // MARK: - callText

    @Test("callText writes a call between the markers, arguments in Python's spacing")
    func callTextFormat() {
        #expect(
            rendering.callText(name: "read", arguments: #"{"path":"a.py"}"#)
                == "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.py\"}}\n</tool_call>")
        #expect(
            rendering.callText(name: "read", arguments: "")
                == "<tool_call>\n{\"name\": \"read\", \"arguments\": {}}\n</tool_call>")
        #expect(
            rendering.callText(name: "read", arguments: "not json")
                == "<tool_call>\n{\"name\": \"read\", \"arguments\": \"not json\"}\n</tool_call>")
        #expect(ToolHistoryRendering.template.callText(name: "read", arguments: "{}") == nil)
    }

    // MARK: - apply

    private func call(_ name: String, _ arguments: String) -> [(name: String, arguments: String)] {
        [(name: name, arguments: arguments)]
    }

    @Test("apply moves a past call into empty assistant content and drops tool_calls")
    func applyMovesCall() {
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "hi"],
            ["role": "assistant", "content": "", "tool_calls": ["stands in for a template value"]],
            ["role": "tool", "tool_call_id": "c1", "content": "18C, sunny"],
        ]
        let out = rendering.apply(messages, calls: [1: call("read", #"{"path":"a.py"}"#)])
        #expect(out[1]["tool_calls"] == nil)
        #expect(
            out[1]["content"] as? String
                == "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.py\"}}\n</tool_call>")
    }

    @Test("apply keeps assistant text and puts the call on the next line")
    func applyKeepsText() {
        let messages: [[String: any Sendable]] = [
            ["role": "assistant", "content": "I'll read it.", "tool_calls": ["x"]]
        ]
        let out = rendering.apply(messages, calls: [0: call("read", "{}")])
        #expect(
            out[0]["content"] as? String
                == "I'll read it.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {}}\n</tool_call>")
    }

    @Test("apply joins two calls in one assistant turn with a newline")
    func applyTwoCalls() {
        let messages: [[String: any Sendable]] = [["role": "assistant", "content": "", "tool_calls": ["x"]]]
        let out = rendering.apply(
            messages, calls: [0: [(name: "a", arguments: "{}"), (name: "b", arguments: #"{"x":1}"#)]])
        #expect(
            out[0]["content"] as? String
                == "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n"
                + "<tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": 1}}\n</tool_call>")
    }

    @Test("apply appends the call as a text part when the assistant content is a parts array")
    func applyPartsContent() {
        let parts: [[String: any Sendable]] = [["type": "text", "text": "I'll read it."]]
        let messages: [[String: any Sendable]] = [["role": "assistant", "content": parts, "tool_calls": ["x"]]]
        let out = rendering.apply(messages, calls: [0: call("read", "{}")])
        let content = out[0]["content"] as? [[String: any Sendable]]
        #expect(content?.count == 2)
        #expect(content?.last?["type"] as? String == "text")
        #expect(
            content?.last?["text"] as? String
                == "<tool_call>\n{\"name\": \"read\", \"arguments\": {}}\n</tool_call>")
    }

    @Test("apply wraps a tool result in the response markers")
    func applyWrapsResult() {
        let messages: [[String: any Sendable]] = [["role": "tool", "tool_call_id": "c1", "content": "18C, sunny"]]
        let out = rendering.apply(messages, calls: [:])
        #expect(out[0]["content"] as? String == "<tool_response>\n18C, sunny\n</tool_response>")
        #expect(out[0]["tool_call_id"] as? String == "c1")
    }

    @Test("apply wraps a tool result whose content is a parts array")
    func applyWrapsPartsResult() throws {
        let parts: [[String: any Sendable]] = [["type": "text", "text": "18C"]]
        let messages: [[String: any Sendable]] = [["role": "tool", "tool_call_id": "c1", "content": parts]]
        let out = rendering.apply(messages, calls: [:])
        let content = try #require(out[0]["content"] as? [[String: any Sendable]])
        #expect(content.map { $0["text"] as? String } == ["<tool_response>\n", "18C", "\n</tool_response>"])
    }

    @Test("apply keeps consecutive tool results as separate turns, each wrapped")
    func applyKeepsConsecutiveResults() {
        let messages: [[String: any Sendable]] = [
            ["role": "assistant", "content": "", "tool_calls": ["x"]],
            ["role": "tool", "tool_call_id": "c1", "content": "a.txt"],
            ["role": "tool", "tool_call_id": "c2", "content": "b.txt"],
        ]
        let out = rendering.apply(messages, calls: [0: [(name: "ls", arguments: "{}"), (name: "ls", arguments: "{}")]])
        #expect(out.count == 3)
        #expect(out[1]["tool_call_id"] as? String == "c1")
        #expect(out[1]["content"] as? String == "<tool_response>\na.txt\n</tool_response>")
        #expect(out[2]["tool_call_id"] as? String == "c2")
        #expect(out[2]["content"] as? String == "<tool_response>\nb.txt\n</tool_response>")
    }

    @Test("The template rendering leaves messages untouched")
    func templateIsIdentity() {
        let messages: [[String: any Sendable]] = [
            ["role": "assistant", "content": "", "tool_calls": ["x"]],
            ["role": "tool", "tool_call_id": "c1", "content": "18C, sunny"],
        ]
        let out = ToolHistoryRendering.template.apply(messages, calls: [0: call("read", "{}")])
        #expect(out.count == 2)
        #expect(out[0]["tool_calls"] != nil)
        #expect(out[0]["content"] as? String == "")
        #expect(out[1]["content"] as? String == "18C, sunny")
    }

    // MARK: - resolve

    @Test("auto on a template that drops calls, with the one-token pair, is markers plus response")
    func autoSmolWithPair() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .auto, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(resolved.callMarkers == callPair)
        #expect(resolved.responseMarkers == responsePair)
        #expect(
            resolved.summary
                == "auto -> markers,response (template drops tool_calls; role tool renders as user; "
                + "<tool_response> is one token)")
    }

    // Only the measured case rewrites: a template that drops calls is not enough without the one-token pair.
    @Test("auto without the measured case is the template")
    func autoSmolWithoutPair() async throws {
        // The second case is the Phi-4-mini shape: drops calls, `<|tool_call|>` markers, no one-token response pair.
        let cases: [(tokens: [String], detection: ToolCallDetection)] = [
            (ToolHistoryTemplates.callMarkers, ToolHistoryTemplates.detection),
            (
                ["<|tool_call|>", "<|/tool_call|>", "<|tool_response|>"],
                ToolCallDetection(
                    openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json,
                    toolsInSystemMessage: true)
            ),
        ]
        for (tokens, detection) in cases {
            let tokenizer = try await ToolHistoryTemplates.tokenizer(ToolHistoryTemplates.dropsCalls, tokens: tokens)
            let resolved = ToolHistoryRendering.resolve(mode: .auto, tokenizer: tokenizer, detection: detection)
            #expect(!resolved.rewritesAnything)
            #expect(resolved.summary.hasPrefix("auto -> template ("))
            #expect(resolved.summary.contains("no one-token <tool_response>"))

            // The explicit mode still writes the model's markers, for a measurement.
            let markers = ToolHistoryRendering.resolve(mode: .markers, tokenizer: tokenizer, detection: detection)
            #expect(markers.mode == .markers)
        }
    }

    @Test("mode is the resolved mode, never auto")
    func resolvedModeName() {
        #expect(ToolHistoryRendering.template.mode == .template)
        #expect(ToolHistoryRendering(callMarkers: callPair, responseMarkers: nil, summary: "").mode == .markers)
        #expect(ToolHistoryRendering(callMarkers: nil, responseMarkers: responsePair, summary: "").mode == .response)
        #expect(rendering.mode == .markersAndResponse)
    }

    @Test(
        "auto stays template when any one guard fails",
        arguments: [ToolHistoryTemplates.rendersCallsToolAsUser, ToolHistoryTemplates.dropsCallsToolTurn])
    func autoStaysTemplate(template: String) async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            template, tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .auto, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(!resolved.rewritesAnything)
    }

    @Test("A <tool_response> in fixed template text is not a wrap")
    func fixedMarkerTextIsNotAWrap() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCallsMarkerInPreamble,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let auto = ToolHistoryRendering.resolve(
            mode: .auto, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(auto.callMarkers == callPair && auto.responseMarkers == responsePair)
        let response = ToolHistoryRendering.resolve(
            mode: .response, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(response.responseMarkers == responsePair)
    }

    @Test("Mistral-style and missing JSON call markers are never written, in auto or explicit markers")
    func noCallMarkersWithoutJSONPair() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let mistral = ToolCallDetection(openMarker: "[TOOL_CALLS]", closeMarker: "\n", format: .json)
        let atem = ToolCallDetection(openMarker: "<atem:invoke", closeMarker: "</atem:invoke>", format: .atem)
        let detections: [ToolCallDetection?] = [mistral, atem, nil]
        for detection in detections {
            for mode in [ToolHistoryMode.auto, .markers] {
                let resolved = ToolHistoryRendering.resolve(mode: mode, tokenizer: tokenizer, detection: detection)
                #expect(resolved.callMarkers == nil)
            }
            let markers = ToolHistoryRendering.resolve(mode: .markers, tokenizer: tokenizer, detection: detection)
            #expect(markers.summary.contains("no JSON tool-call markers"))
        }
    }

    @Test("auto on a template that renders history itself (Qwen style) is the template")
    func autoQwenIsTemplate() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.rendersHistory,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .auto, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(!resolved.rewritesAnything)
        #expect(resolved.summary.hasPrefix("auto -> template ("))
    }

    @Test("auto on a template that fails to render is the template, with the failure in the summary")
    func autoProbeFailure() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.throwsOnToolResult,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .auto, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(resolved.summary.hasPrefix("auto -> template (probe failed"))
        #expect(!resolved.rewritesAnything)
    }

    @Test("auto with no tool-call detection is the template")
    func autoWithoutDetection() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(mode: .auto, tokenizer: tokenizer, detection: nil)
        #expect(!resolved.rewritesAnything)
    }

    @Test("Explicit modes write what they name")
    func explicitModes() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.dropsCalls,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let detection = ToolHistoryTemplates.detection
        let template = ToolHistoryRendering.resolve(mode: .template, tokenizer: tokenizer, detection: detection)
        #expect(template.callMarkers == nil && template.responseMarkers == nil)
        #expect(template.summary.hasPrefix("template -> template ("))

        let markers = ToolHistoryRendering.resolve(mode: .markers, tokenizer: tokenizer, detection: detection)
        #expect(markers.callMarkers == callPair && markers.responseMarkers == nil)

        let response = ToolHistoryRendering.resolve(mode: .response, tokenizer: tokenizer, detection: detection)
        #expect(response.callMarkers == nil && response.responseMarkers == responsePair)

        let both = ToolHistoryRendering.resolve(mode: .markersAndResponse, tokenizer: tokenizer, detection: detection)
        #expect(both.callMarkers == callPair && both.responseMarkers == responsePair)
    }

    @Test("An explicit markers mode warns when the template already renders the calls")
    func explicitMarkersWarnsOnQwen() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.rendersHistory,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .markers, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(resolved.callMarkers == callPair)
        #expect(resolved.summary.contains("warning: the template also renders tool_calls"))
    }

    @Test("An explicit response mode leaves results to a template that already wraps them")
    func explicitResponseOnWrappingTemplate() async throws {
        let tokenizer = try await ToolHistoryTemplates.tokenizer(
            ToolHistoryTemplates.rendersHistory,
            tokens: ToolHistoryTemplates.callMarkers + ToolHistoryTemplates.responseMarkers)
        let resolved = ToolHistoryRendering.resolve(
            mode: .response, tokenizer: tokenizer, detection: ToolHistoryTemplates.detection)
        #expect(resolved.responseMarkers == nil)
        #expect(resolved.summary.contains("the template already wraps tool results"))
    }
}
