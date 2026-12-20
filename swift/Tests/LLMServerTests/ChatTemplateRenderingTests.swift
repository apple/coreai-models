// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("A chat request through a real chat template")
struct ChatTemplateRenderingTests {
    /// Writes tools and each past call's `function` with `tojson` (as Mistral's template does), and
    /// each argument one by one (as Qwen3.5's does).
    private static let template = """
        {%- if tools %}[TOOLS]{{ tools | tojson }}
        {% endif -%}
        {%- for m in messages -%}
        {%- if m.tool_calls -%}
        {%- for tc in m.tool_calls %}[CALL]{{ tc.function | tojson }}{% for k, v in tc.function.arguments|items %}<{{ k }}={{ v }}>{% endfor %}
        {% endfor -%}
        {%- else %}[{{ m.role }}]{{ m.content }}
        {% endif -%}
        {%- endfor -%}
        """

    /// The prompt llm-server sends for `requestJSON`, as text.
    private func render(_ requestJSON: String) async throws -> String {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(requestJSON.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = try tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: nil)
        return tokenizer.decode(tokens: tokens)
    }

    @Test("Tools and a past call render as Python's Jinja2 does with the same values")
    func toolsAndPastCall() async throws {
        let request = #"""
            {"model": "m",
             "messages": [
               {"role": "user", "content": "Find files"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "search", "arguments": "{\"query\": \"files\", \"limit\": 3}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}],
             "tools": [{"type": "function", "function": {"name": "search", "description": "Find files",
               "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 2.5}}}}}]}
            """#
        // The schema's `minimum` an integer, not 1.0; the call's function name first; its arguments
        // an object, keys sorted as swift-jinja decodes a `Value`. Jinja2 renders exactly this for the
        // same template, given those values.
        #expect(
            try await render(request) == """
                [TOOLS][{"function": {"description": "Find files", "name": "search", "parameters": \
                {"properties": {"limit": {"maximum": 2.5, "minimum": 1, "type": "integer"}}, "type": "object"}}, \
                "type": "function"}]
                [user]Find files
                [CALL]{"name": "search", "arguments": {"limit": 3, "query": "files"}}<limit=3><query=files>[tool]a.txt

                """)
    }

    @Test(
        "reasoning_effort none reaches the template only as enable_thinking, with the messages as sent",
        arguments: [
            (
                #"[{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}]"#,
                "[system]Be brief\n[user]Hi\n"
            ),
            (#"[{"role": "user", "content": "Hi"}]"#, "[user]Hi\n"),
        ])
    func reasoningEffortNoneLeavesMessagesAsSent(messagesJSON: String, expectedMessages: String) async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}
            {% endfor -%}
            thinking={{ enable_thinking }}
            """
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"model": "m", "messages": \#(messagesJSON)}"#.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = try tokenizeMessages(
            request.messages, reasoningEffort: "none", tokenizer: tokenizer, toolCallDetection: nil)
        #expect(tokenizer.decode(tokens: tokens) == expectedMessages + "thinking=false")
    }

    @Test("A request the chat template refuses with raise_exception is a 400 with its message, not a plain-text prompt")
    func templateFailureIsBadRequest() async throws {
        // As Qwen4's template does for a reasoning_effort it does not know.
        let template = """
            {%- if reasoning_effort == 'off' %}{{ raise_exception('Unknown reasoning_effort: off') }}{% endif -%}
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}
            """
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"model": "m", "messages": [{"role": "user", "content": "Hi"}]}"#.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)

        let rendered = try tokenizeMessages(
            request.messages, reasoningEffort: "low", tokenizer: tokenizer, toolCallDetection: nil)
        #expect(tokenizer.decode(tokens: rendered) == "[user]Hi")

        let error = #expect(throws: ServerError.self) {
            try tokenizeMessages(request.messages, reasoningEffort: "off", tokenizer: tokenizer, toolCallDetection: nil)
        }
        #expect(error?.isBadRequest == true)
        #expect(error?.localizedDescription == "the chat template refused the request: Unknown reasoning_effort: off")
    }

    @Test("Tool call IDs reach a Mistral [TOOL_CALLS] template as the 9 alphanumeric characters it requires")
    func mistralToolCallIds() async throws {
        // Mistral-7B-Instruct-v0.3's check, on both a past call and its result.
        let template = """
            {%- for m in messages -%}
            {%- if m.tool_calls -%}
            {%- for tc in m.tool_calls -%}
            {%- if tc.id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}{% endif -%}
            [CALL {{ tc.id }}]
            {%- endfor -%}
            {%- elif m.role == 'tool' -%}
            {%- if m.tool_call_id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}{% endif -%}
            [RESULT {{ m.tool_call_id }}]{{ m.content }}
            {%- else %}[{{ m.role }}]{{ m.content }}{% endif -%}
            {%- endfor -%}
            """
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(
                #"""
                {"model": "m", "messages": [
                  {"role": "user", "content": "Weather?"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "call_ab12cd34", "type": "function",
                    "function": {"name": "weather", "arguments": "{}"}}]},
                  {"role": "tool", "tool_call_id": "call_ab12cd34", "content": "sunny"}]}
                """#.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let mistral = ToolCallDetection(openMarker: "[TOOL_CALLS]", closeMarker: "\n", format: .json)
        let tokens = try tokenizeMessages(request.messages, tokenizer: tokenizer, toolCallDetection: mistral)
        #expect(tokenizer.decode(tokens: tokens) == "[user]Weather?[CALL lab12cd34][RESULT lab12cd34]sunny")
    }

    @Test("templateCallId maps IDs to 9 alphanumeric characters for [TOOL_CALLS] only")
    func templateCallIdMapping() {
        let mistral = ToolCallDetection(openMarker: "[TOOL_CALLS]", closeMarker: "\n", format: .json)
        #expect(mistral.templateCallId("call_ab12cd34") == "lab12cd34")
        #expect(mistral.templateCallId("Ab3dE6gH9") == "Ab3dE6gH9")
        #expect(mistral.templateCallId("x-1") == "0000000x1")
        let qwen = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)
        #expect(qwen.templateCallId("call_ab12cd34") == "call_ab12cd34")
    }
}
