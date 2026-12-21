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

    /// Renders `developer` as it is and ends a message with `<|eom|>` when the next one has the same
    /// role, else `<|eot|>`: the role and end-token logic of a chat template that knows `developer`,
    /// trimmed.
    private static let developerTemplate = """
        {%- for message in messages -%}
        {%- set role = message['role'] -%}
        {%- set end_token = '<|eom|>' if (not loop.last and messages[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}
        {{- '<|start|>' + role + '<|message|>' + message['content'] + end_token -}}
        {%- endfor -%}
        """

    /// The prompt llm-server sends for `requestJSON`, as text.
    private func render(
        _ requestJSON: String, template: String = Self.template, reasoningEffort: String? = nil,
        templateKnowsDeveloperRole: Bool = false
    ) async throws -> String {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(requestJSON.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = tokenizeMessages(
            request.messages, tools: request.tools, reasoningEffort: reasoningEffort, tokenizer: tokenizer,
            toolCallDetection: nil, templateKnowsDeveloperRole: templateKnowsDeveloperRole)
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
        let tokens = tokenizeMessages(
            request.messages, reasoningEffort: "none", tokenizer: tokenizer, toolCallDetection: nil)
        // swift-jinja 3 prints a boolean as Python Jinja does.
        #expect(tokenizer.decode(tokens: tokens) == expectedMessages + "thinking=False")
    }

    private static let developerRequest = #"""
        {"model": "m", "messages": [
           {"role": "developer", "content": "Be terse."},
           {"role": "user", "content": "Hi"}]}
        """#

    @Test("A developer message renders as a system message")
    func developerRendersAsSystem() async throws {
        #expect(
            try await render(Self.developerRequest) == """
                [system]Be terse.
                [user]Hi

                """)
    }

    @Test("Reasoning effort none leaves a developer message as sent, with no extra system message")
    func developerWithReasoningEffortNone() async throws {
        #expect(
            try await render(Self.developerRequest, reasoningEffort: "none") == """
                [system]Be terse.
                [user]Hi

                """)
    }

    @Test("Roles match in any case: System and DEVELOPER render as system")
    func rolesIgnoreCase() async throws {
        let request = #"""
            {"model": "m", "messages": [
               {"role": "System", "content": "Be terse."},
               {"role": "DEVELOPER", "content": "Use lists."},
               {"role": "User", "content": "Hi"}]}
            """#
        #expect(
            try await render(request) == """
                [system]Be terse.
                [system]Use lists.
                [user]Hi

                """)
    }

    @Test("A template that knows developer gets it as it is, and the message before keeps its end token")
    func developerPassesThrough() async throws {
        let request = #"""
            {"model": "m", "messages": [
               {"role": "system", "content": "Be terse."},
               {"role": "user", "content": "Hi"},
               {"role": "system", "content": "Use lists."},
               {"role": "Developer", "content": "Cite sources."},
               {"role": "user", "content": "Go"}]}
            """#
        let head = "<|start|>system<|message|>Be terse.<|eot|><|start|>user<|message|>Hi<|eot|>"
        let tail = "<|start|>user<|message|>Go<|eot|>"
        #expect(
            try await render(request, template: Self.developerTemplate, templateKnowsDeveloperRole: true)
                == head + "<|start|>system<|message|>Use lists.<|eot|>"
                + "<|start|>developer<|message|>Cite sources.<|eot|>" + tail)
        // As system, the developer message would end "Use lists." with <|eom|>.
        #expect(
            try await render(request, template: Self.developerTemplate)
                == head + "<|start|>system<|message|>Use lists.<|eom|>"
                + "<|start|>system<|message|>Cite sources.<|eot|>" + tail)
    }

    @Test("Reasoning effort none leaves a developer message a template knows as sent")
    func passedDeveloperWithReasoningEffortNone() async throws {
        #expect(
            try await render(
                Self.developerRequest, template: Self.developerTemplate, reasoningEffort: "none",
                templateKnowsDeveloperRole: true)
                == "<|start|>developer<|message|>Be terse.<|eot|><|start|>user<|message|>Hi<|eot|>")
    }

    @Test("The chat template source is read from chat_template.jinja, else tokenizer_config.json")
    func chatTemplateSource() throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.template)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(LanguageConfig.chatTemplateSource(in: directory) == Self.template)
        try Self.developerTemplate.write(
            to: directory.appending(path: "chat_template.jinja"), atomically: true, encoding: .utf8)
        #expect(LanguageConfig.chatTemplateSource(in: directory) == Self.developerTemplate)
    }

    private static func makeState(maxQueueDepth: Int) async throws -> ServerState {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: maxQueueDepth)
        return ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
    }

    private static let unknownRoleRequest =
        #"{"messages":[{"role":"function","content":"x"},{"role":"user","content":"hi"}]}"#

    @Test("A message with an unknown role is a bad request")
    func unknownRoleRefused() async throws {
        let state = try await Self.makeState(maxQueueDepth: 1)
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.unknownRoleRequest.utf8))
        let error = await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state)
        }
        #expect(error?.isBadRequest == true)
        #expect(error?.localizedDescription.contains("'function'") == true)
    }

    @Test("An unknown role is a 400 before the request waits for a slot, not a 429 when the queue is full")
    func unknownRoleRefusedBeforeQueueing() async throws {
        let state = try await Self.makeState(maxQueueDepth: 0)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }
        let refused = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.unknownRoleRequest.utf8))
        #expect(try await handleChatCompletion(refused, state: state).status == .badRequest)
        let valid = try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"messages":[{"role":"user","content":"hi"}]}"#.utf8))
        #expect(try await handleChatCompletion(valid, state: state).status == .tooManyRequests)
    }
}
