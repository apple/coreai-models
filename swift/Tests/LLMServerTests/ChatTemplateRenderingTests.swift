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
        let tokens = try tokenizeMessages(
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
        // The schema's `minimum` an integer, not 1.0, and the tools' keys sorted: this request is
        // decoded without its text. The call's function name first; its arguments an object, keys in
        // the client's order. Jinja2 renders exactly this for the same template, given those values.
        #expect(
            try await render(request) == """
                [TOOLS][{"function": {"description": "Find files", "name": "search", "parameters": \
                {"properties": {"limit": {"maximum": 2.5, "minimum": 1, "type": "integer"}}, "type": "object"}}, \
                "type": "function"}]
                [user]Find files
                [CALL]{"name": "search", "arguments": {"query": "files", "limit": 3}}<query=files><limit=3>[tool]a.txt

                """)
    }

    @Test("Assistant reasoning reaches the template separately from content and tool calls")
    func assistantReasoningHistory() async throws {
        let request = #"""
            {"messages": [
              {"role": "user", "content": "Hi", "reasoning_content": "ignored"},
              {"role": "Assistant", "content": "Hello", "reasoning_content": "greet"},
              {"role": "user", "content": "Run it"},
              {"role": "assistant", "content": null, "reasoning_content": "check first",
               "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "ok"},
              {"role": "assistant", "content": "Done", "reasoning_content": null}]}
            """#
        let template = """
            {%- for m in messages -%}
            [{{ m.role }}]
            {%- if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{% endif -%}
            {{ m.content }}
            {%- if m.tool_calls %}<call>{{ m.tool_calls[0].function.name }}</call>{% endif -%}
            {%- endfor -%}
            """
        #expect(
            try await render(request, template: template)
                == "[user]Hi[assistant]<think>greet</think>Hello[user]Run it"
                + "[assistant]<think>check first</think><call>run</call>[tool]ok[assistant]Done")
        // A template that ignores reasoning must still see only the answer in content.
        #expect(
            try await render(request, template: "{% for m in messages %}{{ m.content }}{% endfor %}")
                == "HiHelloRun itokDone")
    }

    @Test("Assistant reasoning_content must be a string or null")
    func malformedAssistantReasoning() {
        let request = #"{"messages":[{"role":"assistant","content":"Hi","reasoning_content":[]}]}"#
        #expect(throws: DecodingError.self) {
            try ChatCompletionRequest(json: Data(request.utf8))
        }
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
        // swift-jinja 3 prints a boolean as Python Jinja does.
        #expect(tokenizer.decode(tokens: tokens) == expectedMessages + "thinking=False")
    }

    @Test("Tools decoded with the request's text render in the client's key order, as apply_chat_template does")
    func toolsInTheClientsOrder() async throws {
        let body = #"""
            {"model": "m", "messages": [{"role": "user", "content": "Find files"}],
             "tools": [
               {"type": "function", "function": {"name": "search", "description": "Find files", "strict": true,
                 "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 2.5, "default": 1.0}}}}},
               {"type": "function", "function": {"name": "now"}}]}
            """#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = try tokenizeMessages(
            request.messages, tools: request.tools, reasoningEffort: "low", tokenizer: tokenizer,
            toolCallDetection: nil)
        #expect(
            tokenizer.decode(tokens: tokens) == """
                [TOOLS][{"type": "function", "function": {"name": "search", "description": "Find files", "strict": true, \
                "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, \
                "maximum": 2.5, "default": 1.0}}}}}, {"type": "function", "function": {"name": "now", "description": ""}}]
                [user]Find files

                """)
    }

    @Test("A template that reads the tools from the system message gets them in the client's key order too")
    func toolsInTheSystemMessage() async throws {
        let body = #"""
            {"model": "m", "messages": [{"role": "user", "content": "Hi"}],
             "tools": [{"type": "function", "function": {"name": "get_weather", "parameters":
               {"type": "object", "properties": {"unit": {"type": "string"}, "city": {"type": "string"}}}}}]}
            """#
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: "{% for message in messages %}{% if message['tools'] %}{{ message['tools'] }}{% endif %}"
                + "[{{ message['role'] }}]{{ message['content'] }}{% endfor %}")
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let phi = ToolCallDetection(
            openMarker: "<|tool_call|>", closeMarker: "<|/tool_call|>", format: .json, toolsInSystemMessage: true)
        func prompt(_ request: ChatCompletionRequest) throws -> String {
            tokenizer.decode(
                tokens: try tokenizeMessages(
                    request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: phi))
        }

        #expect(
            try prompt(ChatCompletionRequest(json: Data(body.utf8)))
                == #"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","#
                + #""properties":{"unit":{"type":"string"},"city":{"type":"string"}}},"description":""}}]"#
                + "[system][user]Hi")
        // Without the request's text the keys are sorted, as the forced schema then has them.
        #expect(
            try prompt(JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8)))
                == #"[{"function":{"description":"","name":"get_weather","parameters":{"properties":"#
                + #"{"city":{"type":"string"},"unit":{"type":"string"}},"type":"object"}},"type":"function"}]"#
                + "[system][user]Hi")
    }

    @Test(
        "A null description becomes an empty one, null parameters are left out; a repeated key falls back to the decoded tools"
    )
    func toolsDefaultedAndRefused() async throws {
        #expect(
            try await renderWithSource(
                #"[{"function": {"description": null, "name": "a"}, "type": "function",}]"#)
                    == """
                    [TOOLS][{"function": {"description": "", "name": "a"}, "type": "function"}]
                    [user]Hi

                    """)
        #expect(
            try await renderWithSource(
                #"[{"type": "function", "function": {"name": "a", "parameters": null, "description": "d"}}]"#)
                    == """
                    [TOOLS][{"type": "function", "function": {"name": "a", "description": "d"}}]
                    [user]Hi

                    """)
        // Both tools fall back, not just the one whose text can't be used.
        #expect(
            try await renderWithSource(
                #"""
                [{"type": "function", "function": {"name": "b", "parameters": {"x": 1, "x": 1}}},
                 {"type": "function", "function": {"name": "a"}}]
                """#)
                    == """
                    [TOOLS][{"function": {"description": "", "name": "b", "parameters": {"x": 1}}, "type": "function"}, \
                    {"function": {"description": "", "name": "a"}, "type": "function"}]
                    [user]Hi

                    """)
    }

    /// The prompt for one user message and `tools`, decoded with the request's text as the server does.
    private func renderWithSource(_ tools: String) async throws -> String {
        let body = #"{"messages": [{"role": "user", "content": "Hi"}], "tools": \#(tools)}"#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = try tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: nil)
        return tokenizer.decode(tokens: tokens)
    }

    @Test(
        "Past arguments keep the client's key order and number kinds; a repeated key or no JSON is read as before",
        arguments: [
            (
                #"{\"z\": 1.0, \"a\": [2, {\"y\": null, \"b\": true}]}"#,
                #"{"z": 1.0, "a": [2, {"y": null, "b": true}]}"#
            ),
            (#"{\"z\": 1, \"a\": 2, \"z\": 1}"#, #"{"a": 2, "z": 1}"#),
            ("not json", #""not json""#),
            ("", "{}"),
            ("[3, 1]", "[3, 1]"),
        ])
    func pastArguments(arguments: String, rendered: String) async throws {
        let template =
            "{% for m in messages %}{% for tc in m.tool_calls %}{{ tc.function.arguments | tojson }}{% endfor %}"
            + "{% endfor %}"
        let request = #"""
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
              "function": {"name": "search", "arguments": "\#(arguments)"}}]}]}
            """#
        #expect(try await render(request, template: template) == rendered)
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

    private func errorDetail(_ error: ServerError) throws -> [String: Any] {
        let data = try JSONEncoder().encode(chatErrorBody(error))
        let object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        return try #require(object["error"] as? [String: Any])
    }

    @Test("input_audio content part is rejected with HTTP 400 before queueing, naming type and message index")
    func inputAudioContentPartRefused() async throws {
        let body = #"""
            {"messages":[
              {"role":"user","content":[{"type":"text","text":"first"}]},
              {"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}
            ]}
            """#
        let state = try await Self.makeState(maxQueueDepth: 0)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }

        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8))
        #expect(try await handleChatCompletion(request, state: state).status == .badRequest)

        let error = await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state)
        }
        let thrown = try #require(error)
        #expect(thrown.isBadRequest)
        let detail = try errorDetail(thrown)
        #expect(detail["type"] as? String == "invalid_request_error")
        let message = try #require(detail["message"] as? String)
        #expect(message.contains("messages[1]"))
        #expect(message.contains("'input_audio'"))
    }

    @Test(
        "Unsupported and misspelled content part types are rejected with type and zero-based message index",
        arguments: ["file", "video_url", "textt", "image"])
    func unsupportedContentPartTypesRefused(partType: String) async throws {
        let body = #"{"messages":[{"role":"user","content":[{"type":"\#(partType)"}]}]}"#
        let state = try await Self.makeState(maxQueueDepth: 1)
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8))

        #expect(try await handleChatCompletion(request, state: state).status == .badRequest)

        let error = await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: request, state: state)
        }
        let thrown = try #require(error)
        #expect(thrown.isBadRequest)
        let detail = try errorDetail(thrown)
        #expect(detail["type"] as? String == "invalid_request_error")
        let message = try #require(detail["message"] as? String)
        #expect(message.contains("messages[0]"))
        #expect(message.contains("'\(partType)'"))
    }

    @Test("Valid text and image_url content parts pass validation and render unchanged")
    func validContentPartsAccepted() async throws {
        let objectURL = try ImageInputTests.pngURL(width: 1)
        let stringURL = try ImageInputTests.pngURL(width: 2)
        let body = #"""
            {"messages":[
              {"role":"user","content":[{"type":"text","text":"hello"}]},
              {"role":"user","content":[
                {"type":"text","text":"look"},
                {"type":"image_url","image_url":{"url":"\#(objectURL)"}},
                {"type":"text","text":"and"},
                {"type":"image_url","image_url":"\#(stringURL)"}
              ]}
            ]}
            """#
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8))
        try checkContentParts(request)
        #expect(request.messages[0].content.textContent == "hello")
        #expect(request.messages[1].content.imageDataURLs == [objectURL, stringURL])

        let textOnly = #"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#
        #expect(try await render(textOnly) == "[user]hello\n")

        let state = try await ImageInputTests.makeState(
            engine: StubImageEngine(), template: ImageInputTests.partsTemplate)
        let prompt = try await makeChatPrompt(request, reasoningEffort: nil, state: state, sessionID: "s")
        let image = Int(ImageInputTests.imageTokenId)
        #expect(prompt.tokens.split { $0 != image }.map(\.count) == [2, 3])
        #expect(state.tokenizer.decode(tokens: prompt.tokens.filter { $0 != image }) == "[user]hello[user]lookand")
        #expect(try #require(prompt.images).joined.tokenCount == 5)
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
