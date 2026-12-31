// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import NIOCore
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
            request.messages, tools: request.tools, reasoningEffort: reasoningEffort ?? request.reasoningEffort,
            chatTemplateKwargs: request.chatTemplateKwargs, tokenizer: tokenizer, toolCallDetection: nil,
            templateKnowsDeveloperRole: templateKnowsDeveloperRole)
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

    @Test("chat_template_kwargs enable_thinking false reaches the template as a Boolean false")
    func chatTemplateKwargsEnableThinkingFalse() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}
            {% endfor -%}
            {%- if enable_thinking %}thinking=on{% else %}thinking=off{% endif %}\
            ({{ enable_thinking }})
            """
        let withFalse = #"""
            {"model": "m", "messages": [{"role": "user", "content": "Hello"}],
             "chat_template_kwargs": {"enable_thinking": false}}
            """#
        #expect(try await render(withFalse, template: template) == "[user]Hello\nthinking=off(False)")

        // Empty object and missing field preserve existing behavior (enable_thinking unset).
        let withEmpty =
            #"{"model": "m", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {}}"#
        let withoutKwargs = #"{"model": "m", "messages": [{"role": "user", "content": "Hello"}]}"#
        #expect(try await render(withEmpty, template: template) == "[user]Hello\nthinking=off()")
        #expect(try await render(withoutKwargs, template: template) == "[user]Hello\nthinking=off()")
    }

    @Test("Matching reasoning_effort and chat_template_kwargs render consistently without duplication")
    func matchingReasoningEffortAndChatTemplateKwargs() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}
            {% endfor -%}
            thinking={{ enable_thinking }}|\
            effort={% if reasoning_effort %}{{ reasoning_effort }}{% else %}unset{% endif %}
            """
        let noneMatch = #"""
            {"model": "m", "messages": [{"role": "user", "content": "Hi"}],
             "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": false}}
            """#
        #expect(try await render(noneMatch, template: template) == "[user]Hi\nthinking=False|effort=unset")

        let highMatch = #"""
            {"model": "m", "messages": [{"role": "user", "content": "Hi"}],
             "reasoning_effort": "high",
             "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"}}
            """#
        #expect(try await render(highMatch, template: template) == "[user]Hi\nthinking=True|effort=high")

        let state = try await Self.makeState(maxQueueDepth: 1)
        let noneResponse = try await handleChatCompletionsFromBody(body: ByteBuffer(string: noneMatch), state: state)
        #expect(noneResponse.status == .ok)
        let highResponse = try await handleChatCompletionsFromBody(body: ByteBuffer(string: highMatch), state: state)
        #expect(highResponse.status == .ok)
    }

    @Test("Conflicting reasoning_effort and chat_template_kwargs return HTTP 400 before queueing")
    func conflictingReasoningEffortAndChatTemplateKwargs() async throws {
        let state = try await Self.makeState(maxQueueDepth: 0)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }

        let conflicts = [
            #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","#
                + #""chat_template_kwargs":{"enable_thinking":false}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none","#
                + #""chat_template_kwargs":{"enable_thinking":true}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","#
                + #""chat_template_kwargs":{"reasoning_effort":"low"}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none","#
                + #""chat_template_kwargs":{"reasoning_effort":"high"}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","#
                + #""chat_template_kwargs":{"enable_thinking":"true"}}"#,
        ]
        for body in conflicts {
            let response = try await handleChatCompletionsFromBody(body: ByteBuffer(string: body), state: state)
            #expect(response.status == .badRequest)
            let request = try ChatCompletionRequest(json: Data(body.utf8))
            await #expect(throws: ServerError.self) {
                _ = try await prepareStreaming(chatRequest: request, state: state)
            }
        }
    }

    @Test("Invalid chat_template_kwargs structures return HTTP 400")
    func invalidChatTemplateKwargsStructures() async throws {
        let state = try await Self.makeState(maxQueueDepth: 1)
        let invalidBodies = [
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":"false"}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":123}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":true}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":["enable_thinking"]}"#,
        ]
        for body in invalidBodies {
            let response = try await handleChatCompletionsFromBody(body: ByteBuffer(string: body), state: state)
            #expect(response.status == .badRequest)
        }
    }

    @Test("Nested JSON values in chat_template_kwargs are preserved into the template context")
    func nestedChatTemplateKwargs() async throws {
        let template = """
            {{ label }}|{{ count }}|{{ ratio }}|{{ flag }}|\
            {{ items | tojson }}|{{ nested.mode }}|{{ nested.limits | tojson }}
            """
        let requestJSON = #"""
            {
              "model": "m",
              "messages": [{"role": "user", "content": "Hi"}],
              "chat_template_kwargs": {
                "label": "fast",
                "count": 3,
                "ratio": 0.5,
                "flag": true,
                "items": ["a", 2, false],
                "nested": {
                  "mode": "strict",
                  "limits": {"max": 10, "min": 1}
                }
              }
            }
            """#
        #expect(
            try await render(requestJSON, template: template)
                == #"fast|3|0.5|True|["a", 2, false]|strict|{"max": 10, "min": 1}"#)
    }

    @Test("Server default reasoning_effort does not conflict with per-request chat_template_kwargs")
    func serverDefaultWithChatTemplateKwargs() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}
            |thinking={{ enable_thinking }}|\
            effort={% if reasoning_effort %}{{ reasoning_effort }}{% else %}unset{% endif %}
            """
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: "high", supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let body = #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        let prepared = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        let prompt = state.tokenizer.decode(tokens: prepared.promptTokensInt32.map(Int.init))
        #expect(prompt == "[user]Hi|thinking=False|effort=unset")

        let noKwargs = try ChatCompletionRequest(json: Data(#"{"messages":[{"role":"user","content":"Hi"}]}"#.utf8))
        let defaultPrepared = try await prepareStreaming(chatRequest: noKwargs, state: state, streaming: false)
        let defaultPrompt = state.tokenizer.decode(tokens: defaultPrepared.promptTokensInt32.map(Int.init))
        #expect(defaultPrompt == "[user]Hi|thinking=True|effort=high")

        let unrelatedBody = #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"tag":"x"}}"#
        let unrelatedReq = try ChatCompletionRequest(json: Data(unrelatedBody.utf8))
        let unrelatedPrepared = try await prepareStreaming(chatRequest: unrelatedReq, state: state, streaming: false)
        let unrelatedPrompt = state.tokenizer.decode(tokens: unrelatedPrepared.promptTokensInt32.map(Int.init))
        #expect(unrelatedPrompt == "[user]Hi|thinking=True|effort=high")
    }

    @Test("Reserved keys in chat_template_kwargs return HTTP 400 before queueing")
    func reservedKeysInChatTemplateKwargs() async throws {
        let state = try await Self.makeState(maxQueueDepth: 0)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }

        let reservedBodies: [(String, String)] = [
            (
                "messages",
                #"{"messages":[{"role":"user","content":"Hi"}],"#
                    + #""chat_template_kwargs":{"messages":[{"role":"system","content":"override"}]}}"#
            ),
            (
                "tools",
                #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"tools":[]}}"#
            ),
            (
                "add_generation_prompt",
                #"{"messages":[{"role":"user","content":"Hi"}],"#
                    + #""chat_template_kwargs":{"add_generation_prompt":false}}"#
            ),
        ]
        for (key, body) in reservedBodies {
            let response = try await handleChatCompletionsFromBody(body: ByteBuffer(string: body), state: state)
            #expect(response.status == .badRequest)
            let request = try ChatCompletionRequest(json: Data(body.utf8))
            let error = await #expect(throws: ServerError.self) {
                _ = try await prepareStreaming(chatRequest: request, state: state)
            }
            #expect(error?.isBadRequest == true)
            #expect(error?.localizedDescription.contains("'\(key)'") == true)
        }
    }

    @Test("Null values in chat_template_kwargs return HTTP 400 before queueing")
    func nullValuesInChatTemplateKwargs() async throws {
        let state = try await Self.makeState(maxQueueDepth: 0)
        let held = try await state.acquireAccess(lane: .batched)
        defer { held.release() }

        let nullBodies: [(String, String)] = [
            (
                "custom_value",
                #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"custom_value":null}}"#
            ),
            (
                "enable_thinking",
                #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":null}}"#
            ),
            (
                "items",
                #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"items":[1,null]}}"#
            ),
            (
                "nested",
                #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"nested":{"inner":null}}}"#
            ),
        ]
        for (key, body) in nullBodies {
            let response = try await handleChatCompletionsFromBody(body: ByteBuffer(string: body), state: state)
            #expect(response.status == .badRequest)
            let request = try ChatCompletionRequest(json: Data(body.utf8))
            let error = await #expect(throws: ServerError.self) {
                _ = try await prepareStreaming(chatRequest: request, state: state)
            }
            #expect(error?.isBadRequest == true)
            #expect(error?.localizedDescription.contains("'\(key)'") == true)
        }
    }

    @Test("Schema-constrained output keeps thinking disabled even with chat_template_kwargs")
    func constrainedOutputDisablesThinkingOverChatTemplateKwargs() async throws {
        let template = """
            {%- if enable_thinking %}<think>\n{% endif -%}\
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}\
            |thinking={{ enable_thinking }}|custom={{ custom }}|\
            effort={% if reasoning_effort %}{{ reasoning_effort }}{% else %}unset{% endif %}
            """
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: ["<think>", "</think>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let body = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_object"},
             "chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"high","custom":"ok"}}
            """#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        let prepared = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        let prompt = state.tokenizer.decode(tokens: prepared.promptTokensInt32.map(Int.init))
        #expect(prompt == "[user]Hi|thinking=False|custom=ok|effort=unset")
        #expect(!prepared.promptOpensReasoning)
    }

    @Test("Schema-constrained output rejects alternative thinking kwargs that open reasoning")
    func constrainedOutputRejectsAlternativeThinkingKwargs() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}\
            |thinking={{ thinking }}|custom={{ custom }}\
            {%- if thinking %}<think>\n{% endif -%}
            """
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: ["<think>", "</think>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let rejectedBody = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_object"},
             "chat_template_kwargs":{"thinking":true,"custom":"ok"}}
            """#
        let rejectedResponse = try await handleChatCompletionsFromBody(
            body: ByteBuffer(string: rejectedBody), state: state)
        #expect(rejectedResponse.status == .badRequest)
        let rejectedRequest = try ChatCompletionRequest(json: Data(rejectedBody.utf8))
        let error = await #expect(throws: ServerError.self) {
            _ = try await prepareStreaming(chatRequest: rejectedRequest, state: state, streaming: false)
        }
        #expect(error?.isBadRequest == true)
        #expect(error?.localizedDescription.contains("chat_template_kwargs") == true)
        #expect(error?.localizedDescription.contains("response_format") == true)
        #expect(error?.localizedDescription.contains("tool_choice") == true)

        let disabledBody = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object"}}},
             "chat_template_kwargs":{"thinking":false,"custom":"ok"}}
            """#
        let disabledRequest = try ChatCompletionRequest(json: Data(disabledBody.utf8))
        let disabledPrepared = try await prepareStreaming(chatRequest: disabledRequest, state: state, streaming: false)
        let disabledPrompt = state.tokenizer.decode(tokens: disabledPrepared.promptTokensInt32.map(Int.init))
        #expect(disabledPrompt == "[user]Hi|thinking=False|custom=ok")
        #expect(!disabledPrepared.promptOpensReasoning)
        #expect(disabledPrepared.outputSchema != nil)

        let unconstrainedBody = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "chat_template_kwargs":{"thinking":true,"custom":"ok"}}
            """#
        let unconstrainedRequest = try ChatCompletionRequest(json: Data(unconstrainedBody.utf8))
        let unconstrainedPrepared = try await prepareStreaming(
            chatRequest: unconstrainedRequest, state: state, streaming: false)
        let unconstrainedPrompt = state.tokenizer.decode(tokens: unconstrainedPrepared.promptTokensInt32.map(Int.init))
        #expect(unconstrainedPrompt == "[user]Hi|thinking=True|custom=ok<think>\n")
        #expect(unconstrainedPrepared.promptOpensReasoning)
        #expect(unconstrainedPrepared.outputSchema == nil)
    }

    @Test("Schema-constrained output allows custom kwargs when template opens reasoning by default")
    func constrainedOutputAllowsCustomKwargsOnDefaultReasoningTemplate() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}\
            |thinking={{ thinking }}|custom={{ custom }}\
            {%- if thinking is not defined or thinking %}<think>\n{% endif -%}
            """
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: ["<think>", "</think>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let customOnlyBody = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_object"},
             "chat_template_kwargs":{"custom":"ok"}}
            """#
        let customOnlyRequest = try ChatCompletionRequest(json: Data(customOnlyBody.utf8))
        let customOnlyPrepared = try await prepareStreaming(
            chatRequest: customOnlyRequest, state: state, streaming: false)
        let customOnlyPrompt = state.tokenizer.decode(tokens: customOnlyPrepared.promptTokensInt32.map(Int.init))
        #expect(customOnlyPrompt == "[user]Hi|thinking=|custom=ok<think>\n")
        #expect(customOnlyPrepared.promptOpensReasoning)
        #expect(customOnlyPrepared.outputSchema != nil)

        let disabledBody = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_object"},
             "chat_template_kwargs":{"thinking":false,"custom":"ok"}}
            """#
        let disabledRequest = try ChatCompletionRequest(json: Data(disabledBody.utf8))
        let disabledPrepared = try await prepareStreaming(
            chatRequest: disabledRequest, state: state, streaming: false)
        let disabledPrompt = state.tokenizer.decode(tokens: disabledPrepared.promptTokensInt32.map(Int.init))
        #expect(disabledPrompt == "[user]Hi|thinking=False|custom=ok")
        #expect(!disabledPrepared.promptOpensReasoning)
    }

    @Test("Schema-constrained output preserves reasoning_effort none in chat_template_kwargs")
    func constrainedOutputPreservesNoneReasoningEffortKwarg() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}\
            |thinking={{ enable_thinking }}|custom={{ custom }}|\
            effort={% if reasoning_effort %}{{ reasoning_effort }}{% else %}unset{% endif %}
            """
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: "high", supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let body = #"""
            {"messages":[{"role":"user","content":"Hi"}],
             "response_format":{"type":"json_object"},
             "chat_template_kwargs":{"reasoning_effort":"none","custom":"ok"}}
            """#
        let request = try ChatCompletionRequest(json: Data(body.utf8))
        let prepared = try await prepareStreaming(chatRequest: request, state: state, streaming: false)
        let prompt = state.tokenizer.decode(tokens: prepared.promptTokensInt32.map(Int.init))
        #expect(prompt == "[user]Hi|thinking=False|custom=ok|effort=none")
        #expect(!prepared.promptOpensReasoning)
    }

    @Test("Forced tool_choice rejects chat_template_kwargs that open reasoning with HTTP 400")
    func forcedToolChoiceRejectsReasoningOpeningKwargs() async throws {
        let template = """
            {%- for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor -%}\
            |thinking={{ thinking }}|custom={{ custom }}\
            {%- if thinking %}<think>\n{% endif -%}
            """
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: ["<think>", "</think>"])
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: ScriptedEngine(supportsLogits: true),
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)

        let tool = #"""
            {"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}
            """#
        let forcedChoices = [
            #""required""#,
            #"{"type":"function","function":{"name":"get_weather"}}"#,
        ]
        for choice in forcedChoices {
            let rejectedBody = #"""
                {"messages":[{"role":"user","content":"Weather?"}],
                 "tools":[\#(tool)],
                 "tool_choice":\#(choice),
                 "chat_template_kwargs":{"thinking":true,"custom":"ok"}}
                """#
            let response = try await handleChatCompletionsFromBody(
                body: ByteBuffer(string: rejectedBody), state: state)
            #expect(response.status == .badRequest)
            let rejectedRequest = try ChatCompletionRequest(json: Data(rejectedBody.utf8))
            let error = await #expect(throws: ServerError.self) {
                _ = try await prepareStreaming(chatRequest: rejectedRequest, state: state, streaming: false)
            }
            let thrown = try #require(error)
            #expect(thrown.isBadRequest)
            let detail = try errorDetail(thrown)
            #expect(detail["type"] as? String == "invalid_request_error")
            let message = try #require(detail["message"] as? String)
            #expect(message.contains("chat_template_kwargs"))
            #expect(message.contains("response_format"))
            #expect(message.contains("tool_choice"))
        }

        let disabledBody = #"""
            {"messages":[{"role":"user","content":"Weather?"}],
             "tools":[\#(tool)],
             "tool_choice":"required",
             "chat_template_kwargs":{"thinking":false,"custom":"ok"}}
            """#
        let disabledRequest = try ChatCompletionRequest(json: Data(disabledBody.utf8))
        let disabledPrepared = try await prepareStreaming(
            chatRequest: disabledRequest, state: state, streaming: false)
        let disabledPrompt = state.tokenizer.decode(tokens: disabledPrepared.promptTokensInt32.map(Int.init))
        #expect(disabledPrompt == "[user]Weather?|thinking=False|custom=ok")
        #expect(!disabledPrepared.promptOpensReasoning)
        #expect(disabledPrepared.outputSchema != nil)
    }
}
