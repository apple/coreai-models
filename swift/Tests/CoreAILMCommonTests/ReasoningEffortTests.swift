// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

@Suite("Reasoning Effort")
struct ReasoningEffortTests {
    @Test("An absent or empty effort injects no template context")
    func emptyInjectsNothing() {
        #expect(ReasoningEffort.templateContext(nil).isEmpty)
        #expect(ReasoningEffort.templateContext("").isEmpty)
    }

    @Test("none disables thinking")
    func noneDisablesThinking() {
        let context = ReasoningEffort.templateContext("none")
        #expect((context["enable_thinking"] as? Bool) == false)
    }

    @Test("A level binds each reasoning variable")
    func levelBindsVariables() {
        for level in ["low", "medium", "high"] {
            let context = ReasoningEffort.templateContext(level)
            #expect((context["reasoning_effort"] as? String) == level)
            #expect((context["enable_thinking"] as? Bool) == true)
            #expect(context["reasoning_strength"] == nil)
        }
    }

    @Test("A request value takes precedence over the default")
    func precedence() {
        #expect(ReasoningEffort.resolve(request: "high", default: "low") == "high")
        #expect(ReasoningEffort.resolve(request: nil, default: "low") == "low")
        #expect(ReasoningEffort.resolve(request: nil, default: nil) == nil)
    }

    @Test("disablesThinking is true only for the canonical none")
    func disablesThinking() {
        #expect(ReasoningEffort.disablesThinking("none"))
        #expect(ReasoningEffort.disablesThinking("None"))
        #expect(ReasoningEffort.disablesThinking(" none "))
        #expect(!ReasoningEffort.disablesThinking("low"))
        #expect(!ReasoningEffort.disablesThinking(nil))
        #expect(!ReasoningEffort.disablesThinking(""))
    }

    @Test("--no-thinking folds into the reasoning default as none")
    func resolveDefaultNoThinking() throws {
        #expect(try ReasoningEffort.resolveDefault(defaultReasoningEffort: nil, noThinking: true) == "none")
        #expect(try ReasoningEffort.resolveDefault(defaultReasoningEffort: nil, noThinking: false) == nil)
        #expect(try ReasoningEffort.resolveDefault(defaultReasoningEffort: "low", noThinking: false) == "low")
        // --no-thinking plus an explicit none default is consistent, not a conflict.
        #expect(try ReasoningEffort.resolveDefault(defaultReasoningEffort: "none", noThinking: true) == "none")
    }

    @Test("--no-thinking with a non-none default is rejected")
    func resolveDefaultContradiction() {
        #expect(throws: ReasoningEffortError.self) {
            try ReasoningEffort.resolveDefault(defaultReasoningEffort: "low", noThinking: true)
        }
    }

    @Test("reasoning_effort decodes from a chat completion request")
    func requestDecodes() throws {
        let json = """
            {"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}
            """.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        #expect(request.reasoningEffort == "high")
    }

    @Test("chat_template_kwargs decodes supported JSON values and rejects non-objects")
    func chatTemplateKwargsDecoding() throws {
        let json = #"""
            {"messages":[{"role":"user","content":"hi"}],
             "chat_template_kwargs":{"enable_thinking":false,"budget":1024,"ratio":0.5,
             "tag":"fast","items":[1,"two",true],"nested":{"inner":"ok"}}}
            """#.data(using: .utf8)!
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: json)
        let kwargs = try #require(request.chatTemplateKwargs)
        #expect(kwargs["enable_thinking"] == .bool(false))
        #expect(kwargs["budget"] == .number(1024))
        #expect(kwargs["ratio"] == .number(0.5))
        #expect(kwargs["tag"] == .string("fast"))
        #expect(kwargs["items"] == .array([.number(1), .string("two"), .bool(true)]))
        #expect(kwargs["nested"] == .object(["inner": .string("ok")]))
        #expect(try JSONDecoder().decode(JSONValue.self, from: Data("null".utf8)) == .null)

        for invalid in [
            #"{"messages":[],"chat_template_kwargs":"bad"}"#,
            #"{"messages":[],"chat_template_kwargs":123}"#,
            #"{"messages":[],"chat_template_kwargs":true}"#,
            #"{"messages":[],"chat_template_kwargs":["a"]}"#,
        ] {
            #expect(throws: DecodingError.self) {
                try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(invalid.utf8))
            }
        }
    }

    @Test("validateTemplateKwargs rejects reserved keys naming the offending key")
    func reservedKeysRejected() {
        let reserved: [(String, [String: JSONValue])] = [
            ("messages", ["messages": .array([])]),
            ("tools", ["tools": .array([])]),
            ("add_generation_prompt", ["add_generation_prompt": .bool(false)]),
        ]
        for (key, kwargs) in reserved {
            let validateError = #expect(throws: ServerError.self) {
                try ReasoningEffort.validateTemplateKwargs(reasoningEffort: nil, chatTemplateKwargs: kwargs)
            }
            #expect(validateError?.isBadRequest == true)
            #expect(validateError?.localizedDescription.contains("'\(key)'") == true)

            let mergeError = #expect(throws: ServerError.self) {
                _ = try ReasoningEffort.mergedTemplateContext(reasoningEffort: "high", chatTemplateKwargs: kwargs)
            }
            #expect(mergeError?.isBadRequest == true)
            #expect(mergeError?.localizedDescription.contains("'\(key)'") == true)
        }
    }

    @Test("validateTemplateKwargs rejects top-level and nested null values")
    func nullValuesRejected() {
        let cases: [(String, [String: JSONValue])] = [
            ("custom_value", ["custom_value": .null]),
            ("enable_thinking", ["enable_thinking": .null]),
            ("items", ["items": .array([.number(1), .null])]),
            ("nested", ["nested": .object(["inner": .null])]),
        ]
        for (key, kwargs) in cases {
            let validateError = #expect(throws: ServerError.self) {
                try ReasoningEffort.validateTemplateKwargs(reasoningEffort: nil, chatTemplateKwargs: kwargs)
            }
            #expect(validateError?.isBadRequest == true)
            #expect(validateError?.localizedDescription.contains("'\(key)'") == true)

            let mergeError = #expect(throws: ServerError.self) {
                _ = try ReasoningEffort.mergedTemplateContext(reasoningEffort: nil, chatTemplateKwargs: kwargs)
            }
            #expect(mergeError?.isBadRequest == true)
            #expect(mergeError?.localizedDescription.contains("'\(key)'") == true)
        }
    }

    @Test("mergedTemplateContext merges matching kwargs and rejects conflicts")
    func mergedContext() throws {
        let noneOnly = try ReasoningEffort.mergedTemplateContext(reasoningEffort: "none", chatTemplateKwargs: nil)
        #expect((noneOnly["enable_thinking"] as? Bool) == false)
        #expect(noneOnly["reasoning_effort"] == nil)

        let agreed = try ReasoningEffort.mergedTemplateContext(
            reasoningEffort: "none",
            chatTemplateKwargs: [
                "enable_thinking": .bool(false),
                "thinking": .bool(false),
                "custom": .string("v"),
            ])
        #expect((agreed["enable_thinking"] as? Bool) == false)
        #expect((agreed["thinking"] as? Bool) == false)
        #expect((agreed["custom"] as? String) == "v")
        #expect(agreed["reasoning_effort"] == nil)

        let explicitNoneKwarg = try ReasoningEffort.mergedTemplateContext(
            reasoningEffort: " none ",
            chatTemplateKwargs: [
                "enable_thinking": .bool(false),
                "reasoning_effort": .string(" None "),
                "custom": .string("v"),
            ])
        #expect((explicitNoneKwarg["enable_thinking"] as? Bool) == false)
        #expect((explicitNoneKwarg["reasoning_effort"] as? String) == " None ")
        #expect((explicitNoneKwarg["custom"] as? String) == "v")

        let customThinking = try ReasoningEffort.mergedTemplateContext(
            reasoningEffort: nil, chatTemplateKwargs: ["thinking": .bool(true), "custom": .string("v")])
        #expect((customThinking["thinking"] as? Bool) == true)
        #expect((customThinking["custom"] as? String) == "v")

        let highAgreed = try ReasoningEffort.mergedTemplateContext(
            reasoningEffort: "high",
            chatTemplateKwargs: ["enable_thinking": .bool(true), "reasoning_effort": .string("high")])
        #expect((highAgreed["enable_thinking"] as? Bool) == true)
        #expect((highAgreed["reasoning_effort"] as? String) == "high")

        for (effort, kwargs) in [
            ("high", ["enable_thinking": JSONValue.bool(false)]),
            ("none", ["enable_thinking": JSONValue.bool(true)]),
            ("high", ["reasoning_effort": JSONValue.string("low")]),
            ("none", ["reasoning_effort": JSONValue.string("low")]),
            ("high", ["enable_thinking": JSONValue.string("true")]),
        ] {
            let error = #expect(throws: ServerError.self) {
                try ReasoningEffort.mergedTemplateContext(reasoningEffort: effort, chatTemplateKwargs: kwargs)
            }
            #expect(error?.isBadRequest == true)
        }
    }

    @Test("resolve skips server default when chat_template_kwargs specifies reasoning")
    func resolveWithKwargs() {
        #expect(
            ReasoningEffort.resolve(
                request: nil, default: "high", chatTemplateKwargs: ["enable_thinking": .bool(false)]) == nil)
        #expect(
            ReasoningEffort.resolve(
                request: nil, default: "high", chatTemplateKwargs: ["reasoning_effort": .string("low")]) == nil)
        #expect(
            ReasoningEffort.resolve(
                request: nil, default: "high", chatTemplateKwargs: ["other": .bool(true)]) == "high")
        #expect(
            ReasoningEffort.resolve(
                request: "medium", default: "high", chatTemplateKwargs: ["enable_thinking": .bool(true)]) == "medium")
    }
}
