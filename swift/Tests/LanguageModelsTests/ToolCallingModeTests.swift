// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels
import TestUtilities
import Testing

@testable import CoreAILanguageModels

@Suite("FM toolCallingMode")
struct ToolCallingModeTests {
    private static func tool(_ name: String) -> Transcript.ToolDefinition {
        let schema = try! GenerationSchema(
            root: DynamicGenerationSchema(name: "args", properties: []), dependencies: [])
        return Transcript.ToolDefinition(name: name, description: "a tool", parameters: schema)
    }

    private static let tools = [tool("lookup"), tool("weather")]

    private static func prompt(_ text: String) -> Transcript.Entry {
        .prompt(Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: text))]))
    }

    /// The tool names the chat template receives for `tools`.
    private static func renderedToolNames(_ tools: [Transcript.ToolDefinition]) throws -> [String] {
        let tokenizer = CapturingTokenizer()
        _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: [prompt("hi")], using: tokenizer,
            tools: tools.map(CoreAILanguageModel.CoreAIExecutor.OfferedTool.init)
        )
        return (tokenizer.capturedTools ?? []).compactMap { spec in
            ((spec["function"] as? [String: Any])?["name"] as? String) ?? (spec["name"] as? String)
        }
    }

    @Test("No mode and .allowed offer the enabled tools and parse tool calls, as before the option")
    func unsetAndAllowedKeepTheEnabledTools() throws {
        let enabled = try Self.renderedToolNames(Self.tools)
        #expect(enabled == ["lookup", "weather"])
        for mode in [nil, GenerationOptions.ToolCallingMode.allowed] {
            let plan = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: mode, enabledTools: Self.tools)
            #expect(plan.parsesToolCalls)
            // The prompt the template sees is the one the enabled tools gave before the option was read.
            #expect(try Self.renderedToolNames(plan.renderedTools) == enabled)
        }
    }

    @Test(".allowed with no enabled tools still parses tool calls, as an unset mode does")
    func allowedWithoutToolsParsesAsBefore() throws {
        let plan = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: .allowed, enabledTools: [])
        #expect(plan.renderedTools.isEmpty && plan.parsesToolCalls)
    }

    @Test(".disallowed renders no tool and parses no tool call")
    func disallowedOffersNothing() throws {
        let plan = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: .disallowed, enabledTools: Self.tools)
        #expect(plan.renderedTools.isEmpty)
        #expect(!plan.parsesToolCalls)
        #expect(try Self.renderedToolNames(plan.renderedTools).isEmpty)
    }

    @Test(".required is refused, since decoding cannot make the model call a tool")
    func requiredIsRefused() {
        #expect {
            _ = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: .required, enabledTools: Self.tools)
        } throws: { error in
            guard case LanguageModelError.unsupportedCapability = error else { return false }
            return true
        }
    }

    /// The decode loop's parser for each mode, run over the same reply: tool call markup becomes a
    /// tool call when tools are allowed, and stays text when they are disallowed.
    @Test("The decode loop parses tool call markup under .allowed and leaves it as text under .disallowed")
    func decodeLoopParserFollowsTheMode() throws {
        let detection = ToolCallDetection(
            openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json, toolsInSystemMessage: false)
        let reply = #"<tool_call>{"name": "lookup", "arguments": {"q": "swift"}}</tool_call>"#
        func toolCalls(_ mode: GenerationOptions.ToolCallingMode?) throws -> [String]? {
            let plan = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: mode, enabledTools: Self.tools)
            guard var parser = CoreAILanguageModel.CoreAIExecutor.toolCallParser(for: detection, plan: plan) else {
                return nil  // no parser: the decode loop sends the markup on as text
            }
            return (parser.consume(reply) + parser.flush()).compactMap { event in
                if case .toolCall(_, let name, _) = event { return name }
                return nil
            }
        }
        #expect(try toolCalls(nil) == ["lookup"])
        #expect(try toolCalls(.allowed) == ["lookup"])
        #expect(try toolCalls(.disallowed) == nil)
        // A model without a tool call format never parses, whatever the mode.
        let plan = try CoreAILanguageModel.CoreAIExecutor.toolCallingPlan(mode: .allowed, enabledTools: Self.tools)
        #expect(CoreAILanguageModel.CoreAIExecutor.toolCallParser(for: nil, plan: plan) == nil)
    }
}
