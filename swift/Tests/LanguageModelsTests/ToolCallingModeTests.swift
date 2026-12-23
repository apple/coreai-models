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
            from: [prompt("hi")], using: tokenizer, tools: tools)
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
}
