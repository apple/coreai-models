// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import FoundationModels
import Testing

@testable import CoreAILanguageModels

@Suite("FM executor: prompts past the context")
struct ContextSizeExceededTests {
    @Test(
        "A prompt that leaves no room for a reply is refused with contextSizeExceeded",
        arguments: [(promptTokenCount: 4096, maxContextLength: 4096), (5000, 4096), (1, 1)])
    func refusesPromptPastContext(promptTokenCount: Int, maxContextLength: Int) {
        do {
            try CoreAILanguageModel.CoreAIExecutor.checkContextFits(
                promptTokenCount: promptTokenCount, maxContextLength: maxContextLength)
            Issue.record("expected contextSizeExceeded for \(promptTokenCount) tokens in \(maxContextLength)")
        } catch {
            guard case .contextSizeExceeded(let exceeded) = error else {
                Issue.record("expected contextSizeExceeded, got \(error)")
                return
            }
            #expect(exceeded.contextSize == maxContextLength)
            #expect(exceeded.tokenCount == promptTokenCount)
            #expect(exceeded.debugDescription.contains("\(promptTokenCount) tokens"))
        }
    }

    @Test(
        "A prompt with room for at least one generated token is accepted",
        arguments: [(promptTokenCount: 4095, maxContextLength: 4096), (1, 4096), (0, 1)])
    func acceptsPromptWithinContext(promptTokenCount: Int, maxContextLength: Int) throws {
        try CoreAILanguageModel.CoreAIExecutor.checkContextFits(
            promptTokenCount: promptTokenCount, maxContextLength: maxContextLength)
    }
}
