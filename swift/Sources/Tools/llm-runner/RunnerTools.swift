// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import Foundation

/// A tool `--tools` can enable for latent-reasoning trajectories.
enum RunnerTool: String, CaseIterable, Sendable {
    /// `PythonInterpreterTool`, sandboxed, with the interpreter at `LLM_RUNNER_PYTHON`.
    case python

    /// The comma-separated `--tools` list; empty items are ignored.
    static func parseList(_ list: String) throws -> [RunnerTool] {
        try list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }.map {
            guard let tool = RunnerTool(rawValue: $0) else {
                throw ValidationError(
                    "unknown tool '\($0)' in --tools (available: \(allCases.map(\.rawValue).joined(separator: ", ")))")
            }
            return tool
        }
    }

    /// The trajectory's tools: the search placeholder always, and each enabled tool. Python runs the
    /// interpreter at `LLM_RUNNER_PYTHON` (default `/usr/bin/python3`) with a 120 s timeout.
    static func tools(
        enabled: [RunnerTool], environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [LatentReasoningTool] {
        var tools = [LatentReasoningTool(SearchTool())]
        if enabled.contains(.python) {
            let python = environment["LLM_RUNNER_PYTHON"] ?? "/usr/bin/python3"
            tools.append(LatentReasoningTool(PythonInterpreterTool(pythonPath: python)))
        }
        return tools
    }
}
