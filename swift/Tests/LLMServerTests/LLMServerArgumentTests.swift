// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import Testing

@testable import llm_server

/// Covers how `llm-server` parses its engine options.
@Suite("LLMServer arguments")
struct LLMServerArgumentTests {
    @Test("--prefill-graph parses auto, on and off, defaults to auto, and rejects anything else")
    func parsesPrefillGraph() throws {
        #expect(try LLMServer.parse(["--model", "bundle"]).prefillGraphPolicy == .auto)
        for policy in PrefillGraphPolicy.allCases {
            #expect(
                try LLMServer.parse(["--model", "bundle", "--prefill-graph", policy.rawValue]).prefillGraphPolicy
                    == policy)
        }
        #expect(throws: (any Error).self) {
            try LLMServer.parse(["--model", "bundle", "--prefill-graph", "skip"])
        }
    }

    @Test("--request-timeout and --pad-slow-replies are off by default, parse, and refuse a timeout out of range")
    func parsesSlowRequestOptions() throws {
        let plain = try LLMServer.parse(["--model", "bundle"])
        #expect(plain.requestTimeout == nil)
        #expect(!plain.padSlowReplies)

        let set = try LLMServer.parse(["--model", "bundle", "--request-timeout", "30", "--pad-slow-replies"])
        #expect(set.requestTimeout == 30)
        #expect(set.padSlowReplies)

        for bad in ["0", "-5", "1e12", "inf"] {
            #expect(throws: (any Error).self) {
                try LLMServer.parseAsRoot(["--model", "bundle", "--request-timeout=\(bad)"])
            }
        }
    }

    @Test("--tool-history parses each mode, defaults to auto, and rejects anything else")
    func parsesToolHistory() throws {
        #expect(try LLMServer.parse(["--model", "bundle"]).toolHistory == .auto)
        for mode in ToolHistoryMode.allCases {
            #expect(try LLMServer.parse(["--model", "bundle", "--tool-history", mode.rawValue]).toolHistory == mode)
        }
        for both in ["response,markers", "markers, response"] {
            #expect(
                try LLMServer.parse(["--model", "bundle", "--tool-history", both]).toolHistory == .markersAndResponse)
        }
        #expect(try LLMServer.parse(["--model", "bundle", "--tool-history", "Template"]).toolHistory == .template)
        for bad in [
            "foo", "markers+response", "markers,template", "markers,markers", "auto,response", "auto,", ",template",
            "a u t o",
        ] {
            #expect(throws: (any Error).self) {
                try LLMServer.parse(["--model", "bundle", "--tool-history", bad])
            }
        }
    }

    @Test("--help lists auto and template, and leaves the forcing modes out")
    func toolHistoryHelpListsPublicValues() {
        let help = LLMServer.helpMessage(columns: 1000).replacingOccurrences(
            of: " +", with: " ", options: .regularExpression)
        #expect(help.contains("auto - Writes past calls in the model's tool-call markers"))
        #expect(help.contains("template - No rewrite"))
        #expect(!help.contains("markers -"))
        #expect(!help.contains("response -"))
    }
}
