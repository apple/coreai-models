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

    @Test("out-of-range startup sampling defaults are refused at parse time, naming the flag")
    func refusesOutOfRangeSamplingDefaults() throws {
        let cases: [(flags: [String], flag: String)] = [
            (["--temperature=-1"], "--temperature"),
            (["--top-k", "0"], "--top-k"),
            (["--top-p", "1.5"], "--top-p"),
            (["--min-p", "0"], "--min-p"),
        ]
        for (flags, flag) in cases {
            do {
                _ = try LLMServer.parseAsRoot(["--model", "bundle"] + flags)
                Issue.record("\(flags) should be refused")
            } catch {
                #expect("\(error)".contains(flag), "\(flags) should name \(flag), got \(error)")
            }
        }
        #expect(throws: Never.self) {
            try LLMServer.parseAsRoot(["--model", "bundle", "--top-k", "40", "--top-p", "0.9", "--min-p", "0.05"])
        }
    }
}
