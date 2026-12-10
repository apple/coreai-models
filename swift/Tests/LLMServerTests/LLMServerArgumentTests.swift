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
}
