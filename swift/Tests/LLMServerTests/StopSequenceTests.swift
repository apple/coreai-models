// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import TestUtilities
import Testing

@testable import llm_server

@Suite("Request stop strings")
struct StopSequenceTests {
    @Test("Stop strings are matched as text; only the EOS tokens are matched by ID")
    func stopStrings() {
        let stops = buildStopSequences(
            stop: ["\n\n", "", "END"], tokenizer: MockTokenizer(prependsBos: true), additionalEosTokenIds: [])

        #expect(stops.texts == ["\n\n", "END"])
        #expect(stops.sequences == [[2]])
    }

    @Test("Without stop strings only the EOS tokens remain")
    func noStopStrings() {
        let tokenizer = MockTokenizer(prependsBos: true)
        let stops = buildStopSequences(stop: nil, tokenizer: tokenizer, additionalEosTokenIds: [7])

        #expect(stops.sequences == [[2], [7]])
        #expect(stops.texts.isEmpty)
    }
}
