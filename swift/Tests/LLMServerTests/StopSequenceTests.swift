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
    @Test("Stop strings are encoded without the tokenizer's BOS")
    func stopStringsSkipSpecialTokens() {
        let tokenizer = MockTokenizer(prependsBos: true)
        let stops = buildStopSequences(stop: ["\n\n", "END"], tokenizer: tokenizer, additionalEosTokenIds: [])

        #expect(stops.sequences.contains([10, 10]))
        #expect(stops.sequences.contains(Array("END".utf8).map { Int32($0) }))
        #expect(!stops.sequences.contains { $0.count > 1 && $0.first == 1 })
    }

    @Test("Without stop strings only the EOS tokens remain")
    func noStopStrings() {
        let tokenizer = MockTokenizer(prependsBos: true)
        let stops = buildStopSequences(stop: nil, tokenizer: tokenizer, additionalEosTokenIds: [7])

        #expect(stops.sequences == [[2], [7]])
    }
}
