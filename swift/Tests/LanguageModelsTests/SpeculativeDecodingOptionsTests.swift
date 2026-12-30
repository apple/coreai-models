// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

@Suite("Speculative decoding option checks")
struct SpeculativeDecodingOptionsTests {
    @Test("An unset draft count is accepted")
    func unsetDraftCount() {
        #expect(SpeculativeDecodingOptions.draftCountProblem(nil) == nil)
    }

    @Test("A draft count from 1 up to the limit is accepted")
    func validDraftCounts() {
        #expect(SpeculativeDecodingOptions.draftCountProblem(1) == nil)
        #expect(SpeculativeDecodingOptions.draftCountProblem(7) == nil)
        #expect(SpeculativeDecodingOptions.draftCountProblem(SpeculativeDefaults.maxDraftTokens) == nil)
    }

    @Test("A zero or negative draft count is rejected with the accepted range")
    func nonPositiveDraftCount() throws {
        for n in [0, -1, -100] {
            let message = try #require(SpeculativeDecodingOptions.draftCountProblem(n))
            #expect(message.contains("--num-draft-tokens"))
            #expect(message.contains("1"))
            #expect(message.contains("\(SpeculativeDefaults.maxDraftTokens)"))
        }
    }

    @Test("A draft count above the limit is rejected")
    func absurdDraftCount() throws {
        let message = try #require(
            SpeculativeDecodingOptions.draftCountProblem(SpeculativeDefaults.maxDraftTokens + 1))
        #expect(message.contains("--num-draft-tokens"))
        #expect(SpeculativeDecodingOptions.draftCountProblem(Int.max) != nil)
    }

    @Test("Options that need another generation mode are named, the first one first")
    func unsupportedOptions() {
        #expect(SpeculativeDecodingOptions.unsupportedProblem(used: []) == nil)
        #expect(
            SpeculativeDecodingOptions.unsupportedProblem(used: ["--video", "--continuation"])
                == "--video cannot be used with speculative decoding")
    }

    @Test("Ignored options are listed in one warning, and nothing is said when there are none")
    func ignoredOptions() throws {
        #expect(SpeculativeDecodingOptions.ignoredWarning(ignored: []) == nil)
        let warning = try #require(
            SpeculativeDecodingOptions.ignoredWarning(ignored: ["--print-logits", "--chunk-size"]))
        #expect(warning.contains("--print-logits, --chunk-size"))
        #expect(warning.hasPrefix("Warning: speculative decoding ignores"))
    }

    @Test("A draft-head pack applies to the draft head only")
    func draftHeadPack() {
        #expect(
            SpeculativeDecodingOptions.draftHeadPackProblem(hasPack: true, draftHead: false)?.contains("--speculative")
                == true)
        #expect(SpeculativeDecodingOptions.draftHeadPackProblem(hasPack: true, draftHead: true) == nil)
        #expect(SpeculativeDecodingOptions.draftHeadPackProblem(hasPack: false, draftHead: true) == nil)
        #expect(SpeculativeDecodingOptions.draftHeadPackProblem(hasPack: false, draftHead: false) == nil)
    }

    @Test("A schema with speculative decoding needs greedy decoding")
    func grammarNeedsGreedy() throws {
        #expect(SpeculativeDecodingOptions.grammarSamplingProblem(greedy: true, hasSchema: true) == nil)
        #expect(SpeculativeDecodingOptions.grammarSamplingProblem(greedy: false, hasSchema: false) == nil)
        let message = try #require(
            SpeculativeDecodingOptions.grammarSamplingProblem(greedy: false, hasSchema: true))
        #expect(message.contains("--json-schema"))
        #expect(message.contains("greedy"))
    }

    @Test("The grammar proposal limit is checked against its range and where it applies")
    func grammarProposalLimit() throws {
        let top = GrammarConstraint.maxForcedRunLimit
        #expect(SpeculativeDecodingOptions.grammarProposalProblem(nil, speculating: false, hasSchema: false) == nil)
        for limit in [0, 7, top] {
            #expect(
                SpeculativeDecodingOptions.grammarProposalProblem(limit, speculating: true, hasSchema: true) == nil)
        }
        for limit in [-1, top + 1] {
            let message = try #require(
                SpeculativeDecodingOptions.grammarProposalProblem(limit, speculating: true, hasSchema: true))
            #expect(message.contains("--grammar-proposal-max must be between 0 and \(top)"))
        }
        #expect(SpeculativeDecodingOptions.grammarProposalProblem(7, speculating: false, hasSchema: true) != nil)
        #expect(SpeculativeDecodingOptions.grammarProposalProblem(7, speculating: true, hasSchema: false) != nil)
    }

    @Test("Single-token stops become stop ids; no token of a longer sequence does")
    func stopTokenSplit() {
        let stops = SpeculativeDecodingOptions.stopTokenIds(
            StopSequences(sequences: [[7], [3, 4], [9], [1, 2, 3]]))
        #expect(stops.ids == [7, 9])
        #expect(stops.ignored == [[3, 4], [1, 2, 3]])
        #expect(SpeculativeDecodingOptions.stopTokenIds(StopSequences(sequences: [])).ids.isEmpty)
    }

    @Test("Multi-token stop strings are named in one warning, and nothing is said when there are none")
    func multiTokenStopWarning() throws {
        #expect(SpeculativeDecodingOptions.multiTokenStopWarning([]) == nil)
        let warning = try #require(
            SpeculativeDecodingOptions.multiTokenStopWarning(["two words", "a b", "two words"]))
        #expect(warning.contains("'two words', 'a b'.") && warning.contains("single token"))
    }
}
