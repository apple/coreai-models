// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation

/// An engine that generates `script`, whatever it is asked.
final class ScriptedEngine: InferenceEngine, @unchecked Sendable {
    struct Config: Codable, InferenceConfiguration {
        var maxContextLength: Int
    }

    struct Output: InferenceOutputSequence {
        typealias Element = InferenceOutput
        typealias Failure = any Error
        let tokens: [Int32]

        var stopReason: StopReason? { .eos }
        func setStopReason(_ reason: StopReason) {}

        struct Iterator: AsyncIteratorProtocol {
            var remaining: ArraySlice<Int32>
            mutating func next() async throws -> InferenceOutput? {
                remaining.popFirst().map { InferenceOutput(tokenId: $0) }
            }
        }
        func makeAsyncIterator() -> Iterator { Iterator(remaining: tokens[...]) }
    }

    let config = Config(maxContextLength: 4096)
    let supportsLogits: Bool
    var script: [Int32] = []

    init(supportsLogits: Bool = false) {
        self.supportsLogits = supportsLogits
    }

    func generate(
        with input: [TokenId], samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions
    ) async throws -> Output { Output(tokens: script) }

    func reset(to tokenIndex: Int) async throws {}
}
