// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels

/// A finished stream of `pieces`, one result per piece, that ended on end-of-sequence.
struct ScriptedStream: AsyncSequence, DecodeOutcomeReporting {
    typealias Element = GenerationResult
    typealias Failure = Error
    let pieces: [String]

    var stopReason: StopReason? { .eos }
    var tokensGenerated: Int { pieces.count + 1 }
    func generatedTokenIds(from start: Int) -> [Int32]? { nil }

    struct AsyncIterator: AsyncIteratorProtocol {
        let pieces: [String]
        var index = 0
        mutating func next() async throws -> GenerationResult? {
            guard index < pieces.count else { return nil }
            defer { index += 1 }
            return GenerationResult(text: pieces[index], tokenId: 1, rawLogits: nil)
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(pieces: pieces) }
}
