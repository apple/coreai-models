// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels

/// A finished stream of `pieces`, one result per piece, that ended on `stop` (end-of-sequence by default). One
/// that ended on end-of-sequence or a stop sequence generated one more token, the one that ended it; one cut
/// off by the token limit, a cancel or an error did not.
struct ScriptedStream: AsyncSequence, DecodeOutcomeReporting {
    typealias Element = GenerationResult
    typealias Failure = Error
    let pieces: [String]
    var stop: StopReason = .eos

    var stopReason: StopReason? { stop }
    var tokensGenerated: Int {
        switch stop {
        case .eos, .stopSequence: pieces.count + 1
        case .maxTokens, .cancelled, .error: pieces.count
        }
    }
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
