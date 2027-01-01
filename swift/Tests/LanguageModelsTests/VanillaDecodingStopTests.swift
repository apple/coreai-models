// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing

@testable import CoreAILanguageModels

#if (arch(arm64) || arch(arm64e)) && canImport(CoreAI)

/// How a vanilla decode ends: the reason it reports, the tokens it counts, and that a stop sequence
/// ends the engine's work rather than running it on to `maxTokens`.
@Suite("VanillaDecodingStrategy — how a stream ends")
struct VanillaDecodingStopTests {
    private func decode(
        _ engine: MockEngine, maxTokens: Int, stops: [[Int32]] = [], recordTokenIds: Bool = false
    ) async throws -> VanillaDecodingStrategy.VanillaDecodedSequence {
        try await VanillaDecodingStrategy().decode(
            from: .tokens([1]), tokenizer: MockTokenizer(), inferenceEngine: engine,
            samplingConfiguration: .greedy, options: InferenceOptions(maxTokens: maxTokens),
            decoderOptions: DecoderOptions(
                stopSequences: StopSequences(sequences: stops), recordTokenIds: recordTokenIds))
    }

    /// Every result's text, and how many results there were.
    private func read(_ stream: VanillaDecodingStrategy.VanillaDecodedSequence) async throws -> (String, Int) {
        var text = ""
        var results = 0
        for try await result in stream {
            text += result.text
            results += 1
        }
        return (text, results)
    }

    @Test("Running to the limit reports maxTokens and counts every token")
    func limitReportsMaxTokens() async throws {
        // "h", "i", " ": every token adds text.
        let stream = try await decode(MockEngine(tokens: [104, 105, 32]), maxTokens: 6)
        _ = try await read(stream)
        #expect(stream.stopReason == .maxTokens)
        #expect(stream.tokensGenerated == 6)
    }

    @Test("Tokens that add no text of their own are still counted")
    func splitCharactersCount() async throws {
        // 0xC3 0xA9 is "é": its first byte is generated and paid for, but yields no result.
        let stream = try await decode(MockEngine(tokens: [0xC3, 0xA9]), maxTokens: 6)
        let (text, results) = try await read(stream)
        #expect(text == "ééé")
        #expect(results == 3)
        #expect(stream.tokensGenerated == 6)
    }

    @Test("A stop sequence reports stopSequence, keeps its text out of the reply, and stops the engine there")
    func stopSequenceReleasesTheEngine() async throws {
        // "h", "i", "!" over and over; stop on "!".
        let engine = MockEngine(tokens: [104, 105, 33])
        let stream = try await decode(engine, maxTokens: 100, stops: [[33]])
        let (text, _) = try await read(stream)
        #expect(text == "hi")
        #expect(stream.stopReason == .stopSequence("!"))
        // The stop token was generated too.
        #expect(stream.tokensGenerated == 3)
        // Draining would have run the engine to all 100.
        #expect(engine.inferenceCallCount == 3)
    }

    @Test("A multi-token stop contributes no text, even when split across UTF-8 bytes", arguments: ["END", "é"])
    func multiTokenStop(_ marker: String) async throws {
        let stop = marker.utf8.map(Int32.init)
        let tokens = [104, 105] + stop
        let engine = MockEngine(tokens: tokens + [33])
        let stream = try await decode(engine, maxTokens: 100, stops: [stop], recordTokenIds: true)
        let iterator = stream.makeAsyncIterator()
        #expect(try await iterator.next()?.text == "h")
        #expect(engine.inferenceCallCount == 1)
        #expect(try await iterator.next()?.text == "i")
        #expect(try await iterator.next() == nil)
        #expect(stream.stopReason == .stopSequence(marker))
        #expect(stream.generatedTokenIds == tokens)
        #expect(stream.tokensGenerated == tokens.count)
        #expect(engine.inferenceCallCount == tokens.count)
    }

    @Test("A failed prefix can end in the start of a different stop")
    func overlappingStops() async throws {
        // "abc" starts like "abd" but ends in "bc".
        let stream = try await decode(
            MockEngine(tokens: [97, 98, 99]), maxTokens: 3, stops: [[97, 98, 100], [98, 99]], recordTokenIds: true)
        let iterator = stream.makeAsyncIterator()
        #expect(try await iterator.next()?.text == "a")
        #expect(stream.generatedTokenIds == [97])
        #expect(stream.stopReason == nil)
        #expect(try await iterator.next() == nil)
        #expect(stream.generatedTokenIds(from: 1) == [98, 99])
        #expect(stream.stopReason == .stopSequence("bc"))
    }

    @Test("A mismatch and the token limit release held tokens with their own logits")
    func incompleteStops() async throws {
        let tokens: [Int32] = [65, 66, 88, 65, 66]  // "ABXAB"
        let stream = try await VanillaDecodingStrategy().decode(
            from: .tokens([1]), tokenizer: MockTokenizer(), inferenceEngine: MockEngine(tokens: tokens),
            samplingConfiguration: .greedy, options: .sampleWithLogits(maxTokens: tokens.count),
            decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [[65, 66, 67]])))
        var results: [GenerationResult] = []
        for try await result in stream { results.append(result) }
        #expect(results.map(\.text).joined() == "ABXAB")
        #expect(results.map(\.tokenId) == tokens)
        for result in results {
            let logits = try #require(result.rawLogits)
            #expect(logits[Int(result.tokenId)] == logits.max())
        }
        #expect(stream.stopReason == .maxTokens)
    }

    @Test("A stop string that held tokens complete at the token limit is the reply's stop")
    func stopStringInHeldTokensAtTheLimit() async throws {
        // "h", then "i" held for the sequence "i!" until the limit. As text it completes the stop "i".
        let stream = try await VanillaDecodingStrategy().decode(
            from: .tokens([1]), tokenizer: MockTokenizer(), inferenceEngine: MockEngine(tokens: [104, 105]),
            samplingConfiguration: .greedy, options: InferenceOptions(maxTokens: 2),
            decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [[105, 33]], texts: ["i"])))
        let (text, _) = try await read(stream)
        #expect(text == "h")
        #expect(stream.stopReason == .stopSequence("i"))
        #expect(stream.tokensGenerated == 2)
    }

    @Test("A cancelled read reports cancelled, not an error")
    func cancellation() async throws {
        let stopReason = try await Task {
            let stream = try await decode(MockEngine(tokens: [104]), maxTokens: 100)
            withUnsafeCurrentTask { $0?.cancel() }
            await #expect(throws: CancellationError.self) {
                for try await _ in stream {}
            }
            return stream.stopReason
        }.value
        #expect(stopReason == .cancelled)
    }

    @Test("A reply that has ended is handed over whole: cancelling before its last read does not fail it")
    func cancelledAfterTheEnd() async throws {
        // "a", then "b" held for the stop "bc" until the limit ends the reply.
        let (texts, stopReason) = try await Task {
            let stream = try await decode(MockEngine(tokens: [97, 98]), maxTokens: 2, stops: [[98, 99]])
            var iterator = stream.makeAsyncIterator()
            var texts: [String] = []
            for _ in 0..<2 { texts.append(try await iterator.next()?.text ?? "nil") }
            withUnsafeCurrentTask { $0?.cancel() }
            let end = try await iterator.next()
            return (texts + [end?.text ?? "nil"], stream.stopReason)
        }.value
        #expect(texts == ["a", "b", "nil"])
        #expect(stopReason == .maxTokens)
    }

    @Test("Token IDs are recorded only when asked for")
    func tokenIdsOnlyWhenAsked() async throws {
        let stream = try await decode(MockEngine(tokens: [104, 105, 33]), maxTokens: 100, stops: [[33]])
        _ = try await read(stream)
        #expect(stream.generatedTokenIds == nil)
    }

    @Test("Recorded token IDs are every generated token: those with no text and the stop token too")
    func tokenIdsMatchTheCount() async throws {
        // 0xC3 yields no result of its own; "!" ends the reply.
        let stream = try await decode(
            MockEngine(tokens: [104, 0xC3, 0xA9, 33]), maxTokens: 100, stops: [[33]], recordTokenIds: true)
        let (text, _) = try await read(stream)
        #expect(text == "hé")
        #expect(stream.generatedTokenIds == [104, 0xC3, 0xA9, 33])
        #expect(stream.generatedTokenIds?.count == stream.tokensGenerated)
    }

    @Test("Recorded token IDs can be read while the stream runs, and from an offset")
    func tokenIdsWhileStreaming() async throws {
        let stream = try await decode(
            MockEngine(tokens: [104, 105, 33]), maxTokens: 100, stops: [[33]], recordTokenIds: true)
        var seen: [[Int32]] = []
        var read = 0
        for try await _ in stream {
            let ids = try #require(stream.generatedTokenIds(from: read))
            read += ids.count
            seen.append(ids)
        }
        #expect(seen == [[104], [105]])
        #expect(stream.generatedTokenIds(from: read) == [33])
    }

    @Test("A reader that stops early still gets the IDs of the tokens held for a stop string")
    func earlyExitKeepsHeldIds() async throws {
        // "a", "b", "b": the last "b" can begin the stop "bc", so it is held when the reader leaves.
        let stream = try await decode(
            MockEngine(tokens: [97, 98, 98, 100, 101]), maxTokens: 10, stops: [[98, 99]], recordTokenIds: true)
        var results = 0
        for try await _ in stream {
            results += 1
            if results == 2 { break }
        }
        #expect(stream.generatedTokenIds?.prefix(3) == [97, 98, 98])
        #expect(stream.generatedTokenIds?.count == stream.tokensGenerated)
    }

    @Test("A lone id the tokenizer has no token for is skipped; the reply goes on")
    func loneUnknownIdIsSkipped() async throws {
        // MockTokenizer knows ids 0-255; 300 is past it, as a padded output layer's ids are.
        let stream = try await decode(MockEngine(tokens: [104, 300, 105]), maxTokens: 6)
        let (text, _) = try await read(stream)
        #expect(text == "hihi")
        #expect(stream.stopReason == .maxTokens)
        #expect(stream.tokensGenerated == 6)
    }

    @Test("Ids with no token, several in a row, fail the stream instead of running silently to the limit")
    func stuckOnUnknownIdsThrows() async throws {
        let engine = MockEngine(tokens: [300])
        let stream = try await decode(engine, maxTokens: 100, recordTokenIds: true)
        await #expect(throws: InferenceRuntimeError.self) {
            _ = try await read(stream)
        }
        #expect(stream.stopReason == .error)
        #expect(stream.generatedTokenIds?.count == stream.tokensGenerated)
        #expect(
            engine.inferenceCallCount
                == VanillaDecodingStrategy.VanillaDecodedSequence.Iterator.maxConsecutiveUnknownIds)
    }

    @Test("A stop id the tokenizer has no token for still ends the reply as a stop")
    func unknownStopIdStops() async throws {
        let stream = try await decode(MockEngine(tokens: [104, 300]), maxTokens: 10, stops: [[300]])
        let (text, _) = try await read(stream)
        #expect(text == "h")
        #expect(stream.stopReason == .stopSequence(""))
    }

    @Test("Held partial UTF-8 bytes before a stop token are flushed rather than dropped")
    func stopSequenceFlushesHeldPartialBytes() async throws {
        // 0xF0 0x9F is an incomplete UTF-8 sequence held back by the decoder; "!" (33) stops generation.
        let stream = try await decode(MockEngine(tokens: [104, 0xF0, 0x9F, 33]), maxTokens: 10, stops: [[33]])
        let (text, _) = try await read(stream)
        #expect(text == MockTokenizer().decode(tokens: [104, 0xF0, 0x9F]))
        #expect(stream.stopReason == .stopSequence("!"))
        #expect(stream.tokensGenerated == 4)
    }
}

#endif
