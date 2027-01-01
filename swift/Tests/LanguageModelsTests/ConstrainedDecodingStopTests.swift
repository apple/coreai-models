// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing

@testable import CoreAILanguageModels

/// How a constrained decode ends: the reason it reports and the tokens it counts.
@Suite("ConstrainedDecodingStrategy — how a stream ends")
struct ConstrainedDecodingStopTests {
    /// The end-of-sequence token and the stop strings `texts`.
    private func stops(_ texts: String...) -> StopSequences {
        StopSequences(for: MockTokenizer(), texts: texts, additionalEosTokenIds: [])
    }

    private func decode(
        _ engine: MockEngine, maxTokens: Int, stops: StopSequences? = nil, recordTokenIds: Bool = false
    ) async throws -> ConstrainedDecodingStrategy.ConstrainedDecodedSequence {
        try await ConstrainedDecodingStrategy(jsonSchema: #"{"type": "integer"}"#, vocabSize: 256).decode(
            from: .tokens([1]), tokenizer: MockTokenizer(), inferenceEngine: engine, samplingConfiguration: .greedy,
            options: InferenceOptions(maxTokens: maxTokens),
            decoderOptions: DecoderOptions(stopSequences: stops ?? self.stops(), recordTokenIds: recordTokenIds))
    }

    private func text(_ stream: ConstrainedDecodingStrategy.ConstrainedDecodedSequence) async throws -> String {
        var text = ""
        for try await result in stream { text += result.text }
        return text
    }

    @Test("Running to the limit reports maxTokens and counts every token")
    func limitReportsMaxTokens() async throws {
        // The engine's logits peak at "1" every step.
        let stream = try await decode(MockEngine(tokens: [49], vocabSize: 256), maxTokens: 3)
        #expect(try await text(stream) == "111")
        #expect(stream.stopReason == .maxTokens)
        #expect(stream.tokensGenerated == 3)
    }

    @Test("The stop token is counted but kept out of the reply")
    func stopTokenCountedNotEmitted() async throws {
        // "1", then the end-of-sequence token (2), which the grammar allows once the integer is complete.
        let stream = try await decode(MockEngine(tokens: [49, 2], vocabSize: 256), maxTokens: 10)
        #expect(try await text(stream) == "1")
        guard case .stopSequence = stream.stopReason else {
            Issue.record("expected a stop-sequence end, got \(String(describing: stream.stopReason))")
            return
        }
        #expect(stream.tokensGenerated == 2)
    }

    @Test("A stop string inside the JSON does not end the reply")
    func stopStringInsideTheJSON() async throws {
        let constrained = try await decode(
            MockEngine(tokens: [49, 50, 51, 52], vocabSize: 256), maxTokens: 4, stops: stops("23"))
        #expect(try await text(constrained) == "1234")
        #expect(constrained.stopReason == .maxTokens)

        let pipelined = try await PipelinedConstrainedDecodingStrategy(
            jsonSchema: #"{"type": "integer"}"#, vocabSize: 256
        )
        .decode(
            from: .tokens([1]), tokenizer: MockTokenizer(),
            inferenceEngine: MockConstrainedEngine(scriptedTokens: [49, 50, 51, 52]),
            samplingConfiguration: .greedy, options: InferenceOptions(maxTokens: 4),
            decoderOptions: DecoderOptions(stopSequences: stops("23")))
        var text = ""
        for try await result in pipelined { text += result.text }
        #expect(text == "1234")
        #expect(pipelined.stopReason == .maxTokens)
    }

    @Test("A stop string of one token goes to the grammar, and ends the reply once the JSON is complete")
    func stopStringOfOneToken() async throws {
        // "1", then "!" (33): no part of an integer, so the grammar allows it only as a stop.
        let stream = try await decode(
            MockEngine(tokens: [49, 33], vocabSize: 256), maxTokens: 10, stops: stops("!"), recordTokenIds: true)
        #expect(try await text(stream) == "1")
        #expect(stream.stopReason == .stopSequence("!"))
        #expect(stream.generatedTokenIds == [49, 33])
    }

    @Test("A token sequence longer than one token does not end the reply: the grammar cannot take it")
    func multiTokenSequenceInsideTheJSON() async throws {
        let constrained = try await decode(
            MockEngine(tokens: [49, 50, 51, 52], vocabSize: 256), maxTokens: 4,
            stops: StopSequences(sequences: [[50, 51]]))
        #expect(try await text(constrained) == "1234")
        #expect(constrained.stopReason == .maxTokens)
    }

    @Test("A reader that stops early still gets the IDs of the tokens held for a stop sequence")
    func earlyExitKeepsHeldIds() async throws {
        // "1", "2", "2": the last "2" can begin the stop "23", so the pipelined strategy holds it when
        // the reader leaves. The constrained one takes no such sequence and holds nothing.
        let scripted: [Int32] = [49, 50, 50, 52, 53]
        let tokenizer = MockTokenizer()
        let options = InferenceOptions(maxTokens: 10)
        let stops = StopSequences(sequences: [[50, 51]])
        let decoderOptions = DecoderOptions(stopSequences: stops, recordTokenIds: true)

        let constrained = try await decode(
            MockEngine(tokens: scripted, vocabSize: 256), maxTokens: 10, stops: stops, recordTokenIds: true)
        var results = 0
        for try await _ in constrained {
            results += 1
            if results == 2 { break }
        }
        #expect(constrained.generatedTokenIds == [49, 50])
        #expect(constrained.generatedTokenIds?.count == constrained.tokensGenerated)

        let pipelined = try await PipelinedConstrainedDecodingStrategy(
            jsonSchema: #"{"type": "integer"}"#, vocabSize: 256
        )
        .decode(
            from: .tokens([1]), tokenizer: tokenizer,
            inferenceEngine: MockConstrainedEngine(scriptedTokens: scripted),
            samplingConfiguration: .greedy, options: options, decoderOptions: decoderOptions)
        results = 0
        for try await _ in pipelined {
            results += 1
            if results == 2 { break }
        }
        #expect(pipelined.generatedTokenIds?.prefix(3) == [49, 50, 50])
        #expect(pipelined.generatedTokenIds?.count == pipelined.tokensGenerated)
    }

    @Test("A reply that has ended is handed over whole: cancelling before its last read does not fail it")
    func cancelledAfterTheEnd() async throws {
        // "1", then "2", which the pipelined strategy holds for the stop "23" until the limit ends the reply.
        let tokenizer = MockTokenizer()
        let stops = StopSequences(sequences: [[50, 51]])
        let decoderOptions = DecoderOptions(stopSequences: stops)

        let constrained = try await Task {
            let stream = try await decode(MockEngine(tokens: [49, 50], vocabSize: 256), maxTokens: 2, stops: stops)
            let iterator = stream.makeAsyncIterator()
            var texts: [String] = []
            for _ in 0..<2 { texts.append(try await iterator.next()?.text ?? "nil") }
            withUnsafeCurrentTask { $0?.cancel() }
            let end = try await iterator.next()
            return (texts + [end?.text ?? "nil"], stream.stopReason)
        }.value
        #expect(constrained.0 == ["1", "2", "nil"])
        #expect(constrained.1 == .maxTokens)

        let pipelined = try await Task {
            let stream = try await PipelinedConstrainedDecodingStrategy(
                jsonSchema: #"{"type": "integer"}"#, vocabSize: 256
            )
            .decode(
                from: .tokens([1]), tokenizer: tokenizer,
                inferenceEngine: MockConstrainedEngine(scriptedTokens: [49, 50]),
                samplingConfiguration: .greedy, options: InferenceOptions(maxTokens: 2),
                decoderOptions: decoderOptions)
            let iterator = stream.makeAsyncIterator()
            var texts: [String] = []
            for _ in 0..<2 { texts.append(try await iterator.next()?.text ?? "nil") }
            withUnsafeCurrentTask { $0?.cancel() }
            let end = try await iterator.next()
            return (texts + [end?.text ?? "nil"], stream.stopReason)
        }.value
        #expect(pipelined.0 == ["1", "2", "nil"])
        #expect(pipelined.1 != nil && pipelined.1 != .cancelled)
    }

    @Test("A cancelled read reports cancelled")
    func cancellation() async throws {
        let stopReason = try await Task {
            let stream = try await decode(MockEngine(tokens: [49], vocabSize: 256), maxTokens: 10)
            withUnsafeCurrentTask { $0?.cancel() }
            await #expect(throws: CancellationError.self) {
                for try await _ in stream {}
            }
            return stream.stopReason
        }.value
        #expect(stopReason == .cancelled)
    }

    @Test("Token IDs are recorded only when asked for, the stop token included")
    func tokenIds() async throws {
        let unrecorded = try await decode(MockEngine(tokens: [49, 2], vocabSize: 256), maxTokens: 10)
        _ = try await text(unrecorded)
        #expect(unrecorded.generatedTokenIds == nil)

        let recorded = try await decode(
            MockEngine(tokens: [49, 2], vocabSize: 256), maxTokens: 10, recordTokenIds: true)
        _ = try await text(recorded)
        #expect(recorded.generatedTokenIds == [49, 2])
        #expect(recorded.generatedTokenIds?.count == recorded.tokensGenerated)
    }

    @Test("ConstrainedGenerator refuses to record token IDs rather than ignore the option")
    func generatorRefusesTokenIds() async throws {
        let tokenizer = MockTokenizer()
        let engine = MockEngine(tokens: [49], vocabSize: 256)
        let generator = ConstrainedGenerator(
            engine: engine, tokenizer: tokenizer, vocabSize: 256, jsonSchema: #"{"type": "integer"}"#)
        #expect {
            _ = try generator.decode(
                from: .tokens([1]), tokenizer: tokenizer, inferenceEngine: engine, samplingConfiguration: .greedy,
                options: InferenceOptions(maxTokens: 3),
                decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: []), recordTokenIds: true))
        } throws: { error in
            guard case InferenceRuntimeError.unsupportedDecoderOption = error else { return false }
            return true
        }
    }

    @Test("Flushing held bytes at maxTokens does not add to tokensGenerated")
    func flushResultNotCountedAsGeneratedToken() async throws {
        // "\"" (34) opens a JSON string, then 0xF0 0x9F cuts off inside an emoji at maxTokens = 3.
        let scripted: [Int32] = [34, 0xF0, 0x9F]
        let tokenizer = MockTokenizer()
        let expected = tokenizer.decode(tokens: scripted.map(Int.init))
        let options = InferenceOptions(maxTokens: scripted.count)
        let decoderOptions = DecoderOptions(stopSequences: StopSequences(sequences: []))

        let constrained = try await ConstrainedDecodingStrategy(jsonSchema: #"{"type": "string"}"#, vocabSize: 256)
            .decode(
                from: .tokens([1]), tokenizer: tokenizer,
                inferenceEngine: MockEngine(tokens: scripted, vocabSize: 256),
                samplingConfiguration: .greedy, options: options, decoderOptions: decoderOptions)
        var constrainedResults: [GenerationResult] = []
        for try await result in constrained { constrainedResults.append(result) }
        #expect(constrainedResults.count == scripted.count + 1)
        #expect(constrainedResults.last?.tokenId == 0)
        #expect(constrainedResults.map(\.text).joined() == expected)
        #expect(constrained.tokensGenerated == scripted.count)

        let pipelined = try await PipelinedConstrainedDecodingStrategy(
            jsonSchema: #"{"type": "string"}"#, vocabSize: 256
        )
        .decode(
            from: .tokens([1]), tokenizer: tokenizer,
            inferenceEngine: MockConstrainedEngine(scriptedTokens: scripted),
            samplingConfiguration: .greedy, options: options, decoderOptions: decoderOptions)
        var pipelinedResults: [GenerationResult] = []
        for try await result in pipelined { pipelinedResults.append(result) }
        #expect(pipelinedResults.last?.tokenId == 0)
        #expect(pipelinedResults.map(\.text).joined() == expected)
        #expect(pipelined.tokensGenerated == scripted.count)
    }
}
