// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import Tokenizers

/// Grammar-constrained decoding strategy using xgrammar.
///
/// Conforms to `DecodingStrategy` so it can be used anywhere a decoding strategy is expected.
/// Streams `GenerationResult` tokens as they are generated, enabling incremental text display.
///
/// Uses xgrammar bitmask enforcement to ensure generated text conforms to a JSON schema.
/// Each step: (1) run one inference step to get logits, (2) apply the grammar bitmask
/// to zero out tokens that would violate the JSON schema, (3) sample from the masked
/// logits, (4) accept the token in the grammar matcher to advance the grammar state.
public struct ConstrainedDecodingStrategy: DecodingStrategy {
    /// The JSON schema that constrains generation output.
    private let jsonSchema: String

    /// Vocabulary size override. If nil, derived from tokenizer at generation time.
    private let vocabSizeOverride: Int?

    /// Most whitespace characters allowed between two JSON tokens; nil when unlimited.
    private let maxWhitespaceCount: Int?

    /// Initialize with a JSON schema string.
    ///
    /// - Parameters:
    ///   - jsonSchema: A valid JSON schema string that constrains output structure
    ///   - vocabSize: Optional vocabulary size override. If nil, derived from tokenizer.
    ///   - maxWhitespaceCount: Most whitespace characters allowed between two JSON tokens (default:
    ///     ``ConstrainedGenerationSession/defaultMaxWhitespaceCount``), or `nil` for no limit.
    public init(
        jsonSchema: String, vocabSize: Int? = nil,
        maxWhitespaceCount: Int? = ConstrainedGenerationSession.defaultMaxWhitespaceCount
    ) {
        self.jsonSchema = jsonSchema
        self.vocabSizeOverride = vocabSize
        self.maxWhitespaceCount = maxWhitespaceCount
    }

    // MARK: - DecodingStrategy conformance

    public func decode(
        from input: Input,
        tokenizer: any Tokenizer,
        inferenceEngine: any InferenceEngine,
        samplingConfiguration: SamplingConfiguration,
        options: InferenceOptions,
        decoderOptions: DecoderOptions
    ) async throws -> ConstrainedDecodedSequence {
        // Only the stops the grammar takes: it allows them once the JSON is complete, where a longer one
        // matched in the reply could end it inside a value.
        let stopSequences = StopSequences(
            sequences: (decoderOptions.stopSequences.singleTokenStopIds ?? []).map { [$0] })
        CLILogger.log(
            "Starting constrained decoding strategy with schema",
            component: "ConstrainedDecodingStrategy"
        )
        if decoderOptions.stopSequences.hasMultiTokenStops {
            CLILogger.log(
                "Warning: Multi-token stop sequences not supported by xgrammar, using single-token stops only",
                component: "ConstrainedDecodingStrategy")
        }

        // Eager setup
        let session = try Self.createSession(
            jsonSchema: jsonSchema,
            vocabSizeOverride: vocabSizeOverride,
            tokenizer: tokenizer,
            stopSequences: stopSequences,
            maxWhitespaceCount: maxWhitespaceCount
        )
        let inputTokens =
            try PromptUtils
            .maybeApplyTokenizerChatTemplate(input, tokenizer: tokenizer)
            .map(Int32.init)
        let maxTokens = options.maxTokens ?? 512

        try await inferenceEngine.reset()

        return ConstrainedDecodedSequence(
            prepared: ConstrainedDecodedSequence.Prepared(
                session: consume session,
                inputTokens: inputTokens,
                maxTokens: maxTokens,
                tokenIds: decoderOptions.recordTokenIds ? TokenIdStore() : nil
            ),
            tokenizer: tokenizer,
            inferenceEngine: inferenceEngine,
            samplingConfiguration: samplingConfiguration,
            stopSequences: stopSequences
        )
    }

    // MARK: - Private helpers

    /// Create a constrained generation session with stop token extraction.
    fileprivate static func createSession(
        jsonSchema: String,
        vocabSizeOverride: Int?,
        tokenizer: any Tokenizer,
        stopSequences: StopSequences,
        maxWhitespaceCount: Int?
    ) throws -> ConstrainedGenerationSession {
        guard let vocabSize = vocabSizeOverride ?? Self.deriveVocabSize(from: tokenizer) else {
            throw InferenceRuntimeError.invalidArgument(
                "Cannot determine vocabulary size from tokenizer. "
                    + "Pass vocabSize explicitly via CoreAIRunner or ModelBundle metadata."
            )
        }

        let stopTokenIds = stopSequences.singleTokenStopIds

        let session = try ConstrainedGenerationSession(
            jsonSchema: jsonSchema,
            tokenizer: tokenizer,
            vocabSize: vocabSize,
            stopTokenIds: stopTokenIds,
            maxWhitespaceCount: maxWhitespaceCount
        )
        CLILogger.log(
            "Constrained session created (vocabSize=\(vocabSize), stopTokenIds=\(stopTokenIds ?? []))",
            component: "ConstrainedDecodingStrategy")
        return session
    }

    /// Run one inference step: get logits, apply mask, sample, accept.
    /// Returns `(nil, nil)` if generation should stop.
    fileprivate static func generateOneToken(
        inputTokens: [Int32],
        generatedTokens: [Int32],
        session: inout ConstrainedGenerationSession,
        inferenceEngine: any InferenceEngine,
        samplingConfiguration: SamplingConfiguration,
        constrainedOptions: InferenceOptions
    ) async throws -> (Int32?, [LogitsScalarType]?) {
        var rawLogits: [LogitsScalarType]? = nil
        for try await output in try await inferenceEngine.generate(
            with: inputTokens,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: constrainedOptions
        ) {
            rawLogits = output.logits
            break
        }
        guard let logits = rawLogits else {
            throw ConstrainedGenerationError.generationFailed("No logits returned from engine")
        }

        var maskedLogits = logits
        if samplingConfiguration.needsRepetitionPenalty,
            let penalty = samplingConfiguration.repetitionPenalty
        {
            let window =
                samplingConfiguration.repetitionPenaltyWindow.map { min($0, generatedTokens.count) }
                ?? generatedTokens.count
            RepetitionPenaltyProcessor.apply(
                to: &maskedLogits,
                recentTokenIds: generatedTokens.suffix(window),
                penalty: Float(penalty)
            )
        }
        if samplingConfiguration.needsAdditiveLogitProcessing {
            let window =
                samplingConfiguration.repetitionPenaltyWindow.map { min($0, generatedTokens.count) }
                ?? generatedTokens.count
            AdditivePenaltyProcessor.apply(
                to: &maskedLogits,
                recentTokenIds: generatedTokens.suffix(window),
                frequencyPenalty: samplingConfiguration.frequencyPenalty ?? 0,
                presencePenalty: samplingConfiguration.presencePenalty ?? 0,
                logitBias: samplingConfiguration.logitBias
            )
        }
        // Apply the grammar mask last so its token bans stay authoritative over any bias.
        _ = session.applyMask(to: &maskedLogits)

        let bestToken = samplingConfiguration.sampleToken(from: &maskedLogits, step: generatedTokens.count)

        if !session.acceptToken(bestToken) {
            return (nil, nil)
        }
        return (bestToken, logits)
    }

    // MARK: - Vocabulary size derivation

    /// Derive vocabulary size from a tokenizer using binary search.
    static func deriveVocabSize(from tokenizer: any Tokenizer) -> Int? {
        var low = 0
        var high = 524_288

        // Binary search for the last valid token ID
        while low < high {
            let mid = (low + high) / 2
            if tokenizer.convertIdToToken(mid) != nil {
                low = mid + 1
            } else {
                high = mid
            }
        }

        if low == 0 {
            CLILogger.log(
                "Warning: Could not determine vocab size from tokenizer — grammar mask may be wrong",
                component: "ConstrainedDecodingStrategy")
            return nil
        }
        return low
    }
}

// MARK: - ConstrainedDecodedSequence

extension ConstrainedDecodingStrategy {
    /// Async sequence of `GenerationResult` produced by `decode()`.
    public struct ConstrainedDecodedSequence: AsyncSequence, DecodeOutcomeReporting {
        public typealias Element = GenerationResult
        public typealias Failure = Error

        fileprivate let prepared: Prepared
        let tokenizer: any Tokenizer
        let inferenceEngine: any InferenceEngine
        let samplingConfiguration: SamplingConfiguration
        let stopSequences: StopSequences

        public func makeAsyncIterator() -> Iterator {
            Iterator(
                prepared: prepared,
                tokenizer: tokenizer,
                inferenceEngine: inferenceEngine,
                samplingConfiguration: samplingConfiguration,
                stopSequences: stopSequences
            )
        }

        public var stopReason: StopReason? { prepared.outcome.stopReason }

        public var tokensGenerated: Int { prepared.tokenCount.count }

        public func generatedTokenIds(from start: Int) -> [Int32]? { prepared.tokenIds?.ids(from: start) }
    }
}

extension ConstrainedDecodingStrategy.ConstrainedDecodedSequence {
    /// Holds the eagerly-created, move-only generation session together with the tokenized prompt and token budget.
    fileprivate final class Prepared {
        var session: ConstrainedGenerationSession?
        let inputTokens: [Int32]
        let maxTokens: Int
        /// Why the stream ended, for ``ConstrainedDecodedSequence/stopReason``.
        let outcome = StopReasonStore()
        /// Tokens sampled, the one that ended the reply included, for ``tokensGenerated``.
        let tokenCount = TokenCountStore()
        /// Their IDs, when the caller asked for them.
        let tokenIds: TokenIdStore?

        init(
            session: consuming ConstrainedGenerationSession,
            inputTokens: [Int32],
            maxTokens: Int,
            tokenIds: TokenIdStore?
        ) {
            self.session = consume session
            self.inputTokens = inputTokens
            self.maxTokens = maxTokens
            self.tokenIds = tokenIds
        }
    }
}

extension ConstrainedDecodingStrategy.ConstrainedDecodedSequence {
    public final class Iterator: AsyncIteratorProtocol {
        public typealias Element = GenerationResult
        public typealias Failure = Error

        private let inferenceEngine: any InferenceEngine
        private let samplingConfiguration: SamplingConfiguration
        private let stopSequences: StopSequences
        private let constrainedOptions = InferenceOptions.guided(maxTokens: 1)

        // Generation state, seeded eagerly from the prepared setup.
        private var session: ConstrainedGenerationSession?
        private var inputTokens: [Int32]
        private let maxTokens: Int
        private var generatedTokens: [Int32] = []
        private var textDecoder: StopSequenceDecoder
        private var tokenStep: Int = 0
        private var endReason: StopReason?
        private var finished: Bool = false
        private let outcome: StopReasonStore
        private let tokenCount: TokenCountStore

        fileprivate init(
            prepared: ConstrainedDecodingStrategy.ConstrainedDecodedSequence.Prepared,
            tokenizer: any Tokenizer,
            inferenceEngine: any InferenceEngine,
            samplingConfiguration: SamplingConfiguration,
            stopSequences: StopSequences
        ) {
            // Take ownership of the move-only session prepared by `decode()`.
            self.session = prepared.session.take()
            self.inputTokens = prepared.inputTokens
            self.maxTokens = prepared.maxTokens
            self.outcome = prepared.outcome
            self.tokenCount = prepared.tokenCount
            self.textDecoder = StopSequenceDecoder(
                tokenizer: tokenizer, stops: stopSequences, tokenIds: prepared.tokenIds, yieldsEmptyText: true)
            self.inferenceEngine = inferenceEngine
            self.samplingConfiguration = samplingConfiguration
            self.stopSequences = stopSequences
        }

        deinit {
            // A consumer that stops reading early leaves tokens whose results it never asked for.
            textDecoder.recordRemainingIds()
        }

        public func next() async throws -> GenerationResult? {
            if finished { return nil }
            do {
                return try await nextDelta()
            } catch {
                finished = true
                textDecoder.recordRemainingIds()
                outcome.setIfUnset(error is CancellationError ? .cancelled : .error)
                throw error
            }
        }

        private func nextDelta() async throws -> GenerationResult? {
            if let endReason { return finish(endReason) }
            if let result = textDecoder.nextResult() { return result }

            while tokenStep < maxTokens {
                try Task.checkCancellation()

                guard var session = self.session.take() else {
                    return finish(.error)
                }
                if session.isTerminated {
                    return finish(.eos)
                }

                // If this throws, the session is dropped: generation failed, no further use.
                let result = try await ConstrainedDecodingStrategy.generateOneToken(
                    inputTokens: inputTokens,
                    generatedTokens: generatedTokens,
                    session: &session,
                    inferenceEngine: inferenceEngine,
                    samplingConfiguration: samplingConfiguration,
                    constrainedOptions: constrainedOptions
                )

                let terminatedAfterAccept = session.isTerminated
                self.session = consume session

                guard let bestToken = result.0, let logits = result.1 else {
                    return finish(.error)
                }

                inputTokens.append(bestToken)
                generatedTokens.append(bestToken)
                tokenCount.set(generatedTokens.count)
                tokenStep += 1

                if terminatedAfterAccept, !stopSequences.matches(recentTokens: [bestToken]) {
                    textDecoder.appendStopToken(bestToken)
                    return finish(.eos)
                }

                let decodeSpan = InstrumentsProfiler.beginDecode(step: tokenStep)
                let stop = textDecoder.append(InferenceOutput(tokenId: bestToken, logits: logits))
                decodeSpan.end()

                if let stop { return finish(.stopSequence(stop)) }
                if let result = textDecoder.nextResult() { return result }
            }

            return finish(.maxTokens)
        }

        /// Ends the stream with `reason`, once the text the decoder still holds has been returned.
        private func finish(_ reason: StopReason) -> GenerationResult? {
            endReason = reason
            if let result = textDecoder.flush() { return result }
            finished = true
            outcome.setIfUnset(reason)
            return nil
        }
    }
}
