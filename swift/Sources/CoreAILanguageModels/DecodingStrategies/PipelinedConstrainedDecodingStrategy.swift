// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import Synchronization
import Tokenizers

private let defaultMaxConstrainedTokens = 512

private final class SingleUseFlag: Sendable {
    private let value = Atomic<Bool>(false)
    func testAndSet() -> Bool {
        value.exchange(true, ordering: .acquiring)
    }
}

/// Grammar-constrained decoding strategy using the GPU pipelined engine.
///
/// Unlike `ConstrainedDecodingStrategy` which forces the sequential engine path
/// (CPU logits -> mask -> CPU sample), this strategy applies the xgrammar bitmask
/// directly inside the MPSGraph sampler on GPU -- eliminating the ~296KB logit
/// transfer and CPU-side softmax/sampling per token.
///
/// Only used when the engine conforms to `ConstrainedGenerationCapable`. The routing logic in
/// `CoreAILanguageModel` selects this strategy based on engine type.
public struct PipelinedConstrainedDecodingStrategy: DecodingStrategy {
    private let jsonSchema: String
    private let vocabSizeOverride: Int?
    private let maxWhitespaceCount: Int?

    /// - Parameters:
    ///   - jsonSchema: A valid JSON schema string that constrains output structure.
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
    ) async throws -> PipelinedConstrainedSequence {
        // The grammar takes the stop strings it can: one matched as text could end the reply inside a value.
        let stopSequences = decoderOptions.stopSequences.constrained
        guard let constrainedEngine = inferenceEngine as? any ConstrainedGenerationCapable else {
            throw InferenceRuntimeError.invalidArgument(
                "PipelinedConstrainedDecodingStrategy requires a ConstrainedGenerationCapable engine")
        }

        let vocabSize = vocabSizeOverride ?? ConstrainedDecodingStrategy.deriveVocabSize(from: tokenizer)
        guard let vocabSize else {
            throw InferenceRuntimeError.invalidArgument(
                "Cannot determine vocabulary size from tokenizer. "
                    + "Pass vocabSize explicitly via the model metadata."
            )
        }

        let stopTokenIds = stopSequences.singleTokenStopIds

        let session = try constrainedEngine.getOrCreateConstrainedSession(
            jsonSchema: jsonSchema,
            tokenizer: tokenizer,
            vocabSize: vocabSize,
            stopTokenIds: stopTokenIds,
            maxWhitespaceCount: maxWhitespaceCount
        )

        let inputTokens = try PromptUtils.maybeApplyTokenizerChatTemplate(input, tokenizer: tokenizer)
            .map(Int32.init)
        let maxTokens = options.maxTokens ?? defaultMaxConstrainedTokens

        CLILogger.log(
            "Starting GPU pipelined constrained decoding (vocabSize=\(vocabSize), maxTokens=\(maxTokens))",
            component: "PipelinedConstrained")

        return PipelinedConstrainedSequence(
            session: session,
            inputTokens: inputTokens,
            maxTokens: maxTokens,
            tokenizer: tokenizer,
            engine: constrainedEngine,
            samplingConfiguration: samplingConfiguration,
            stopSequences: stopSequences,
            tokenIds: decoderOptions.recordTokenIds ? TokenIdStore() : nil
        )
    }
}

// MARK: - PipelinedConstrainedSequence

/// Single-use async sequence of `GenerationResult` produced by pipelined constrained decoding.
///
/// The engine's background Task owns session lifetime: it returns the session to
/// cache in its `defer` block after generation completes (normal, error, or cancel).
/// The iterator does not manage session lifecycle.
public struct PipelinedConstrainedSequence: AsyncSequence, DecodeOutcomeReporting {
    public typealias Element = GenerationResult
    public typealias Failure = Error

    /// Why the stream ended and how many tokens it took, written by the iterator.
    fileprivate let outcome = StopReasonStore()
    fileprivate let tokenCount = TokenCountStore()

    public var stopReason: StopReason? { outcome.stopReason }

    public var tokensGenerated: Int { tokenCount.count }

    public func generatedTokenIds(from start: Int) -> [Int32]? { tokenIds?.ids(from: start) }

    fileprivate let session: ConstrainedSessionHandle
    fileprivate let inputTokens: [Int32]
    fileprivate let maxTokens: Int
    let tokenizer: any Tokenizer
    let engine: any ConstrainedGenerationCapable
    let samplingConfiguration: SamplingConfiguration
    let stopSequences: StopSequences
    /// The generated token IDs, when the caller asked for them.
    fileprivate let tokenIds: TokenIdStore?

    /// Guards against multiple `makeAsyncIterator()` calls sharing the same session box.
    private let consumed = SingleUseFlag()

    public func makeAsyncIterator() -> Iterator {
        precondition(!consumed.testAndSet(), "PipelinedConstrainedSequence may only be iterated once")

        return Iterator(
            session: session,
            inputTokens: inputTokens,
            maxTokens: maxTokens,
            tokenizer: tokenizer,
            engine: engine,
            samplingConfiguration: samplingConfiguration,
            stopSequences: stopSequences,
            outcome: outcome,
            tokenCount: tokenCount,
            tokenIds: tokenIds
        )
    }
}

extension PipelinedConstrainedSequence {
    public final class Iterator: AsyncIteratorProtocol {
        public typealias Element = GenerationResult
        public typealias Failure = Error

        private let engine: any ConstrainedGenerationCapable
        private let samplingConfiguration: SamplingConfiguration
        private let session: ConstrainedSessionHandle

        private let inputTokens: [Int32]
        private let maxTokens: Int

        private var innerIterator: AsyncThrowingStream<Int32, Error>.AsyncIterator?
        /// The engine's stream, for why it ended when it ends without an error.
        private var engineStream: InferenceTokenSequence?
        private var generatedTokens: [Int32] = []
        private var textDecoder: StopSequenceDecoder
        private var endReason: StopReason?
        private var finished: Bool = false
        private let outcome: StopReasonStore
        private let tokenCount: TokenCountStore

        fileprivate init(
            session: ConstrainedSessionHandle,
            inputTokens: [Int32],
            maxTokens: Int,
            tokenizer: any Tokenizer,
            engine: any ConstrainedGenerationCapable,
            samplingConfiguration: SamplingConfiguration,
            stopSequences: StopSequences,
            outcome: StopReasonStore,
            tokenCount: TokenCountStore,
            tokenIds: TokenIdStore?
        ) {
            self.outcome = outcome
            self.tokenCount = tokenCount
            self.session = session
            self.inputTokens = inputTokens
            self.maxTokens = maxTokens
            self.textDecoder = StopSequenceDecoder(tokenizer: tokenizer, stops: stopSequences, tokenIds: tokenIds)
            self.engine = engine
            self.samplingConfiguration = samplingConfiguration
        }

        deinit {
            textDecoder.recordRemainingIds()
        }

        public func next() async throws -> GenerationResult? {
            if finished { return nil }

            // Lazily start the engine stream on first iteration
            if innerIterator == nil && endReason == nil {
                let stream = try await engine.generateConstrained(
                    with: inputTokens,
                    samplingConfiguration: samplingConfiguration,
                    maxTokens: maxTokens,
                    session: session
                )
                self.engineStream = stream
                self.innerIterator = stream.makeAsyncIterator()
            }

            do {
                while true {
                    if let endReason { return finish(endReason) }
                    if let result = textDecoder.nextResult() { return result }
                    // Only while the engine still has work: a reply that has ended is handed over whole.
                    try Task.checkCancellation()

                    // Safe to copy: AsyncThrowingStream.AsyncIterator is a class-backed
                    // reference type, so the copy shares the underlying stream state.
                    guard var iterator = self.innerIterator else {
                        return finish(.eos)
                    }

                    guard let tokenId = try await iterator.next() else {
                        self.innerIterator = nil
                        // The engine says when it was cancelled. Otherwise it stopped at the limit, or once
                        // the grammar accepted the end of sequence.
                        return finish(
                            engineStream?.stopReason ?? (generatedTokens.count >= maxTokens ? .maxTokens : .eos))
                    }
                    self.innerIterator = iterator
                    tokenCount.set(generatedTokens.count + 1)
                    if let stop = textDecoder.append(InferenceOutput(tokenId: tokenId)) {
                        self.innerIterator = nil
                        return finish(.stopSequence(stop))
                    }

                    generatedTokens.append(tokenId)
                }
            } catch {
                finished = true
                self.innerIterator = nil
                engineStream = nil
                textDecoder.recordRemainingIds()
                outcome.setIfUnset(error is CancellationError ? .cancelled : .error)
                throw error
            }
        }

        private func finish(_ reason: StopReason) -> GenerationResult? {
            engineStream = nil
            endReason = reason
            if let result = textDecoder.flush() { return result }
            finished = true
            outcome.setIfUnset(reason)
            return nil
        }
    }
}
