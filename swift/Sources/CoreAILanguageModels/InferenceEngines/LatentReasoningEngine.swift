// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation
@preconcurrency import Metal

/// The single-trajectory stepper of `LatentReasoningDecoder` for a latent-reasoning bundle, with
/// every tensor on the GPU: the KV cache, the step inputs, the `logits` output (bound in place by
/// `LatentControlGraph`) and `latent_next` (fed back as the next latent step's input without a
/// copy, ping-ponging between two buffers).
///
/// Token batches go through the `prefill` graph except their last token, so `main` always runs at
/// q = 1. `step` only encodes; work runs in order on `commandQueue`, so a control-graph run on the
/// same queue reads the step's logits once it completes. The decoder waits for each step's readout
/// before it encodes the next (see `LatentReasoningPipelinedEngine` for the variant that does not).
package final class LatentReasoningEngine: LatentReasoningStepper {
    package var commandQueue: MTLCommandQueue { model.commandQueue }
    package var vocabSize: Int { model.vocabSize }

    private let model: LatentDecoderModel
    /// `use_latent` = 0 and = 1.
    private let useLatentBuffers: [MTLBuffer]
    /// `latent_next` (`[1, 1, hidden]`) of the last two forwards.
    private let latentBuffers: [MTLBuffer]
    /// Index into `latentBuffers` of the last forward's `latent_next`.
    private var latestLatent = 0
    private let logitsBuffer: MTLBuffer

    package init(config: ModelConfig, main preparedModel: PreparedModel, options: EngineOptions) throws {
        let model = try LatentDecoderModel(
            config: config, main: preparedModel, options: options, queueLabel: "LatentReasoningEngine.queue")
        self.model = model
        self.useLatentBuffers = try (0..<2).map { flag in
            let b = try model.makeBuffer(8, label: "use_latent")
            switch model.useLatentType {
            case .int32: b.contents().assumingMemoryBound(to: Int32.self).pointee = Int32(flag)
            case .float16: b.contents().assumingMemoryBound(to: Float16.self).pointee = Float16(Float(flag))
            case .float32: b.contents().assumingMemoryBound(to: Float.self).pointee = Float(flag)
            default:
                throw InferenceRuntimeError.invalidInputType(
                    "use_latent: unsupported scalar type \(model.useLatentType)")
            }
            return b
        }
        self.latentBuffers = try (0..<2).map { _ in try model.makeBuffer(model.hiddenSize * 2, label: "latent_next") }
        self.logitsBuffer = try model.makeBuffer(model.logitsStrides(rows: 1)[1] * 2, label: "logits")
        CLILogger.log(
            "Latent reasoning engine: hidden \(model.hiddenSize), prefill chunk \(model.chunkSize)",
            component: "LatentReasoning")
    }

    // MARK: - LatentReasoningStepper

    package func resetTrajectory() async throws {
        await model.stream.currentWorkCompleted()
        model.rewind(to: 0)
        latestLatent = 0
    }

    package func step(_ input: LatentReasoningStepInput) async throws -> LatentReasoningLogits {
        switch input {
        case .tokens(let tokens):
            guard let last = tokens.last else {
                throw InferenceRuntimeError.invalidState("Cannot step an empty token batch")
            }
            // The prefill graph fills the KV cache without logits; the last token runs on `main`.
            var remaining = tokens.dropLast()[...]
            while !remaining.isEmpty {
                let chunk = remaining.prefix(model.chunkSize)
                try model.encodePrefill(chunk)
                remaining = remaining.dropFirst(chunk.count)
            }
            return try encodeMain(token: last)
        case .latent:
            return try encodeMain(token: nil)
        }
    }

    package func latentNext() async -> [Float16] {
        await model.stream.currentWorkCompleted()
        let p = latentBuffers[latestLatent].contents().assumingMemoryBound(to: Float16.self)
        return Array(UnsafeBufferPointer(start: p, count: model.hiddenSize))
    }

    /// Teacher-forces `continuation` after `context` from a fresh trajectory, in token mode
    /// (`use_latent` = 0), and returns for each continuation token the `vocabSize` logits that
    /// predict it. `context` is one token batch (the `prefill` graph, then `main` on its last
    /// token); every continuation token but the last then runs through `main` alone.
    package func scoreForcedContinuation(context: [Int32], continuation: [Int32]) async throws -> [[Float16]] {
        guard !context.isEmpty, !continuation.isEmpty else {
            throw InferenceRuntimeError.invalidArgument(
                "scoring needs a non-empty context and continuation, got \(context.count) and \(continuation.count)")
        }
        try await resetTrajectory()
        var rows: [[Float16]] = []
        rows.reserveCapacity(continuation.count)
        var logits = try await step(.tokens(context))
        for (i, token) in continuation.enumerated() {
            // One logits buffer serves every step: read it before encoding the next.
            await model.stream.currentWorkCompleted()
            rows.append(logits.copy(count: model.vocabSize))
            if i + 1 < continuation.count {
                logits = try await step(.tokens([token]))
            }
        }
        return rows
    }

    // MARK: - Encoding

    /// Encodes `main` on `token` (nil: one latent step on the last `latent_next`).
    private func encodeMain(token: Int32?) throws -> LatentReasoningLogits {
        try model.writeTokens([token ?? 0])
        try model.encodeMain(
            q: 1, inputIds: try model.tokenIdsValue(count: 1), latentIn: latentBuffers[latestLatent],
            latentInOffset: 0, useLatent: model.useLatentValue(buffer: useLatentBuffers[token == nil ? 1 : 0]),
            logits: logitsBuffer, latentOut: latentBuffers[1 - latestLatent])
        latestLatent = 1 - latestLatent
        return LatentReasoningLogits(buffer: logitsBuffer, offset: 0)
    }
}
