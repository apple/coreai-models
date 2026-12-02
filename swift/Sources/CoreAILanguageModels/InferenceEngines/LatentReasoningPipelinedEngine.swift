// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation
@preconcurrency import Metal
import MetalPerformanceShadersGraph

/// The pipelined latent-reasoning engine: each step's decision runs on the GPU right after its
/// forward (`LatentPipelineControlGraph`, on the same queue), and writes the inputs the next forward
/// binds, so up to `depth` steps are in flight and the GPU never waits for the CPU between steps.
/// The CPU reads each step's record when it completes and drives the trajectory from it (detokenizing,
/// budget, tool tags); at a stop it drains the in-flight steps and rewinds past them.
///
/// Unit `u` is forward `f_u` plus the control step after it. Per pipeline slot `u % depth`: the record
/// `f_u` reads (`input_ids` at byte 0, `use_latent` at byte 4; written by the previous unit's control
/// step, or by the CPU for a run's first unit), its logits, and its `latent_next` (the next forward's
/// `latent_in`). The control step of unit `u` reads slot `u`'s record and logits and the presence
/// table `u % 2`, and writes slot `u + 1`'s record and presence table `(u + 1) % 2`.
///
/// Every run starts with the GPU idle: the fed tokens go through the `prefill` graph, all but the
/// last, and the last through `main` as the run's first unit. The KV rows of steps run past a stop are
/// left in place and overwritten later; the presence table, the state, and the draw index are rebuilt
/// from the CPU's at the next run.
package final class LatentReasoningPipelinedEngine: LatentReasoningPipeline {
    /// Units in flight.
    static let depth = 3

    package var commandQueue: MTLCommandQueue { model.commandQueue }
    package var vocabSize: Int { model.vocabSize }

    private let model: LatentDecoderModel
    private let control: LatentPipelineControlGraph
    private let recordBuffers: [MTLBuffer]
    private let logitsBuffers: [MTLBuffer]
    private let latentBuffers: [MTLBuffer]
    private let presenceBuffers: [MTLBuffer]
    private let randomsBuffer: MTLBuffer
    private let recordData: [MPSGraphTensorData]
    private let logitsData: [MPSGraphTensorData]
    private let presenceData: [MPSGraphTensorData]
    private let randomsData: MPSGraphTensorData
    /// The next unit's index; slots rotate across runs.
    private var nextUnit = 0

    /// `reasoning` sets the control graph: sampling, latent bounds, special tokens, and one draw per
    /// text step of `maxResponseTokens`.
    package init(
        config: ModelConfig, main preparedModel: PreparedModel, options: EngineOptions,
        reasoning: LatentReasoningConfig
    ) throws {
        let model = try LatentDecoderModel(
            config: config, main: preparedModel, options: options, queueLabel: "LatentReasoningPipelinedEngine.queue")
        guard model.useLatentType == .int32 else {
            throw InferenceRuntimeError.invalidInputType(
                "\(config.name): the pipelined latent-reasoning engine needs an int32 "
                    + "'\(LatentDecoderModel.useLatentInputName)', got \(model.useLatentType)")
        }
        let control = try LatentPipelineControlGraph(
            device: model.device,
            configuration: LatentPipelineControlGraph.Configuration(reasoning, vocabSize: model.vocabSize))
        let depth = Self.depth
        let logitsBytes = try model.logitsStrides(rows: 1)[1] * 2
        self.model = model
        self.control = control
        self.recordBuffers = try (0..<depth).map { _ in
            try model.makeBuffer(LatentPipelineControlGraph.Record.byteCount, label: "step_record")
        }
        self.logitsBuffers = try (0..<depth).map { _ in try model.makeBuffer(logitsBytes, label: "logits") }
        self.latentBuffers = try (0..<depth).map { _ in try model.makeBuffer(model.hiddenSize * 2, label: "latent_next")
        }
        self.presenceBuffers = try (0..<2).map { _ in try model.makeBuffer(model.vocabSize * 2, label: "presence") }
        self.randomsBuffer = try model.makeBuffer(control.configuration.randomCount * 4, label: "randoms")
        self.recordData = recordBuffers.map { control.recordData($0) }
        self.logitsData = logitsBuffers.map { control.logitsData($0) }
        self.presenceData = presenceBuffers.map { control.presenceData($0) }
        self.randomsData = control.randomsData(randomsBuffer)
        CLILogger.log(
            "Latent reasoning pipelined engine: depth \(depth), hidden \(model.hiddenSize), chunk \(model.chunkSize)",
            component: "LatentReasoning")
    }

    // MARK: - LatentReasoningPipeline

    package func resetTrajectory(randoms: [Float]) async throws {
        let capacity = control.configuration.randomCount
        guard randoms.count <= capacity else {
            throw InferenceRuntimeError.invalidArgument(
                "\(randoms.count) draws exceed the control graph's table of \(capacity) (max_response_tokens)")
        }
        await model.stream.currentWorkCompleted()
        model.rewind(to: 0)
        let p = randomsBuffer.contents().assumingMemoryBound(to: Float.self)
        p.update(repeating: 0, count: capacity)
        for (i, r) in randoms.enumerated() { p[i] = r }
    }

    package func run(
        feeding tokens: [Int32], from state: LatentStepState, presence: LatentPresenceBuffer, maxSteps: Int,
        onStep: (LatentStepReport) throws -> Bool
    ) async throws -> LatentPipelineTiming {
        guard let last = tokens.last else {
            throw InferenceRuntimeError.invalidState("Cannot feed an empty token batch")
        }
        guard presence.vocabSize == model.vocabSize else {
            throw InferenceRuntimeError.invalidArgument(
                "presence table of \(presence.vocabSize) ids, vocab \(model.vocabSize)")
        }
        guard maxSteps > 0 else { return LatentPipelineTiming(steps: 0, seconds: 0) }

        // The GPU is idle: every run drains before it returns.
        var remaining = tokens[...]
        while remaining.count > 1 {
            let chunk = remaining.prefix(min(model.chunkSize, remaining.count - 1))
            try model.encodePrefill(chunk)
            remaining = remaining.dropFirst(chunk.count)
        }
        let first = nextUnit
        let firstPosition = model.position
        LatentPipelineControlGraph.Record(state: state, nextInput: last).write(to: recordBuffers[first % Self.depth])
        presenceBuffers[first % 2].contents().copyMemory(
            from: presence.buffer.contents(), byteCount: model.vocabSize * MemoryLayout<Float16>.size)

        // Unit u reports step u + 1. One unit past maxSteps keeps the forward of the last reported
        // step's input encoded before its report is handled.
        let lastUnit = first + maxSteps
        let (reports, continuation) = AsyncThrowingStream<
            (Int, LatentPipelineControlGraph.Record, ContinuousClock.Instant), Error
        >
        .makeStream()
        var encoded = first - 1
        func encodeUnit() throws {
            encoded += 1
            try encode(unit: encoded, continuation: continuation)
        }
        var stop: Int?
        var timing = LatentPipelineTiming(steps: 0, seconds: 0)
        var failure: Error?
        do {
            while encoded < min(first + Self.depth - 1, lastUnit) { try encodeUnit() }
            var pending: [Int: (LatentPipelineControlGraph.Record, ContinuousClock.Instant)] = [:]
            var next = first + 1
            var received = 0
            var firstDone: ContinuousClock.Instant?
            for try await (step, record, done) in reports {
                received += 1
                pending[step] = (record, done)
                // Completions are handled in step order; after the stop they only drain.
                while stop == nil, let (record, done) = pending.removeValue(forKey: next) {
                    let firstAt = firstDone ?? done
                    firstDone = firstAt
                    timing = LatentPipelineTiming(steps: next - first - 1, seconds: (done - firstAt).inSeconds)
                    let report = try record.report()
                    if try !onStep(report) || next == first + maxSteps {
                        stop = next
                    } else if encoded < lastUnit {
                        try encodeUnit()
                    }
                    next += 1
                }
                if stop != nil && received == encoded - first + 1 { break }
            }
        } catch {
            failure = error
        }
        continuation.finish()
        if failure != nil {
            // Units may still be in flight.
            await drainQueue()
        }
        await model.stream.currentWorkCompleted()
        nextUnit = encoded + 1
        if let failure { throw failure }
        guard let stop else {
            throw InferenceRuntimeError.invalidState("pipelined run ended before step \(first + maxSteps)")
        }
        // Keep the forwards through that of the stop step's input (unit `stop`).
        model.rewind(to: firstPosition + stop - first + 1)
        return timing
    }

    // MARK: - Encoding

    /// Encodes forward `f_u` and its control step; the control step's completion yields step `u + 1`.
    private func encode(
        unit u: Int,
        continuation: AsyncThrowingStream<(Int, LatentPipelineControlGraph.Record, ContinuousClock.Instant), Error>
            .Continuation
    ) throws {
        let depth = Self.depth
        let slot = u % depth
        let nextSlot = (u + 1) % depth
        let record = recordBuffers[slot]
        try model.encodeMain(
            q: 1,
            inputIds: try model.tokenIdsValue(
                buffer: record, byteOffset: LatentPipelineControlGraph.Record.nextInputOffset, count: 1),
            latentIn: latentBuffers[(u + depth - 1) % depth], latentInOffset: 0,
            useLatent: model.useLatentValue(
                buffer: record, byteOffset: LatentPipelineControlGraph.Record.useLatentOffset),
            logits: logitsBuffers[slot], latentOut: latentBuffers[slot])
        let output = recordBuffers[nextSlot]
        control.encode(
            on: model.commandQueue, logits: logitsData[slot], presence: presenceData[u % 2], record: recordData[slot],
            randoms: randomsData, recordOut: recordData[nextSlot], presenceOut: presenceData[(u + 1) % 2]
        ) { [output] error in
            if let error {
                continuation.finish(throwing: error)
            } else {
                // Copied before the slot is reused: unit u + depth is encoded only after this step is handled.
                continuation.yield((u + 1, LatentPipelineControlGraph.Record(buffer: output), .now))
            }
        }
    }

    /// Waits for the work committed to the queue so far: an empty command buffer committed after it
    /// completes after it on the in-order queue.
    private func drainQueue() async {
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            guard let commandBuffer = model.commandQueue.makeCommandBuffer() else {
                done.resume()
                return
            }
            commandBuffer.addCompletedHandler { _ in done.resume() }
            commandBuffer.commit()
        }
    }
}
