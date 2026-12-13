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
        try reasoning.validate(vocabSize: model.vocabSize)
        let control = try LatentPipelineControlGraph(
            device: model.device,
            configuration: LatentPipelineControlGraph.Configuration(reasoning, vocabSize: model.vocabSize))
        let depth = Self.depth
        let logitsBytes = model.logitsBytes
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

        // Every earlier run drains before it returns. The chunks below write the state the first
        // unit reads, so wait for them before that unit is encoded.
        var remaining = tokens[...]
        var encodedChunk = false
        while remaining.count > 1 {
            let chunk = remaining.prefix(min(model.chunkSize, remaining.count - 1))
            try model.encodePrefill(chunk)
            encodedChunk = true
            remaining = remaining.dropFirst(chunk.count)
        }
        if encodedChunk { await model.stream.currentWorkCompleted() }
        let firstPosition = model.position
        var window = LatentPipelineWindow(
            first: nextUnit, firstPosition: firstPosition, maxSteps: maxSteps,
            maxContextLength: model.maxContextLength)
        let first = window.first
        LatentPipelineControlGraph.Record(state: state, nextInput: last).write(to: recordBuffers[first % Self.depth])
        presenceBuffers[first % 2].contents().copyMemory(
            from: presence.buffer.contents(), byteCount: model.vocabSize * MemoryLayout<Float16>.size)

        let (reports, continuation) = AsyncThrowingStream<
            (Int, LatentPipelineControlGraph.Record, ContinuousClock.Instant), Error
        >
        .makeStream()
        func encodeUnit() throws {
            try encode(unit: window.advance(), continuation: continuation)
        }
        var stop: Int?
        var timing = LatentPipelineTiming(steps: 0, seconds: 0)
        var failure: Error?
        do {
            repeat { try encodeUnit() } while window.encodesAhead(depth: Self.depth)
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
                    if try !onStep(report) || next == window.lastUnit {
                        stop = next
                    } else {
                        if window.canEncode { try encodeUnit() }
                        try window.requireForward(ofStep: next)
                    }
                    next += 1
                }
                if stop != nil && received == window.encoded - first + 1 { break }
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
        nextUnit = window.encoded + 1
        if let failure { throw failure }
        guard let stop else {
            throw InferenceRuntimeError.invalidState("pipelined run ended before step \(window.lastUnit)")
        }
        model.rewind(to: window.keptPosition(stop: stop))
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
            inputIds: try model.tokenIdsValue(
                buffer: record, byteOffset: LatentPipelineControlGraph.Record.nextInputOffset, count: 1),
            latentIn: latentBuffers[(u + depth - 1) % depth],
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

/// The units one pipelined run encodes. Unit `u` forwards step `u`'s input (step `first`'s is the
/// last fed token) at position `firstPosition + u - first` and reports step `u + 1`; up to `depth`
/// units are in flight. Units past the context are never encoded ahead: the run fails only when a
/// step it goes on from needs its input forwarded past the context, where the synchronous engine's
/// forward fails too.
struct LatentPipelineWindow: Equatable {
    let first: Int
    let firstPosition: Int
    /// The forward of the last reported step's input: one unit past `maxSteps` keeps it encoded
    /// before that step's report is handled.
    let lastUnit: Int
    /// The last unit encoded ahead: `lastUnit`, or the last whose forward fits the context.
    let encodeLimit: Int
    /// The last unit encoded so far.
    private(set) var encoded: Int

    init(first: Int, firstPosition: Int, maxSteps: Int, maxContextLength: Int) {
        self.first = first
        self.firstPosition = firstPosition
        lastUnit = first + maxSteps
        encodeLimit = min(lastUnit, first + maxContextLength - firstPosition - 1)
        encoded = first - 1
    }

    /// Takes the next unit to encode.
    mutating func advance() -> Int {
        encoded += 1
        return encoded
    }

    /// Whether another unit goes in flight before the first report (the run's first unit is
    /// always encoded, so a run that starts past the context fails on its forward).
    func encodesAhead(depth: Int) -> Bool { encoded < min(first + depth - 1, encodeLimit) }

    /// Whether a handled step that goes on encodes one more unit ahead.
    var canEncode: Bool { encoded < encodeLimit }

    /// Throws unless the input of `step`, which the run goes on from, is forwarded (unit `step`).
    func requireForward(ofStep step: Int) throws {
        guard encoded >= step else {
            throw InferenceRuntimeError.invalidState(
                "Context full: step \(step - first) of the run needs position \(firstPosition + step - first)")
        }
    }

    /// The positions kept after the run stops at `stop`: through the forward of its input (unit
    /// `stop`), when it fit the context.
    func keptPosition(stop: Int) -> Int { firstPosition + min(stop, encoded) - first + 1 }
}
