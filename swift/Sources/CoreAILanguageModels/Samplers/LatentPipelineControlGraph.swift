// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// One step of the pipelined latent-reasoning loop on the GPU (B = 1): the decision of
/// `LatentReasoningDecoder` for the step, the state transition, and the next forward's inputs, with
/// nothing read back by the CPU in between.
///
/// Reads the step's logits, the presence table, the previous step's `Record` (the state) and the
/// trajectory's table of uniform draws; writes this step's `Record` (which the next forward binds
/// for `input_ids` and `use_latent`, and the next step reads as its state) and the updated presence
/// table. The two outputs must be other buffers than the inputs (ping-pong them per step).
///
/// - **Text mode**: the `LatentControlGraph` text pick (`LatentControlGraph.textToken`, the same
///   stages) under the think state's mask, with draw `randoms[textSteps]`. The token is the next
///   input; `<latent>` enters latent mode, `<think>` / `</think>` set / clear the think state, and
///   the token is marked in the presence table.
/// - **Latent mode**: the exit readout is the raw-logit argmax. At `max_latent_steps` fed vectors
///   (`forcedExit`), or from `min_latent_steps` on when the readout is `</latent>` (`anchorExit`), the
///   next input is the `</latent>` token (marked in the presence table) and text mode resumes;
///   otherwise the next input is `latent_next` (`use_latent` = 1) and the span count grows.
final class LatentPipelineControlGraph: @unchecked Sendable {
    struct Configuration: Equatable, Sendable {
        var sampling: LatentControlGraph.Configuration
        var latentOpenTokenId: Int32
        var thinkOpenTokenId: Int32
        var thinkCloseTokenId: Int32
        var minLatentSteps: Int
        /// 0 = no cap.
        var maxLatentSteps: Int
        /// The presence-table value of a seen id (`LatentPresenceBuffer.marker`).
        var presenceMarker: Float16
        /// Length of the uniform-draw table; draw indices clamp to it.
        var randomCount: Int

        /// The configuration `LatentReasoningDecoder` decodes with: its sampling, latent bounds and
        /// tokens, and one draw per text step of the budget.
        init(_ config: LatentReasoningConfig, vocabSize: Int) {
            self.sampling = LatentControlGraph.Configuration(config, vocabSize: vocabSize)
            self.latentOpenTokenId = config.latentOpenTokenId
            self.thinkOpenTokenId = config.thinkOpenTokenId
            self.thinkCloseTokenId = config.thinkCloseTokenId
            self.minLatentSteps = config.minLatentSteps
            self.maxLatentSteps = config.maxLatentSteps
            self.presenceMarker = LatentPresenceBuffer.marker(penalty: Float(config.repetitionPenalty))
            self.randomCount = max(1, config.maxResponseTokens)
        }
    }

    /// The `Int32[8]` step record: the next forward's `input_ids` and `use_latent`, then the state
    /// after the step, what the step did, and its raw argmax (-1 in a record the CPU wrote).
    struct Record: Equatable, Sendable {
        static let count = 8
        static let byteCount = count * MemoryLayout<Int32>.size
        /// Byte offsets of the fields the forward binds.
        static let nextInputOffset = 0
        static let useLatentOffset = MemoryLayout<Int32>.size

        var nextInput: Int32
        var useLatent: Int32
        var latent: Int32
        var inThink: Int32
        var latentSteps: Int32
        var textSteps: Int32
        var event: Int32
        var rawArgmax: Int32

        init(
            nextInput: Int32, useLatent: Int32, latent: Int32, inThink: Int32, latentSteps: Int32, textSteps: Int32,
            event: Int32, rawArgmax: Int32
        ) {
            self.nextInput = nextInput
            self.useLatent = useLatent
            self.latent = latent
            self.inThink = inThink
            self.latentSteps = latentSteps
            self.textSteps = textSteps
            self.event = event
            self.rawArgmax = rawArgmax
        }

        /// The record that starts a run: text-mode input `nextInput` from `state`.
        init(state: LatentStepState, nextInput: Int32) {
            self.nextInput = nextInput
            self.useLatent = 0
            self.latent = state.latent ? 1 : 0
            self.inThink = state.inThink ? 1 : 0
            self.latentSteps = Int32(state.latentSteps)
            self.textSteps = Int32(state.textSteps)
            self.event = -1
            self.rawArgmax = -1
        }

        init(buffer: MTLBuffer) {
            let p = buffer.contents().assumingMemoryBound(to: Int32.self)
            self.nextInput = p[0]
            self.useLatent = p[1]
            self.latent = p[2]
            self.inThink = p[3]
            self.latentSteps = p[4]
            self.textSteps = p[5]
            self.event = p[6]
            self.rawArgmax = p[7]
        }

        func write(to buffer: MTLBuffer) {
            let p = buffer.contents().assumingMemoryBound(to: Int32.self)
            p[0] = nextInput
            p[1] = useLatent
            p[2] = latent
            p[3] = inThink
            p[4] = latentSteps
            p[5] = textSteps
            p[6] = event
            p[7] = rawArgmax
        }

        var state: LatentStepState {
            LatentStepState(
                latent: latent != 0, inThink: inThink != 0, latentSteps: Int(latentSteps), textSteps: Int(textSteps))
        }

        /// The step this record reports; throws for a record no step wrote.
        func report() throws -> LatentStepReport {
            guard let event = LatentStepReport.Event(rawValue: event) else {
                throw InferenceRuntimeError.invalidState("latent control record without a step event: \(self)")
            }
            return LatentStepReport(event: event, token: nextInput, readout: rawArgmax, state: state)
        }
    }

    let configuration: Configuration
    var vocabSize: Int { configuration.sampling.vocabSize }

    private let executable: MPSGraphExecutable
    private let logitsSlot: Int
    private let presenceSlot: Int
    private let stateSlot: Int
    private let randomsSlot: Int
    private let stateOutSlot: Int
    private let presenceOutSlot: Int

    /// Throws `InferenceRuntimeError.invalidArgument` for configuration values that come from bundle
    /// metadata (see `LatentControlGraph.init`), and for latent bounds or a draw table outside
    /// `0...Int32.max`.
    init(device: MTLDevice, configuration: Configuration) throws {
        let sampling = configuration.sampling
        let v = sampling.vocabSize
        precondition(v > 0, "vocabSize must be positive")
        guard sampling.temperature >= 0 else {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning.temperature must be >= 0, got \(sampling.temperature)")
        }
        if let k = sampling.topK, k < 1 {
            throw InferenceRuntimeError.invalidArgument("top_k must be positive when set, got \(k)")
        }
        let ids = sampling.blockedOutOfThink.union(sampling.blockedInThink).union([
            sampling.latentCloseTokenId, configuration.latentOpenTokenId, configuration.thinkOpenTokenId,
            configuration.thinkCloseTokenId,
        ])
        if let bad = ids.sorted().first(where: { $0 < 0 || Int($0) >= v }) {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning: special token id \(bad) is outside the vocabulary of \(v)")
        }
        let int32Range = 0...Int(Int32.max)
        guard int32Range.contains(configuration.minLatentSteps) else {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning.min_latent_steps must be in \(int32Range), "
                    + "got \(configuration.minLatentSteps)")
        }
        guard int32Range.contains(configuration.maxLatentSteps) else {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning.max_latent_steps must be in \(int32Range), "
                    + "got \(configuration.maxLatentSteps)")
        }
        guard (1...Int(Int32.max)).contains(configuration.randomCount) else {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning.max_response_tokens must be in 1...\(Int32.max), "
                    + "got a draw table of \(configuration.randomCount)")
        }
        self.configuration = configuration

        let graph = MPSGraph()
        let vocabShape: [NSNumber] = [1, v as NSNumber]
        let n = configuration.randomCount
        let logits = graph.placeholder(shape: vocabShape, dataType: .float16, name: "logits")
        let presence = graph.placeholder(shape: vocabShape, dataType: .float16, name: "presence")
        let state = graph.placeholder(shape: [Record.count as NSNumber], dataType: .int32, name: "state")
        let randoms = graph.placeholder(shape: [n as NSNumber], dataType: .float32, name: "randoms")
        let iota = graph.coordinate(alongAxis: 1, withShape: vocabShape, name: "iota")

        func int(_ value: Int32) -> MPSGraphTensor { graph.constant(Double(value), dataType: .int32) }
        func field(_ index: Int, _ name: String) -> MPSGraphTensor {
            graph.sliceTensor(state, dimension: 0, start: index, length: 1, name: name)
        }
        func pick(_ predicate: MPSGraphTensor, _ a: MPSGraphTensor, _ b: MPSGraphTensor, _ name: String)
            -> MPSGraphTensor
        {
            graph.select(predicate: predicate, trueTensor: a, falseTensor: b, name: name)
        }
        let zero = int(0)
        let one = int(1)
        let close = int(sampling.latentCloseTokenId)

        let isLatent = graph.notEqual(field(2, "in_latent"), zero, name: "is_latent")
        let inThink = field(3, "in_think")
        let latentSteps = field(4, "in_latent_steps")
        let textSteps = field(5, "in_text_steps")

        // Text mode: the textSteps-th draw, the LatentControlGraph pick, the think/latent transitions.
        let drawIndex = graph.clamp(textSteps, min: zero, max: int(Int32(n - 1)), name: "draw_index")
        let random = graph.gather(
            withUpdatesTensor: randoms, indicesTensor: drawIndex, axis: 0, batchDimensions: 0, name: "random")
        let token = graph.reshape(
            LatentControlGraph.textToken(
                graph: graph, logits: logits, presence: presence,
                inThink: graph.notEqual(inThink, zero, name: "in_think_b"), random: random, iota: iota,
                configuration: sampling),
            shape: [1], name: "token")
        let opensLatent = graph.equal(token, int(configuration.latentOpenTokenId), name: "opens_latent")
        let textInThink = pick(
            graph.equal(token, int(configuration.thinkOpenTokenId), name: "opens_think"), one,
            pick(graph.equal(token, int(configuration.thinkCloseTokenId), name: "closes_think"), zero, inThink, "tt"),
            "text_in_think")

        // Latent mode: the exit readout of the raw logits.
        let raw = graph.reshape(
            LatentControlGraph.firstArgmax(graph: graph, values: logits, iota: iota, vocabSize: v, name: "raw"),
            shape: [1], name: "raw_id")
        let cap = int(configuration.maxLatentSteps > 0 ? Int32(configuration.maxLatentSteps) : Int32.max)
        let forced = graph.greaterThanOrEqualTo(latentSteps, cap, name: "forced")
        let anchor = graph.logicalAND(
            graph.lessThan(latentSteps, cap, name: "below_cap"),
            graph.logicalAND(
                graph.greaterThanOrEqualTo(latentSteps, int(Int32(configuration.minLatentSteps)), name: "past_min"),
                graph.equal(raw, close, name: "reads_close"), name: "anchor_ready"),
            name: "anchor")
        let exits = graph.logicalOR(forced, anchor, name: "exits")
        let staysLatent = pick(exits, zero, one, "stays_latent")

        let stateOut = graph.concatTensors(
            [
                pick(isLatent, pick(exits, close, zero, "latent_input"), token, "next_input"),
                pick(isLatent, staysLatent, zero, "use_latent"),
                pick(isLatent, staysLatent, pick(opensLatent, one, zero, "text_latent"), "latent"),
                pick(isLatent, inThink, textInThink, "in_think_out"),
                pick(
                    isLatent, pick(exits, zero, graph.addition(latentSteps, one, name: "steps_inc"), "span"), zero,
                    "latent_steps"),
                pick(isLatent, textSteps, graph.addition(textSteps, one, name: "text_inc"), "text_steps"),
                pick(
                    isLatent,
                    pick(
                        forced, int(LatentStepReport.Event.forcedExit.rawValue),
                        pick(
                            anchor, int(LatentStepReport.Event.anchorExit.rawValue),
                            int(LatentStepReport.Event.latent.rawValue), "anchor_event"),
                        "exit_event"),
                    int(LatentStepReport.Event.text.rawValue), "event"),
                raw,
            ], dimension: 0, name: "state_out")

        // Presence: mark the token fed next (none on a latent step).
        let mark = pick(isLatent, pick(exits, close, int(-1), "latent_mark"), token, "mark")
        let presenceOut = pick(
            graph.equal(iota, mark, name: "is_mark"),
            graph.constant(Double(Float(configuration.presenceMarker)), dataType: .float16), presence,
            "presence_out")

        let compilation = MPSGraphCompilationDescriptor()
        compilation.optimizationLevel = .level0
        let executable = graph.compile(
            with: MPSGraphDevice(mtlDevice: device),
            feeds: [
                logits: MPSGraphShapedType(shape: vocabShape, dataType: .float16),
                presence: MPSGraphShapedType(shape: vocabShape, dataType: .float16),
                state: MPSGraphShapedType(shape: [Record.count as NSNumber], dataType: .int32),
                randoms: MPSGraphShapedType(shape: [n as NSNumber], dataType: .float32),
            ],
            targetTensors: [stateOut, presenceOut], targetOperations: nil, compilationDescriptor: compilation)
        self.executable = executable

        // feedTensors / targetTensors order is fixed at compile time.
        func slot(_ tensor: MPSGraphTensor, in tensors: [MPSGraphTensor]?) throws -> Int {
            guard let i = tensors?.firstIndex(where: { $0 === tensor }) else {
                throw MPSGraphSamplerError.graphCompilationFailed
            }
            return i
        }
        self.logitsSlot = try slot(logits, in: executable.feedTensors)
        self.presenceSlot = try slot(presence, in: executable.feedTensors)
        self.stateSlot = try slot(state, in: executable.feedTensors)
        self.randomsSlot = try slot(randoms, in: executable.feedTensors)
        self.stateOutSlot = try slot(stateOut, in: executable.targetTensors)
        self.presenceOutSlot = try slot(presenceOut, in: executable.targetTensors)
    }

    // MARK: - Tensor views (build once per buffer)

    /// `[1, vocabSize]` fp16 logits at `offset` in `buffer`.
    func logitsData(_ buffer: MTLBuffer, offset: Int = 0) -> MPSGraphTensorData {
        precondition(offset >= 0 && buffer.length - offset >= vocabSize * 2, "logits buffer too small")
        let shape: [NSNumber] = [1, vocabSize as NSNumber]
        guard offset != 0 else { return MPSGraphTensorData(buffer, shape: shape, dataType: .float16) }
        let descriptor = MPSNDArrayDescriptor(dataType: .float16, shape: shape)
        return MPSGraphTensorData(MPSNDArray(buffer: buffer, offset: offset, descriptor: descriptor))
    }

    /// `[1, vocabSize]` fp16 presence table.
    func presenceData(_ buffer: MTLBuffer) -> MPSGraphTensorData {
        precondition(buffer.length >= vocabSize * 2, "presence buffer too small")
        return MPSGraphTensorData(buffer, shape: [1, vocabSize as NSNumber], dataType: .float16)
    }

    /// `Int32[8]` record.
    func recordData(_ buffer: MTLBuffer) -> MPSGraphTensorData {
        precondition(buffer.length >= Record.byteCount, "record buffer too small")
        return MPSGraphTensorData(buffer, shape: [Record.count as NSNumber], dataType: .int32)
    }

    /// `[randomCount]` fp32 draw table.
    func randomsData(_ buffer: MTLBuffer) -> MPSGraphTensorData {
        precondition(buffer.length >= configuration.randomCount * 4, "random table too small")
        return MPSGraphTensorData(buffer, shape: [configuration.randomCount as NSNumber], dataType: .float32)
    }

    // MARK: - Execution

    /// Enqueues one step on `queue` and returns; `completion` runs once the GPU finished it (with the
    /// error, if any), when `recordOut` holds the step's record.
    func encode(
        on queue: MTLCommandQueue, logits: MPSGraphTensorData, presence: MPSGraphTensorData,
        record: MPSGraphTensorData, randoms: MPSGraphTensorData, recordOut: MPSGraphTensorData,
        presenceOut: MPSGraphTensorData, completion: @escaping @Sendable (Error?) -> Void
    ) {
        let descriptor = MPSGraphExecutableExecutionDescriptor()
        descriptor.completionHandler = { _, error in completion(error) }
        executable.runAsync(
            with: queue,
            inputs: inputs(logits: logits, presence: presence, record: record, randoms: randoms),
            results: results(recordOut: recordOut, presenceOut: presenceOut), executionDescriptor: descriptor)
    }

    /// Runs one step and waits for it.
    func run(
        on queue: MTLCommandQueue, logits: MPSGraphTensorData, presence: MPSGraphTensorData,
        record: MPSGraphTensorData, randoms: MPSGraphTensorData, recordOut: MPSGraphTensorData,
        presenceOut: MPSGraphTensorData
    ) {
        executable.run(
            with: queue,
            inputs: inputs(logits: logits, presence: presence, record: record, randoms: randoms),
            results: results(recordOut: recordOut, presenceOut: presenceOut), executionDescriptor: nil)
    }

    private func inputs(
        logits: MPSGraphTensorData, presence: MPSGraphTensorData, record: MPSGraphTensorData,
        randoms: MPSGraphTensorData
    ) -> [MPSGraphTensorData] {
        var inputs = [MPSGraphTensorData](repeating: logits, count: 4)
        inputs[logitsSlot] = logits
        inputs[presenceSlot] = presence
        inputs[stateSlot] = record
        inputs[randomsSlot] = randoms
        return inputs
    }

    private func results(recordOut: MPSGraphTensorData, presenceOut: MPSGraphTensorData) -> [MPSGraphTensorData] {
        var results = [MPSGraphTensorData](repeating: recordOut, count: 2)
        results[stateOutSlot] = recordOut
        results[presenceOutSlot] = presenceOut
        return results
    }
}
