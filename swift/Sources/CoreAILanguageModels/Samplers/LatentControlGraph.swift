// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// One decode step's sampling/control of the latent-reasoning loop on the GPU (B = 1).
///
/// Mirrors the CPU path of `LatentReasoningDecoder` (`RepetitionPenaltyProcessor`, the mode's
/// blocked tokens set to `-inf`, then `CompositeSampler`) in a single compiled-once
/// `MPSGraphExecutable`:
///
/// - **Text modes** (`mode` 0 = outside `<think>`, 1 = inside `<think>`): repetition penalty on the
///   ids marked in the presence buffer (`logit > 0 ? logit / p : logit * p`, rounded back to
///   fp16 like the CPU's in-place fp16 write), the mode's blocked ids → `-inf`, then greedy argmax
///   (temperature 0) or temperature → top-k → softmax → top-p (keep while the preceding
///   cumulative mass `< topP`; the first is always kept) → renormalize → inverse-CDF draw with the
///   caller's random value (`r < cumsum`, falling back to the last kept token).
/// - **Latent mode** (`mode` 2): no sampling. Only the raw-logit argmax and whether it is
///   `</latent>` — the exit-anchor readout — matter.
///
/// Output (`Int32[3]`): `{sampled token (-1 in latent mode), raw argmax id, argmax == </latent>}`.
/// Argmaxes break ties toward the lowest index (as `vDSP_maxvi` does on the CPU).
///
/// The logits buffer is bound directly (no copy). `mode` and `random` live in small shared
/// buffers owned by the graph and are written at encode time, so at most one call may be in
/// flight at a time — the latent loop is sequential (each step's input depends on this output).
final class LatentControlGraph: @unchecked Sendable {
    /// Fixed sampling/control configuration, compiled into the graph.
    struct Configuration: Equatable, Sendable {
        var vocabSize: Int
        /// 0 = greedy.
        var temperature: Float
        /// `nil` = no top-k (the whole vocabulary).
        var topK: Int?
        /// `nil` (or ≥ 1) = no top-p.
        var topP: Float?
        /// ≤ 1 disables the penalty stage.
        var repetitionPenalty: Float
        var latentCloseTokenId: Int32
        var blockedOutOfThink: Set<Int32>
        var blockedInThink: Set<Int32>

        init(
            vocabSize: Int, temperature: Float, topK: Int?, topP: Float?, repetitionPenalty: Float,
            latentCloseTokenId: Int32, blockedOutOfThink: Set<Int32>, blockedInThink: Set<Int32>
        ) {
            self.vocabSize = vocabSize
            self.temperature = temperature
            self.topK = topK
            self.topP = topP
            self.repetitionPenalty = repetitionPenalty
            self.latentCloseTokenId = latentCloseTokenId
            self.blockedOutOfThink = blockedOutOfThink
            self.blockedInThink = blockedInThink
        }

        /// The configuration `LatentReasoningDecoder` samples with: top-k only when positive, top-p
        /// only below 1; `</latent>` always blocked, `<latent>` blocked outside `<think>`, and with
        /// think guards `<think>` blocked inside and `</think>` outside.
        init(_ config: LatentReasoningConfig, vocabSize: Int) {
            var inThink: Set<Int32> = [config.latentCloseTokenId]
            var outThink: Set<Int32> = [config.latentCloseTokenId, config.latentOpenTokenId]
            if config.thinkGuards {
                inThink.insert(config.thinkOpenTokenId)
                outThink.insert(config.thinkCloseTokenId)
            }
            self.init(
                vocabSize: vocabSize, temperature: Float(config.temperature),
                topK: config.topK > 0 ? config.topK : nil,
                topP: config.topP < 1 ? Float(config.topP) : nil,
                repetitionPenalty: Float(config.repetitionPenalty),
                latentCloseTokenId: config.latentCloseTokenId,
                blockedOutOfThink: outThink, blockedInThink: inThink)
        }
    }

    /// Decode mode fed to the graph.
    enum Mode: Int32, Sendable {
        case textOutsideThink = 0
        case textInsideThink = 1
        case latent = 2
    }

    /// Decoded contents of the output buffer.
    struct Result: Equatable, Sendable {
        /// The sampled text token; `nil` in latent mode.
        var token: Int32?
        /// Argmax of the raw logits (no penalty, no mask).
        var rawArgmax: Int32
        /// `rawArgmax == </latent>`.
        var argmaxIsLatentClose: Bool

        init(token: Int32?, rawArgmax: Int32, argmaxIsLatentClose: Bool) {
            self.token = token
            self.rawArgmax = rawArgmax
            self.argmaxIsLatentClose = argmaxIsLatentClose
        }

        /// Reads the `Int32[3]` layout written by the graph.
        init(buffer: MTLBuffer) {
            let p = buffer.contents().assumingMemoryBound(to: Int32.self)
            self.init(token: p[0] < 0 ? nil : p[0], rawArgmax: p[1], argmaxIsLatentClose: p[2] != 0)
        }
    }

    let configuration: Configuration
    var vocabSize: Int { configuration.vocabSize }

    /// `Int32[3]` result of the last call.
    let outputBuffer: MTLBuffer

    private let executable: MPSGraphExecutable
    private let modeBuffer: MTLBuffer
    private let randomBuffer: MTLBuffer
    private let modeData: MPSGraphTensorData
    private let randomData: MPSGraphTensorData
    private let outputData: MPSGraphTensorData
    /// Feed position of each placeholder in `executable.feedTensors`.
    private let logitsSlot: Int
    private let presenceSlot: Int
    private let modeSlot: Int
    private let randomSlot: Int

    private var cachedLogits: (buffer: MTLBuffer, offset: Int, data: MPSGraphTensorData)?
    private var cachedPresence: (buffer: MTLBuffer, data: MPSGraphTensorData)?

    init(device: MTLDevice, configuration: Configuration) throws {
        let v = configuration.vocabSize
        precondition(v > 0, "vocabSize must be positive")
        precondition(configuration.temperature >= 0, "temperature must be non-negative")
        if let k = configuration.topK { precondition(k > 0, "topK must be positive") }
        let allBlocked = configuration.blockedOutOfThink.union(configuration.blockedInThink)
        precondition(allBlocked.allSatisfy { $0 >= 0 && Int($0) < v }, "blocked ids must be in the vocabulary")
        self.configuration = configuration

        guard
            let modeBuffer = device.makeBuffer(length: MemoryLayout<Int32>.size, options: .storageModeShared),
            let randomBuffer = device.makeBuffer(length: MemoryLayout<Float>.size, options: .storageModeShared),
            let outputBuffer = device.makeBuffer(length: 3 * MemoryLayout<Int32>.size, options: .storageModeShared)
        else {
            throw MPSGraphSamplerError.bufferAllocationFailed
        }
        self.modeBuffer = modeBuffer
        self.randomBuffer = randomBuffer
        self.outputBuffer = outputBuffer
        self.modeData = MPSGraphTensorData(modeBuffer, shape: [1], dataType: .int32)
        self.randomData = MPSGraphTensorData(randomBuffer, shape: [1], dataType: .float32)
        self.outputData = MPSGraphTensorData(outputBuffer, shape: [3], dataType: .int32)

        let graph = MPSGraph()
        let vocabShape: [NSNumber] = [1, v as NSNumber]
        let logits = graph.placeholder(shape: vocabShape, dataType: .float16, name: "logits")
        let presence = graph.placeholder(shape: vocabShape, dataType: .float16, name: "presence")
        let mode = graph.placeholder(shape: [1], dataType: .int32, name: "mode")
        let random = graph.placeholder(shape: [1], dataType: .float32, name: "random")

        let iota = graph.coordinate(alongAxis: 1, withShape: vocabShape, name: "iota")

        // Raw readout: first-index argmax of the unmodified logits.
        let rawArgmax = Self.firstArgmax(graph: graph, values: logits, iota: iota, vocabSize: v, name: "raw")
        let latentClose = graph.constant(Double(configuration.latentCloseTokenId), dataType: .int32)
        let isLatentClose = graph.cast(
            graph.equal(rawArgmax, latentClose, name: "is_close"), to: .int32, name: "is_close_i32")

        let inThink = graph.equal(mode, graph.constant(1, dataType: .int32), name: "in_think")
        let token = Self.textToken(
            graph: graph, logits: logits, presence: presence, inThink: inThink, random: random, iota: iota,
            configuration: configuration)
        let isLatent = graph.equal(
            mode, graph.constant(Double(Mode.latent.rawValue), dataType: .int32), name: "is_latent")
        let sampled = graph.select(
            predicate: isLatent, trueTensor: graph.constant(-1, dataType: .int32), falseTensor: token, name: "sampled")

        let output = graph.concatTensors(
            [
                graph.reshape(sampled, shape: [1], name: "out_token"),
                graph.reshape(rawArgmax, shape: [1], name: "out_raw"),
                graph.reshape(isLatentClose, shape: [1], name: "out_close"),
            ], dimension: 0, name: "output")

        let compilation = MPSGraphCompilationDescriptor()
        compilation.optimizationLevel = .level0
        let executable = graph.compile(
            with: MPSGraphDevice(mtlDevice: device),
            feeds: [
                logits: MPSGraphShapedType(shape: vocabShape, dataType: .float16),
                presence: MPSGraphShapedType(shape: vocabShape, dataType: .float16),
                mode: MPSGraphShapedType(shape: [1], dataType: .int32),
                random: MPSGraphShapedType(shape: [1], dataType: .float32),
            ],
            targetTensors: [output], targetOperations: nil, compilationDescriptor: compilation)
        self.executable = executable

        // feedTensors order is fixed at compile time and need not match the dictionary above.
        let feeds = executable.feedTensors ?? []
        func slot(_ tensor: MPSGraphTensor) throws -> Int {
            guard let i = feeds.firstIndex(where: { $0 === tensor }) else {
                throw MPSGraphSamplerError.graphCompilationFailed
            }
            return i
        }
        self.logitsSlot = try slot(logits)
        self.presenceSlot = try slot(presence)
        self.modeSlot = try slot(mode)
        self.randomSlot = try slot(random)
    }

    // MARK: - Execution

    /// Runs one step and waits for it. `logits` holds `vocabSize` fp16 values at `logitsOffset`;
    /// `presence` is a `LatentPresenceBuffer`'s `[vocabSize]` fp16 buffer.
    @discardableResult
    func run(
        on queue: MTLCommandQueue, logits: MTLBuffer, logitsOffset: Int = 0, presence: MTLBuffer,
        mode: Mode, random: Float
    ) -> Result {
        let inputs = prepare(logits: logits, logitsOffset: logitsOffset, presence: presence, mode: mode, random: random)
        executable.run(with: queue, inputs: inputs, results: [outputData], executionDescriptor: nil)
        return Result(buffer: outputBuffer)
    }

    /// Enqueues one step on `queue` and returns; `completion` receives the result (or error) when
    /// the GPU finishes. `outputBuffer` holds the same `Int32[3]` once it fires.
    func runAsync(
        on queue: MTLCommandQueue, logits: MTLBuffer, logitsOffset: Int = 0, presence: MTLBuffer,
        mode: Mode, random: Float, completion: @escaping @Sendable (Result?, Error?) -> Void
    ) {
        let inputs = prepare(logits: logits, logitsOffset: logitsOffset, presence: presence, mode: mode, random: random)
        let descriptor = MPSGraphExecutableExecutionDescriptor()
        descriptor.completionHandler = { [outputBuffer] _, error in
            if let error {
                completion(nil, error)
            } else {
                completion(Result(buffer: outputBuffer), nil)
            }
        }
        executable.runAsync(with: queue, inputs: inputs, results: [outputData], executionDescriptor: descriptor)
    }

    /// Encodes one step into `commandBuffer` (e.g. after the model's own work) without
    /// committing it. Read `outputBuffer` (or `Result(buffer:)`) after the command buffer completes.
    func encode(
        to commandBuffer: MPSCommandBuffer, logits: MTLBuffer, logitsOffset: Int = 0, presence: MTLBuffer,
        mode: Mode, random: Float
    ) {
        let inputs = prepare(logits: logits, logitsOffset: logitsOffset, presence: presence, mode: mode, random: random)
        _ = executable.encode(to: commandBuffer, inputs: inputs, results: [outputData], executionDescriptor: nil)
    }

    private func prepare(
        logits: MTLBuffer, logitsOffset: Int, presence: MTLBuffer, mode: Mode, random: Float
    ) -> [MPSGraphTensorData] {
        let fp16Bytes = vocabSize * MemoryLayout<Float16>.size
        precondition(logitsOffset >= 0 && logits.length - logitsOffset >= fp16Bytes, "logits buffer too small")
        precondition(presence.length >= fp16Bytes, "presence buffer too small")
        modeBuffer.contents().assumingMemoryBound(to: Int32.self).pointee = mode.rawValue
        randomBuffer.contents().assumingMemoryBound(to: Float.self).pointee = random

        let logitsData: MPSGraphTensorData
        if let cached = cachedLogits, cached.buffer === logits, cached.offset == logitsOffset {
            logitsData = cached.data
        } else {
            logitsData = Self.tensorData(logits, offset: logitsOffset, vocabSize: vocabSize)
            cachedLogits = (logits, logitsOffset, logitsData)
        }
        let presenceData: MPSGraphTensorData
        if let cached = cachedPresence, cached.buffer === presence {
            presenceData = cached.data
        } else {
            presenceData = Self.tensorData(presence, offset: 0, vocabSize: vocabSize)
            cachedPresence = (presence, presenceData)
        }

        var inputs = [MPSGraphTensorData](repeating: modeData, count: 4)
        inputs[logitsSlot] = logitsData
        inputs[presenceSlot] = presenceData
        inputs[modeSlot] = modeData
        inputs[randomSlot] = randomData
        return inputs
    }

    /// `[1, vocabSize]` fp16 view of `buffer` at `offset` (no copy).
    private static func tensorData(_ buffer: MTLBuffer, offset: Int, vocabSize: Int) -> MPSGraphTensorData {
        let shape: [NSNumber] = [1, vocabSize as NSNumber]
        guard offset != 0 else { return MPSGraphTensorData(buffer, shape: shape, dataType: .float16) }
        let descriptor = MPSNDArrayDescriptor(dataType: .float16, shape: shape)
        return MPSGraphTensorData(MPSNDArray(buffer: buffer, offset: offset, descriptor: descriptor))
    }

    // MARK: - Graph stages

    /// The text-mode pick from raw `logits` ([1, V] fp16): repetition penalty on the ids `presence`
    /// marks (rounded back to fp16 like the CPU's in-place write), the blocked ids of the think state
    /// `inThink` (bool, broadcast) → `-inf`, then greedy argmax (temperature 0) or the sampler with
    /// `random` ([1] fp32). Returns int32 [1, 1].
    static func textToken(
        graph: MPSGraph, logits: MPSGraphTensor, presence: MPSGraphTensor, inThink: MPSGraphTensor,
        random: MPSGraphTensor, iota: MPSGraphTensor, configuration: Configuration
    ) -> MPSGraphTensor {
        let v = configuration.vocabSize
        var text = graph.cast(logits, to: .float32, name: "logits_f32")
        if configuration.repetitionPenalty > 1 {
            let factor = graph.constant(Double(configuration.repetitionPenalty), dataType: .float32)
            let zero = graph.constant(0, dataType: .float32)
            let penalized = graph.select(
                predicate: graph.greaterThan(text, zero, name: "pen_pos"),
                trueTensor: graph.division(text, factor, name: "pen_div"),
                falseTensor: graph.multiplication(text, factor, name: "pen_mul"), name: "pen")
            let seen = graph.notEqual(presence, graph.constant(1, dataType: .float16), name: "seen")
            // Round to fp16 like the CPU's in-place write. A cast pair fp32→fp16→fp32 is folded
            // away by the graph compiler, so the rounding is done on the bits.
            let rounded = Self.roundToFloat16(graph: graph, penalized, name: "pen_round")
            text = graph.select(predicate: seen, trueTensor: rounded, falseTensor: text, name: "pen_sel")
        }
        let maskOut = Self.blockMask(graph: graph, ids: configuration.blockedOutOfThink, vocabSize: v, name: "mask_out")
        let maskIn = Self.blockMask(graph: graph, ids: configuration.blockedInThink, vocabSize: v, name: "mask_in")
        let mask = graph.select(predicate: inThink, trueTensor: maskIn, falseTensor: maskOut, name: "mask")
        let masked = graph.addition(text, mask, name: "masked")
        if configuration.temperature == 0 {
            return Self.firstArgmax(graph: graph, values: masked, iota: iota, vocabSize: v, name: "greedy")
        }
        return Self.sampleStage(
            graph: graph, logits: masked, random: random, configuration: configuration, name: "sample")
    }

    /// Round-to-nearest-even of fp32 `x` to the nearest fp16 value, kept in fp32. Normal range:
    /// add half an fp16 ulp (plus the kept lsb, for ties to even) to the bit pattern and clear the
    /// 13 dropped mantissa bits; the carry moves into the exponent as it should. fp16 subnormals
    /// (|x| < 2^-14) are multiples of 2^-24. Values past the fp16 range are not clamped to inf.
    static func roundToFloat16(graph: MPSGraph, _ x: MPSGraphTensor, name: String) -> MPSGraphTensor {
        func int(_ v: Int32) -> MPSGraphTensor { graph.constant(Double(v), dataType: .int32) }
        let bits = graph.reinterpretCast(x, to: .int32, name: "\(name)_bits")
        let lsb = graph.bitwiseAND(
            graph.bitwiseRightShift(bits, int(13), name: "\(name)_shr"), int(1), name: "\(name)_lsb")
        let biased = graph.addition(graph.addition(bits, int(0x0FFF), name: "\(name)_half"), lsb, name: "\(name)_bias")
        let cleared = graph.bitwiseAND(biased, int(~0x1FFF), name: "\(name)_clear")
        let normal = graph.reinterpretCast(cleared, to: .float32, name: "\(name)_normal")
        let scale = graph.constant(16_777_216, dataType: .float32)  // 2^24
        let subnormal = graph.division(
            graph.rint(with: graph.multiplication(x, scale, name: "\(name)_up"), name: "\(name)_rint"), scale,
            name: "\(name)_sub")
        let isSubnormal = graph.lessThan(
            graph.absolute(with: x, name: "\(name)_abs"), graph.constant(0x1p-14, dataType: .float32),
            name: "\(name)_is_sub")
        return graph.select(predicate: isSubnormal, trueTensor: subnormal, falseTensor: normal, name: name)
    }

    /// Lowest index holding the maximum of `values` ([1, V]) → int32 [1, 1].
    static func firstArgmax(
        graph: MPSGraph, values: MPSGraphTensor, iota: MPSGraphTensor, vocabSize: Int, name: String
    ) -> MPSGraphTensor {
        let maxValue = graph.reductionMaximum(with: values, axis: 1, name: "\(name)_max")
        let atMax = graph.equal(values, maxValue, name: "\(name)_eq")
        let candidates = graph.select(
            predicate: atMax, trueTensor: iota,
            falseTensor: graph.constant(Double(vocabSize), dataType: .int32), name: "\(name)_cand")
        return graph.reductionMinimum(with: candidates, axis: 1, name: "\(name)_argmax")
    }

    /// Additive [1, V] fp32 mask: `-inf` at `ids`, 0 elsewhere.
    private static func blockMask(graph: MPSGraph, ids: Set<Int32>, vocabSize: Int, name: String) -> MPSGraphTensor {
        var values = [Float](repeating: 0, count: vocabSize)
        for id in ids { values[Int(id)] = -.infinity }
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        return graph.constant(data, shape: [1, vocabSize as NSNumber], dataType: .float32)
    }

    /// Temperature → top-k → softmax → top-p → renormalize → inverse-CDF draw → token id [1, 1].
    private static func sampleStage(
        graph: MPSGraph, logits: MPSGraphTensor, random: MPSGraphTensor, configuration: Configuration, name: String
    ) -> MPSGraphTensor {
        let k = min(configuration.topK ?? configuration.vocabSize, configuration.vocabSize)
        let (values, indices) = MPSGraphCompositeSampler.topKStage(
            graph: graph, logits: logits, k: k, name: "\(name)_topk")
        let scaled = graph.division(
            values, graph.constant(Double(configuration.temperature), dataType: .float32), name: "\(name)_temp")
        let probs = MPSGraphCompositeSampler.softmaxStage(graph: graph, values: scaled, name: "\(name)_sm")

        var keep = graph.greaterThan(probs, graph.constant(0, dataType: .float32), name: "\(name)_pos")
        if let p = configuration.topP, p < 1 {
            let topPMask = MPSGraphCompositeSampler.topPStage(
                graph: graph, probs: probs, topP: graph.constant(Double(p), dataType: .float32), name: "\(name)_topp")
            keep = graph.logicalAND(keep, topPMask, name: "\(name)_keep")
        }
        let normalized = MPSGraphCompositeSampler.maskAndNormalizeStage(
            graph: graph, probs: probs, masks: [keep], name: "\(name)_norm")

        // CPU: first i with r < cumsum[i], else the last kept token. cumsum is non-decreasing, so
        // that index is the count of positions with cumsum <= r.
        let cumsum = graph.cumulativeSum(normalized, axis: 1, exclusive: false, reverse: false, name: "\(name)_cs")
        let below = graph.cast(
            graph.lessThanOrEqualTo(cumsum, random, name: "\(name)_le"), to: .int32, name: "\(name)_le_i")
        let firstAbove = graph.reductionSum(with: below, axis: 1, name: "\(name)_first")
        let keptCount = graph.reductionSum(
            with: graph.cast(keep, to: .int32, name: "\(name)_keep_i"), axis: 1, name: "\(name)_kept")
        let lastKept = graph.maximum(
            graph.subtraction(keptCount, graph.constant(1, dataType: .int32), name: "\(name)_last"),
            graph.constant(0, dataType: .int32), name: "\(name)_last0")
        let position = graph.minimum(firstAbove, lastKept, name: "\(name)_pos_idx")
        return MPSGraphCompositeSampler.gatherTokenStage(
            graph: graph, topKIndices: indices, selectedIdx: position, k: k, name: "\(name)_gather")
    }
}

/// The `[vocabSize]` fp16 repetition-penalty presence buffer read by `LatentControlGraph`:
/// 1.0 for ids not in the context, the penalty factor for every id already in it (prompt, model
/// text, tool output). The graph treats any entry ≠ 1.0 as "seen" and applies its build-time fp32
/// factor, so the result matches `RepetitionPenaltyProcessor` exactly.
///
/// Writes go straight to shared memory: never mutate while a graph call reading it is in flight.
package final class LatentPresenceBuffer: @unchecked Sendable {
    let buffer: MTLBuffer
    let vocabSize: Int
    let penalty: Float16
    /// Ids currently marked, in first-marked order (`reset` clears only these).
    private(set) var ids: [Int32] = []
    private var isMarked: [Bool]

    package init(device: MTLDevice, vocabSize: Int, penalty: Float) throws {
        precondition(vocabSize > 0, "vocabSize must be positive")
        guard
            let buffer = device.makeBuffer(length: vocabSize * MemoryLayout<Float16>.size, options: .storageModeShared)
        else {
            throw MPSGraphSamplerError.bufferAllocationFailed
        }
        self.buffer = buffer
        self.vocabSize = vocabSize
        self.penalty = Self.marker(penalty: penalty)
        self.isMarked = [Bool](repeating: false, count: vocabSize)
        let p = buffer.contents().assumingMemoryBound(to: Float16.self)
        p.update(repeating: 1, count: vocabSize)
    }

    /// The value marking a seen id for `penalty`: the factor in fp16, or the next fp16 above 1.0 when
    /// it rounds to 1.0 (which would read as "unseen").
    static func marker(penalty: Float) -> Float16 {
        let marker = Float16(penalty)
        return marker == 1 ? Float16(1).nextUp : marker
    }

    /// Marks `newIds` as in the context. Out-of-range ids are ignored (as on the CPU).
    package func add<C: Sequence<Int32>>(_ newIds: C) {
        let p = buffer.contents().assumingMemoryBound(to: Float16.self)
        for id in newIds where id >= 0 && Int(id) < vocabSize && !isMarked[Int(id)] {
            isMarked[Int(id)] = true
            ids.append(id)
            p[Int(id)] = penalty
        }
    }

    /// Clears every mark, then marks `newIds`.
    func reset<C: Sequence<Int32>>(to newIds: C) {
        let p = buffer.contents().assumingMemoryBound(to: Float16.self)
        for id in ids {
            isMarked[Int(id)] = false
            p[Int(id)] = 1
        }
        ids.removeAll(keepingCapacity: true)
        add(newIds)
    }

    /// Whether `id` is marked.
    func contains(_ id: Int32) -> Bool {
        id >= 0 && Int(id) < vocabSize && isMarked[Int(id)]
    }
}
