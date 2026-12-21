// Precomputed multimodal RoPE (M-RoPE) cos/sin rows for static-shape models.
//
// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation

/// The (time, height, width) position of one token for multimodal RoPE.
///
/// A text token has all three equal to its sequence position (``text(_:)``). An image token
/// takes its grid row and column on the height and width axes, so its three positions differ.
public struct MRoPEPosition: Sendable, Equatable {
    public var time: Int
    public var height: Int
    public var width: Int

    public init(time: Int, height: Int, width: Int) {
        self.time = time
        self.height = height
        self.width = width
    }

    /// A text token at sequence position `position`: every axis is `position`.
    public static func text(_ position: Int) -> MRoPEPosition {
        MRoPEPosition(time: position, height: position, width: position)
    }

    /// The position on `axis` (0 time, 1 height, 2 width).
    subscript(axis: Int) -> Int {
        switch axis {
        case 0: time
        case 1: height
        default: width
        }
    }
}

/// Supplies `rope_cos` / `rope_sin` for graphs that take multimodal RoPE rows instead of
/// `position_ids` (Qwen3.5 exported with `--host-rope`).
///
/// The in-graph RoPE gather looks up one position per token, while M-RoPE rotates each
/// frequency by one of three positions, so the runner builds the rows. A row is
/// `rotaryDim` wide: `rotaryDim / 2` angles `position[axis[j]] · invFreq[j]`, doubled
/// (GPT-NeoX layout), where ``axisMap(frequencyCount:section:interleaved:)`` says which axis
/// each frequency takes.
///
/// The math is float32, as in the export's own table and Hugging Face's rotary embedding:
/// for text tokens the rows then match the default (`position_ids`) export's gather table
/// before the float16 rounding.
///
/// ``fill(_:into:)`` serves text: every slot, padding included, at `alignedStep + slot` on
/// all three axes. A caller that knows each slot's grid position, such as a vision-language
/// prefill over image tokens, calls ``fill(positions:contextBucket:into:)`` instead.
struct MRoPEInputHandler: StaticInputHandler {
    static let cosInputName = DualRoPEInputHandler.cosInputName
    static let sinInputName = DualRoPEInputHandler.sinInputName
    static let axisCount = 3

    let inputNames: [String] = [cosInputName, sinInputName]

    private let cosDescriptors: BucketedInputDescriptors
    private let sinDescriptors: BucketedInputDescriptors

    /// Per frequency: the float32 inverse frequency, and the axis (0 time, 1 height, 2 width)
    /// whose position it rotates by.
    let inverseFrequencies: [Float]
    let axes: [Int]

    init(
        mrope: MRoPEConfig,
        cosDescriptors: BucketedInputDescriptors,
        sinDescriptors: BucketedInputDescriptors
    ) throws {
        guard mrope.rotaryDim > 0, mrope.rotaryDim % 2 == 0 else {
            throw InferenceRuntimeError.invalidState(
                "M-RoPE rotary dim must be positive and even, got \(mrope.rotaryDim)")
        }
        let frequencyCount = mrope.rotaryDim / 2
        let axes = try Self.axisMap(
            frequencyCount: frequencyCount, section: mrope.mropeSection,
            interleaved: mrope.mropeInterleaved)
        // The graph's row width must equal the table width exactly. A wider row would keep
        // stale pooled-buffer contents in its tail, which reads as a plausible-but-wrong
        // RoPE row.
        for (name, descriptors) in [(Self.cosInputName, cosDescriptors), (Self.sinInputName, sinDescriptors)] {
            for descriptor in descriptors.descriptors where descriptor.shape.last != mrope.rotaryDim {
                throw InferenceRuntimeError.invalidState(
                    "\(name) row width \(descriptor.shape.last ?? -1) != M-RoPE rotary dim "
                        + "\(mrope.rotaryDim)")
            }
        }
        self.inverseFrequencies = Self.inverseFrequencies(
            rotaryDim: mrope.rotaryDim, theta: mrope.ropeTheta)
        self.axes = axes
        self.cosDescriptors = cosDescriptors
        self.sinDescriptors = sinDescriptors
    }

    /// `1 / theta^(2k / rotaryDim)` for `k` in `0..<rotaryDim / 2`, in float32 like the
    /// export's `rope_inv_freq`.
    static func inverseFrequencies(rotaryDim: Int, theta: Double) -> [Float] {
        let base = Float(theta)
        return (0..<(rotaryDim / 2)).map { k in
            1 / powf(base, Float(2 * k) / Float(rotaryDim))
        }
    }

    /// The axis each of `frequencyCount` frequencies rotates by.
    ///
    /// - Interleaved (Qwen3-VL, Qwen3.5; Hugging Face `apply_interleaved_mrope`): frequency
    ///   `j` takes height when `j % 3 == 1` and `j < 3 · section[1]`, width when
    ///   `j % 3 == 2` and `j < 3 · section[2]`, and time otherwise.
    /// - Chunked (Qwen2-VL): the first `section[0]` frequencies take time, the next
    ///   `section[1]` height, the rest width. The sections must cover every frequency.
    static func axisMap(frequencyCount: Int, section: [Int], interleaved: Bool) throws -> [Int] {
        guard section.count == axisCount, section.allSatisfy({ $0 >= 0 }) else {
            throw InferenceRuntimeError.invalidState(
                "mrope_section must be \(axisCount) non-negative sizes, got \(section)")
        }
        if interleaved {
            return (0..<frequencyCount).map { j in
                let axis = j % axisCount
                return axis != 0 && j < axisCount * section[axis] ? axis : 0
            }
        }
        guard section.reduce(0, +) == frequencyCount else {
            throw InferenceRuntimeError.invalidState(
                "chunked mrope_section \(section) must sum to the \(frequencyCount) frequencies")
        }
        return section.enumerated().flatMap { axis, size in Array(repeating: axis, count: size) }
    }

    func registerBuffers(into buffers: inout InputBuffers) {
        cosDescriptors.registerBuffers(name: Self.cosInputName, into: &buffers)
        sinDescriptors.registerBuffers(name: Self.sinInputName, into: &buffers)
    }

    func fill(_ context: InputContext, into buffers: inout InputBuffers) throws {
        let positions = (0..<context.batchSize).map { MRoPEPosition.text(context.alignedStep + $0) }
        try fill(positions: positions, contextBucket: context.contextBucket, into: &buffers)
    }

    /// Fills `rope_cos`/`rope_sin` for one block, one row per slot, from each slot's
    /// (time, height, width) position. `positions.count` is the block's query length, so it
    /// selects the bucket's buffer together with `contextBucket`.
    func fill(
        positions: [MRoPEPosition], contextBucket: Int, into buffers: inout InputBuffers
    ) throws {
        let key = StaticBucketKey(batchSize: positions.count, contextBucket: contextBucket)
        let span = InstrumentsProfiler.beginRopeBuild()
        do {
            try fillTable(
                name: Self.cosInputName, descriptors: cosDescriptors, key: key, positions: positions,
                into: &buffers, transform: cosf)
            try fillTable(
                name: Self.sinInputName, descriptors: sinDescriptors, key: key, positions: positions,
                into: &buffers, transform: sinf)
        } catch {
            span.end()
            throw error
        }
        span.end()
    }

    private func fillTable(
        name: String,
        descriptors: BucketedInputDescriptors,
        key: StaticBucketKey,
        positions: [MRoPEPosition],
        into buffers: inout InputBuffers,
        transform: (Float) -> Float
    ) throws {
        let descriptor = try descriptors.require(key, input: name)
        buffers.ensureCapacity(name: name, descriptor: descriptor)
        let inverseFrequencies = self.inverseFrequencies
        let axes = self.axes
        try buffers.withMutableBuffer(name) { array in
            try Self.writeRows(
                &array, positions: positions, inverseFrequencies: inverseFrequencies, axes: axes,
                transform: transform)
        }
    }

    /// Writes `transform(angle)` rows into a `(1, positions.count, 2 · frequencies)` float16
    /// array, through its strides.
    static func writeRows(
        _ array: inout NDArray,
        positions: [MRoPEPosition],
        inverseFrequencies: [Float],
        axes: [Int],
        transform: (Float) -> Float
    ) throws {
        let half = inverseFrequencies.count
        guard array.shape == [1, positions.count, 2 * half], axes.count == half else {
            throw InferenceRuntimeError.invalidState(
                "M-RoPE rows need shape [1, \(positions.count), \(2 * half)], got \(array.shape)")
        }
        array.mutableView(as: Float16.self)
            .withUnsafeMutablePointer { ptr, _, strides in
                for (slot, position) in positions.enumerated() {
                    let rowBase = slot &* strides[1]
                    for j in 0..<half {
                        let angle = Float(position[axes[j]]) * inverseFrequencies[j]
                        let value = Float16(transform(angle))
                        ptr[rowBase &+ j &* strides[2]] = value
                        ptr[rowBase &+ (j &+ half) &* strides[2]] = value
                    }
                }
            }
    }
}
