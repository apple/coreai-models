// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import Foundation
import Testing

@testable import CoreAILanguageModels

/// One case of `Resources/mrope_reference.json`, written by the Python test
/// `test_swift_fixture_matches_python` (`test_ios_layers/test_qwen3_5.py`) from the export's
/// `mrope_cos_sin`. The Qwen3.5 cases are also checked there against Hugging Face's rotary
/// embedding.
private struct MRoPEReferenceCase: Decodable {
    let name: String
    let mrope: MRoPEConfig
    let invFreq: [Float]
    let axes: [Int]
    let positions: [[Int]]
    let cos: [[Float]]
    let sin: [[Float]]

    enum CodingKeys: String, CodingKey {
        case name, mrope, axes, positions, cos, sin
        case invFreq = "inv_freq"
    }

    var mropePositions: [MRoPEPosition] {
        positions.map { MRoPEPosition(time: $0[0], height: $0[1], width: $0[2]) }
    }
}

private struct MRoPEReference: Decodable {
    let cases: [MRoPEReferenceCase]

    static func load() throws -> [String: MRoPEReferenceCase] {
        let url = try #require(Bundle.module.url(forResource: "mrope_reference", withExtension: "json"))
        let cases = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url)).cases
        return Dictionary(uniqueKeysWithValues: cases.map { ($0.name, $0) })
    }
}

/// The handler's float16 rows for `positions`, as `[slot][dim]`.
private func rows(
    _ handler: MRoPEInputHandler, positions: [MRoPEPosition], transform: (Float) -> Float,
    strides: [Int]? = nil
) throws -> [[Float]] {
    let width = 2 * handler.inverseFrequencies.count
    let shape = [1, positions.count, width]
    var array =
        strides.map { NDArray(shape: shape, scalarType: .float16, strides: $0) }
        ?? NDArray(shape: shape, scalarType: .float16)
    try MRoPEInputHandler.writeRows(
        &array, positions: positions, inverseFrequencies: handler.inverseFrequencies,
        axes: handler.axes, transform: transform)
    let flat = readNDArray(array, as: Float16.self, count: positions.count * width).map { Float($0) }
    return (0..<positions.count).map { Array(flat[($0 * width)..<(($0 + 1) * width)]) }
}

private func handler(_ mrope: MRoPEConfig) throws -> MRoPEInputHandler {
    try MRoPEInputHandler(mrope: mrope, cosDescriptors: .init([:]), sinDescriptors: .init([:]))
}

/// The Qwen3.5-2B / 4B table: rotary dim 64 (head dim 256 at partial factor 0.25).
private let qwen35 = MRoPEConfig(
    rotaryDim: 64, ropeTheta: 10_000_000, mropeSection: [11, 11, 10], mropeInterleaved: true)

// MARK: - Reference values

@Suite("MRoPEInputHandler against the Python reference")
struct MRoPEReferenceTests {
    @Test("The fixture carries the Qwen3.5 layout the export records")
    func fixtureIsTheCheckpointLayout() throws {
        let cases = try MRoPEReference.load()
        #expect(try #require(cases["qwen3_5_text"]).mrope == qwen35)
        #expect(try #require(cases["qwen3_5_grid"]).mrope == qwen35)
    }

    @Test(
        "Inverse frequencies and the axis map match Python exactly",
        arguments: ["qwen3_5_text", "qwen3_5_grid", "chunked"])
    func frequenciesAndAxes(name: String) throws {
        let reference = try #require(try MRoPEReference.load()[name])
        let handler = try handler(reference.mrope)
        #expect(handler.inverseFrequencies == reference.invFreq)
        #expect(handler.axes == reference.axes)
    }

    @Test(
        "cos/sin rows match Python to float16 rounding",
        arguments: ["qwen3_5_text", "qwen3_5_grid", "chunked"])
    func rowsMatch(name: String) throws {
        let reference = try #require(try MRoPEReference.load()[name])
        let handler = try handler(reference.mrope)
        let positions = reference.mropePositions
        for (expected, transform) in [(reference.cos, cosf), (reference.sin, sinf)] as [([[Float]], (Float) -> Float)] {
            let got = try rows(handler, positions: positions, transform: transform)
            var exact = 0
            for (slot, row) in got.enumerated() {
                for (d, value) in row.enumerated() {
                    let ref = expected[slot][d]
                    // Half a float16 ulp at 1.0 is 2^-12; a float32 last-bit difference in
                    // cos/sin can at most move the rounding by one float16 ulp.
                    #expect(abs(value - ref) <= 1.0 / 1024, "\(name) slot \(slot) dim \(d)")
                    if value == Float(Float16(ref)) { exact += 1 }
                }
            }
            // The float32 math is the export's, so nearly every entry rounds identically.
            let total = got.count * got[0].count
            #expect(Double(exact) >= 0.99 * Double(total), "\(name): \(exact)/\(total) exact")
        }
    }

    @Test("A grid's rows differ from the text rows at the same time position")
    func gridIsNotText() throws {
        let reference = try #require(try MRoPEReference.load()["qwen3_5_grid"])
        let handler = try handler(reference.mrope)
        let grid = reference.mropePositions
        let text = grid.map { MRoPEPosition.text($0.time) }
        #expect(try rows(handler, positions: grid, transform: cosf) != rows(handler, positions: text, transform: cosf))
    }
}

// MARK: - Layout

@Suite("MRoPEInputHandler layout")
struct MRoPELayoutTests {
    @Test("Interleaved: T, H, W repeating, each axis within 3 · section")
    func interleaved() throws {
        let axes = try MRoPEInputHandler.axisMap(
            frequencyCount: 32, section: [11, 11, 10], interleaved: true)
        #expect(Array(axes[0..<6]) == [0, 1, 2, 0, 1, 2])
        #expect(Array(axes[29...]) == [2, 0, 1])
        #expect((0..<3).map { axis in axes.filter { $0 == axis }.count } == [11, 11, 10])
    }

    @Test("Chunked: time, then height, then width")
    func chunked() throws {
        let axes = try MRoPEInputHandler.axisMap(
            frequencyCount: 8, section: [2, 3, 3], interleaved: false)
        #expect(axes == [0, 0, 1, 1, 1, 2, 2, 2])
    }

    @Test("Each row is its angles doubled (GPT-NeoX layout)")
    func doubled() throws {
        let handler = try handler(qwen35)
        let row = try rows(
            handler, positions: [MRoPEPosition(time: 7, height: 3, width: 12)], transform: cosf)[0]
        #expect(Array(row[0..<32]) == Array(row[32..<64]))
    }

    @Test("Text rows are 1-D RoPE: every frequency rotates by the token position")
    func textIsOneDimensional() throws {
        let handler = try handler(qwen35)
        let position = 513
        let row = try rows(handler, positions: [.text(position)], transform: sinf)[0]
        for (j, invFreq) in handler.inverseFrequencies.enumerated() {
            #expect(row[j] == Float(Float16(sinf(Float(position) * invFreq))))
        }
    }

    @Test("Height and width each move only their own frequencies")
    func axesAreIndependent() throws {
        let handler = try handler(qwen35)
        let base = MRoPEPosition(time: 20, height: 20, width: 20)
        let reference = try rows(handler, positions: [base], transform: cosf)[0]
        for axis in 1...2 {
            var moved = base
            if axis == 1 { moved.height = 27 } else { moved.width = 27 }
            let row = try rows(handler, positions: [moved], transform: cosf)[0]
            for j in 0..<32 where row[j] != reference[j] {
                #expect(handler.axes[j] == axis, "frequency \(j) moved with axis \(axis)")
            }
            #expect(row != reference)
        }
    }

    @Test("A strided row layout matches the contiguous one")
    func strided() throws {
        let handler = try handler(qwen35)
        let positions = (0..<4).map { MRoPEPosition(time: 9, height: 9 + $0, width: 12 - $0) }
        let contiguous = try rows(handler, positions: positions, transform: cosf)
        let padded = try rows(handler, positions: positions, transform: cosf, strides: [4 * 80, 80, 1])
        #expect(padded == contiguous)
    }

    @Test("A buffer whose shape does not fit the block is rejected")
    func rejectsWrongShape() throws {
        let handler = try handler(qwen35)
        var array = NDArray(shape: [1, 3, 64], scalarType: .float16)
        #expect(throws: InferenceRuntimeError.self) {
            try MRoPEInputHandler.writeRows(
                &array, positions: [.text(0), .text(1)], inverseFrequencies: handler.inverseFrequencies,
                axes: handler.axes, transform: cosf)
        }
    }
}

// MARK: - Validation and metadata

@Suite("MRoPEInputHandler validation")
struct MRoPEValidationTests {
    @Test("Odd or non-positive rotary dims are rejected", arguments: [0, -2, 63])
    func rejectsRotaryDim(rotaryDim: Int) {
        let mrope = MRoPEConfig(
            rotaryDim: rotaryDim, ropeTheta: 10_000, mropeSection: [11, 11, 10], mropeInterleaved: true)
        #expect(throws: InferenceRuntimeError.self) { try handler(mrope) }
    }

    @Test(
        "Malformed sections are rejected",
        arguments: [([11, 11], true), ([11, -1, 10], true), ([10, 10, 10], false)])
    func rejectsSection(section: [Int], interleaved: Bool) {
        let mrope = MRoPEConfig(
            rotaryDim: 64, ropeTheta: 10_000, mropeSection: section, mropeInterleaved: interleaved)
        #expect(throws: InferenceRuntimeError.self) { try handler(mrope) }
    }

    @Test("`overrides.mrope` decodes beside the Gemma 4 keys, which stay as they were")
    func decodesOverrides() throws {
        let json = """
            {"mrope": {"rotary_dim": 64, "rope_theta": 10000000.0,
                       "mrope_section": [11, 11, 10], "mrope_interleaved": true}}
            """
        let overrides = try JSONDecoder().decode(LanguageOverrides.self, from: Data(json.utf8))
        #expect(overrides.mrope == qwen35)
        #expect(overrides.rope == nil)

        let gemma = """
            {"sliding_window": 512, "rope": {"sliding_head_dim": 256, "global_head_dim": 512,
             "sliding_rope_theta": 10000.0, "global_rope_theta": 1000000.0,
             "partial_rotary_factor": 0.25}}
            """
        let decoded = try JSONDecoder().decode(LanguageOverrides.self, from: Data(gemma.utf8))
        #expect(decoded.mrope == nil)
        #expect(decoded.rope?.slidingHeadDim == 256)
    }

    @Test("A PaddleOCR-VL `language` block yields the same chunked M-RoPE in either shape")
    func decodesPaddleOCRShapes() throws {
        let paddle = MRoPEConfig(
            rotaryDim: 128, ropeTheta: 500_000, mropeSection: [16, 24, 24], mropeInterleaved: false)
        func decode(_ fields: String) throws -> LanguageConfig {
            let json = """
                {"tokenizer": "PaddlePaddle/PaddleOCR-VL-1.6", "vocab_size": 103424,
                 "max_context_length": 2048, \(fields)}
                """
            return try JSONDecoder().decode(LanguageConfig.self, from: Data(json.utf8))
        }

        let current = try decode(
            """
            "overrides": {"mrope": {"rotary_dim": 128, "rope_theta": 500000.0,
                                    "mrope_section": [16, 24, 24], "mrope_interleaved": false}}
            """)
        #expect(current.overrides?.mrope == paddle)

        // Bundles exported before the `overrides` block carry `language.mrope` with `head_dim`.
        let legacy = try decode(
            #""mrope": {"rope_theta": 500000.0, "mrope_section": [16, 24, 24], "head_dim": 128}"#)
        #expect(legacy.overrides?.mrope == paddle)

        // The legacy block joins the other overrides rather than replacing them.
        let merged = try decode(
            """
            "overrides": {"sliding_window": 512, "final_logit_softcapping": 30.0},
            "mrope": {"rope_theta": 500000.0, "mrope_section": [16, 24, 24], "head_dim": 128}
            """)
        #expect(merged.overrides == LanguageOverrides(slidingWindow: 512, mrope: paddle, finalLogitSoftcapping: 30))

        // `overrides.mrope` wins when a bundle carries both.
        let both = try decode(
            """
            "overrides": {"mrope": {"rotary_dim": 128, "rope_theta": 500000.0,
                                    "mrope_section": [16, 24, 24], "mrope_interleaved": false}},
            "mrope": {"rope_theta": 10000.0, "mrope_section": [8, 12, 12], "head_dim": 64}
            """)
        #expect(both.overrides?.mrope == paddle)
    }

    @Test("ModelConfig carries `mrope` through encode and decode")
    func roundTrips() throws {
        let config = ModelConfig(
            name: "q35_hostrope", tokenizer: "Qwen/Qwen3.5-2B", vocabSize: 248320,
            maxContextLength: 1024, serializedModel: ["model.aimodel"], function: "main",
            overrides: LanguageOverrides(mrope: qwen35))
        let decoded = try ModelConfig(parsing: try JSONEncoder().encode(config))
        #expect(decoded.overrides?.mrope == qwen35)
    }
}

// MARK: - Graph checks and handler selection

@Suite("MRoPEInputHandler graph checks and engine selection")
struct MRoPEGraphTests {
    @Test("A graph row narrower or wider than the rotary dim is refused")
    func rowWidthGuard() throws {
        try MRoPEInputHandler.checkRowWidths(
            ["rope_cos": [[1, 8, 64], [1, 64, 64]], "rope_sin": [[1, 8, 64]]], rotaryDim: 64)
        #expect(throws: InferenceRuntimeError.self) {
            try MRoPEInputHandler.checkRowWidths(["rope_cos": [[1, 8, 64]], "rope_sin": [[1, 8, 80]]], rotaryDim: 64)
        }
        #expect(throws: InferenceRuntimeError.self) {
            try MRoPEInputHandler.checkRowWidths(["rope_cos": [[1, 8, 32]]], rotaryDim: 64)
        }
    }

    @Test("Each slot, padding included, is a text position at alignedStep + slot")
    func textPositionsFollowTheAlignedStep() throws {
        let context = InputContext.static(
            tokens: [1, 2, 3][...], alignedStep: 40, batchSize: 8, slidingWindow: nil, contextBucket: 256,
            processedTokenCount: 43)
        let positions = MRoPEInputHandler.textPositions(context)
        #expect(positions == (40..<48).map { MRoPEPosition.text($0) })

        // A text token rotates every frequency by its own position, whatever axis it maps to.
        let mrope = try handler(qwen35)
        let written = try rows(mrope, positions: positions, transform: cosf)
        for (slot, row) in written.enumerated() {
            let angles = mrope.inverseFrequencies.map { Float(40 + slot) * $0 }
            let expected = (angles + angles).map { Float(Float16(cosf($0))) }
            #expect(row == expected, "slot \(slot)")
        }
    }

    private let rope = RoPEConfig(
        slidingHeadDim: 8, globalHeadDim: 8, slidingRopeTheta: 10_000, globalRopeTheta: 1_000_000,
        partialRotaryFactor: 0.5)

    @Test("rope_cos follows overrides.rope or overrides.mrope, never both or neither")
    func ropeTableSelection() throws {
        #expect(try StaticShapeEngine.ropeTable(rope: rope, mrope: nil, hasVisionModel: false) == .dual(rope))
        #expect(try StaticShapeEngine.ropeTable(rope: rope, mrope: nil, hasVisionModel: true) == .dual(rope))
        #expect(
            try StaticShapeEngine.ropeTable(rope: nil, mrope: qwen35, hasVisionModel: false) == .multimodal(qwen35))
        #expect(throws: InferenceRuntimeError.self, "both blocks") {
            try StaticShapeEngine.ropeTable(rope: rope, mrope: qwen35, hasVisionModel: false)
        }
        #expect(throws: InferenceRuntimeError.self, "neither block") {
            try StaticShapeEngine.ropeTable(rope: nil, mrope: nil, hasVisionModel: false)
        }
    }

    @Test("M-RoPE with a vision model is refused until the prefill passes grid positions")
    func mropeWithVisionIsRefused() {
        #expect(throws: InferenceRuntimeError.self) {
            try StaticShapeEngine.ropeTable(rope: nil, mrope: qwen35, hasVisionModel: true)
        }
    }
}
