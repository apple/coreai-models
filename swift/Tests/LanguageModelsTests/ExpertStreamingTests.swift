// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

@Suite("4-bit unpacking")
struct Int4UnpackerTests {
    /// Every byte value, then a few more so that both the 16-byte loop and the tail run.
    private let packed: [UInt8] = (0...255).map(UInt8.init) + [0x0F, 0xF0, 0x87, 0x78, 0x18]

    private func unpack(_ encoding: ExpertSidecarConfig.Int4Encoding) -> [Int8] {
        var out = [Int8](repeating: 0, count: 2 * packed.count)
        packed.withUnsafeBytes { source in
            out.withUnsafeMutableBytes { Int4Unpacker.unpack(source, into: $0, encoding: encoding) }
        }
        return out
    }

    @Test("Two's complement nibbles sign-extend, low nibble first")
    func twosComplement() {
        let values = unpack(.twosComplement)
        for (i, byte) in packed.enumerated() {
            let low = Int(byte & 0x0F)
            let high = Int(byte >> 4)
            #expect(values[2 * i] == Int8(low < 8 ? low : low - 16))
            #expect(values[2 * i + 1] == Int8(high < 8 ? high : high - 16))
        }
    }

    @Test("Offset-8 nibbles are the value plus 8")
    func offset8() {
        let values = unpack(.offset8)
        for (i, byte) in packed.enumerated() {
            #expect(values[2 * i] == Int8(Int(byte & 0x0F) - 8))
            #expect(values[2 * i + 1] == Int8(Int(byte >> 4) - 8))
        }
    }

    @Test("Unsigned codes stay 0...15")
    func unsigned() {
        let values = unpack(.unsigned)
        for (i, byte) in packed.enumerated() {
            #expect(values[2 * i] == Int8(byte & 0x0F))
            #expect(values[2 * i + 1] == Int8(byte >> 4))
        }
    }
}

@Suite("Expert routing parity with the exporter")
struct ExpertRoutingParityTests {
    struct RoutingCase: Sendable, CustomTestStringConvertible {
        let name: String
        let logits: [Float]
        let k: Int
        let scoring: ExpertRouting.Scoring
        let normalize: Bool
        let routeScale: Float
        let bias: [Float]?
        let experts: [Int]
        let weights: [Float]

        var testDescription: String { name }
    }

    // Generated with coreai_models.primitives.moe_routing.route (torch.manual_seed(7)).
    static let routingCases: [RoutingCase] = [
        RoutingCase(
            name: "random",
            logits: [
                -1.6402690410614014, 0.7912618517875671, 1.7978159189224243, -2.776808023452759, -0.33399203419685364,
                0.5702999234199524, -1.282183051109314, -1.787310242652893, 1.8530861139297485, -1.071024775505066,
                -2.319441318511963, -0.9203135967254639, 1.4170781373977661, 2.025510787963867, 0.46079373359680176,
                2.180330753326416,
            ],
            k: 4, scoring: .softmax, normalize: true, routeScale: 1.0,
            bias: nil,
            experts: [15, 13, 8, 2],
            weights: [0.30678415298461914, 0.26278191804885864, 0.22116294503211975, 0.2092709094285965]),
        RoutingCase(
            name: "ties",
            logits: [
                -1.6402690410614014, 0.7912618517875671, 1.7978159189224243, 2.680330753326416, -0.33399203419685364,
                0.5702999234199524, -1.282183051109314, -1.787310242652893, 1.8530861139297485, 2.680330753326416,
                -2.319441318511963, -0.9203135967254639, 2.680330753326416, 2.025510787963867, 0.46079373359680176,
                2.180330753326416,
            ],
            k: 4, scoring: .softmax, normalize: true, routeScale: 1.0,
            bias: nil,
            experts: [3, 9, 12, 15],
            weights: [0.2772747874259949, 0.2772747874259949, 0.2772747874259949, 0.16817566752433777]),
        RoutingCase(
            name: "near_ties",
            logits: [
                -1.6402690410614014, 0.7912618517875671, 3.1803297996520996, -2.776808023452759, -0.33399203419685364,
                3.180330753326416, -1.282183051109314, -1.787310242652893, 1.8530861139297485, -1.071024775505066,
                -2.319441318511963, -0.9203135967254639, 1.4170781373977661, 2.025510787963867, 0.46079373359680176,
                2.180330753326416,
            ],
            k: 4, scoring: .softmax, normalize: true, routeScale: 1.0,
            bias: nil,
            experts: [5, 2, 15, 13],
            weights: [0.37271812558174133, 0.3727177679538727, 0.13711534440517426, 0.11744879931211472]),
        RoutingCase(
            name: "unnormalized",
            logits: [
                -1.6402690410614014, 0.7912618517875671, 1.7978159189224243, -2.776808023452759, -0.33399203419685364,
                0.5702999234199524, -1.282183051109314, -1.787310242652893, 1.8530861139297485, -1.071024775505066,
                -2.319441318511963, -0.9203135967254639, 1.4170781373977661, 2.025510787963867, 0.46079373359680176,
                2.180330753326416,
            ],
            k: 4, scoring: .softmax, normalize: false, routeScale: 1.0,
            bias: nil,
            experts: [15, 13, 8, 2],
            weights: [0.21696239709854126, 0.1858433485031128, 0.15640978515148163, 0.14799955487251282]),
        RoutingCase(
            name: "wide_range",
            logits: [
                -47.47993850708008, -9.737000465393066, 57.791019439697266, -9.900351524353027, 5.95332145690918,
                23.46217918395996, 31.17323112487793, -21.735340118408203, -6.280212879180908, -6.460243225097656,
                -54.47188949584961, -10.357258796691895, -61.844337463378906, 20.223020553588867, -39.700374603271484,
                -40.79305648803711,
            ],
            k: 4, scoring: .softmax, normalize: true, routeScale: 1.0,
            bias: nil,
            experts: [2, 6, 5, 13],
            weights: [1.0, 2.754491513351498e-12, 1.2335969732827712e-15, 4.835312725691795e-17]),
        RoutingCase(
            name: "sigmoid_bias",
            logits: [
                -1.6402690410614014, 0.7912618517875671, 1.7978159189224243, -2.776808023452759, -0.33399203419685364,
                0.5702999234199524, -1.282183051109314, -1.787310242652893, 1.8530861139297485, -1.071024775505066,
                -2.319441318511963, -0.9203135967254639, 1.4170781373977661, 2.025510787963867, 0.46079373359680176,
                2.180330753326416,
            ],
            k: 3, scoring: .sigmoid, normalize: true, routeScale: 2.5,
            bias: [
                -0.025058472529053688, -0.007043379824608564, 0.05231260880827904, 0.6895028352737427,
                0.2871306240558624, -0.19856028258800507, -0.24853558838367462, -0.1817040592432022,
                -0.4203753173351288, 0.38920077681541443, 0.4922800064086914, -0.3170052468776703, -0.07847616076469421,
                -0.07503978908061981, 0.15033650398254395, 0.0780109167098999,
            ],
            experts: [15, 2, 13], weights: [0.8508869409561157, 0.8124500513076782, 0.836662769317627]),
    ]

    @Test("Swift routing selects and weighs like moe_routing.route", arguments: routingCases)
    func parity(_ c: RoutingCase) {
        let (experts, weights) = ExpertRouting.route(
            logits: c.logits, k: c.k, scoring: c.scoring, selectionBias: c.bias, normalize: c.normalize,
            routeScale: c.routeScale)
        #expect(experts == c.experts)
        for (actual, expected) in zip(weights, c.weights) {
            #expect(abs(actual - expected) <= 2e-7 * max(1, abs(expected)), "\(actual) vs \(expected)")
            // The program takes float16 weights: both sides round to the same value.
            #expect(Float16(actual) == Float16(expected))
        }
    }
}

@Suite("Expert streaming")
struct ExpertStreamerTests {
    // A sidecar with two layers of four experts, parts `gate_q` (packed [E, 2, 2] for unpacked [2, 4]
    // inputs) and `gate_s` (float16 [E, 2, 1]), and an identity router over a hidden size of 4, so a
    // layer routes to the largest hidden values.
    static let numExperts = 4
    static let hidden = 4

    /// The unsigned code at row `r`, column `c` of expert `e` in `layer`.
    static func code(layer: Int, expert: Int, row: Int, column: Int) -> UInt8 {
        UInt8((7 * layer + 3 * expert + 2 * row + column) & 0xF)
    }

    static func scale(layer: Int, expert: Int, row: Int) -> Float16 {
        Float16(Float(10 * layer + expert) + 0.5 * Float(row))
    }

    static func f16(_ value: Float16) -> [UInt8] { withUnsafeBytes(of: value.bitPattern.littleEndian) { Array($0) } }
    static func f32(_ value: Float) -> [UInt8] { withUnsafeBytes(of: value.bitPattern.littleEndian) { Array($0) } }

    /// One expert's record of `part` (`gate_q`: packed codes, `gate_s`: scales, `router`: its row).
    static func record(layer: Int, expert e: Int, part: String) -> [UInt8] {
        switch part {
        case "gate_q":
            return (0..<2).flatMap { r in
                stride(from: 0, to: 4, by: 2).map { c in
                    code(layer: layer, expert: e, row: r, column: c)
                        | code(layer: layer, expert: e, row: r, column: c + 1) << 4
                }
            }
        case "gate_s": return (0..<2).flatMap { f16(scale(layer: layer, expert: e, row: $0)) }
        default: return (0..<hidden).flatMap { f32($0 == e ? 1 : 0) }
        }
    }

    static let partShapes: [(name: String, dtype: String, shape: [Int])] = [
        ("gate_q", "U8", [numExperts, 2, 2]), ("gate_s", "F16", [numExperts, 2, 1]),
        ("router", "F32", [numExperts, hidden]),
    ]

    /// A directory with `experts.safetensors`.
    static func writeSidecar() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("streamer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let tensors = (0..<2).flatMap { layer in
            partShapes.map { name, dtype, shape in
                (
                    name: "layers.\(layer).\(name)", dtype: dtype, shape: shape,
                    bytes: (0..<numExperts).flatMap { record(layer: layer, expert: $0, part: name) }
                )
            }
        }
        try writeSafetensors(tensors, to: directory.appendingPathComponent(ExpertSidecarNames.weightsFile))
        return directory
    }

    /// Writes `tensors`, in order, as a `.safetensors` file.
    static func writeSafetensors(
        _ tensors: [(name: String, dtype: String, shape: [Int], bytes: [UInt8])], to url: URL
    ) throws {
        var header: [String: Any] = [:]
        var body: [UInt8] = []
        for tensor in tensors {
            header[tensor.name] = [
                "dtype": tensor.dtype, "shape": tensor.shape,
                "data_offsets": [body.count, body.count + tensor.bytes.count],
            ]
            body += tensor.bytes
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var length = UInt64(json.count).littleEndian
        var file = Data(bytes: &length, count: 8)
        file.append(json)
        file.append(contentsOf: body)
        try file.write(to: url)
    }

    /// A directory with one raw file holding each expert's parts together (a 3-byte gap after each
    /// expert), and the index that describes it.
    static func writeIndexedSidecar() throws -> (directory: URL, index: ExpertStore.Index) {
        let partNames = partShapes.map(\.name)
        let expertBytes = partNames.reduce(0) { $0 + record(layer: 0, expert: 0, part: $1).count } + 3
        var body: [UInt8] = Array(repeating: 0xAB, count: 5)  // a header the index skips
        var index: ExpertStore.Index = [:]
        for layer in 0..<2 {
            let layerStart = body.count
            for e in 0..<numExperts {
                for name in partNames { body += record(layer: layer, expert: e, part: name) }
                body += [0xCD, 0xCD, 0xCD]
            }
            var partOffset = 0
            for (name, dtype, shape) in partShapes {
                let bytes = record(layer: 0, expert: 0, part: name).count
                index["layers.\(layer).\(name)"] = ExpertStore.IndexEntry(
                    file: "raw/experts.bin", offset: layerStart + partOffset, nbytes: bytes, stride: expertBytes,
                    shape: shape, dtype: dtype)
                partOffset += bytes
            }
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("indexed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("raw"), withIntermediateDirectories: true)
        try Data(body).write(to: directory.appendingPathComponent("raw/experts.bin"))
        return (directory, index)
    }

    static let config = ExpertSidecarConfig(
        numLayers: 2, numExperts: numExperts, topK: 2, normTopKProb: true, hidden: hidden, expertIntermediate: 2,
        group: 4, quant: "int4g4_affine")

    /// Host input buffers per layer: `gate_q` rows padded to 8 bytes (strided writes), `gate_s` packed.
    final class Buffers {
        let q = UnsafeMutableRawBufferPointer.allocate(byteCount: 2 * 2 * 16, alignment: 16)
        let s = UnsafeMutableRawBufferPointer.allocate(byteCount: 2 * 2 * 4, alignment: 16)
        let w = UnsafeMutableBufferPointer<Float16>.allocate(capacity: 2 * 2)

        init() {
            q.initializeMemory(as: UInt8.self, repeating: 0xEE)
            s.initializeMemory(as: UInt8.self, repeating: 0)
            w.initialize(repeating: 0)
        }

        deinit {
            q.deallocate()
            s.deallocate()
            w.deallocate()
        }

        func inputs(layer: Int) -> ExpertInputBuffers {
            ExpertInputBuffers(
                parts: [
                    .init(
                        base: q.baseAddress! + layer * 32, positionStride: 16, rowStride: 8, rows: 2, rowBytes: 4),
                    .init(base: s.baseAddress! + layer * 8, positionStride: 4, rowStride: 2, rows: 2, rowBytes: 2),
                ],
                routeWeights: w.baseAddress! + layer * 2, routeWeightStride: 1)
        }

        /// The expert whose codes and scales `position` of `layer` holds, checked byte for byte.
        /// `sourceLayer` is the layer whose weights are expected (default: `layer`), for buffers that
        /// layers share.
        func expectHolds(
            layer: Int, position: Int, expert: Int, sourceLayer: Int? = nil,
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            let source = sourceLayer ?? layer
            for r in 0..<2 {
                let row = q.baseAddress! + layer * 32 + position * 16 + r * 8
                let codes = (0..<4).map { row.load(fromByteOffset: $0, as: UInt8.self) }
                #expect(
                    codes
                        == (0..<4).map { ExpertStreamerTests.code(layer: source, expert: expert, row: r, column: $0) },
                    sourceLocation: sourceLocation)
                #expect(row.load(fromByteOffset: 4, as: UInt8.self) == 0xEE, "padding untouched")
                let scale = (s.baseAddress! + layer * 8 + position * 4 + r * 2).loadUnaligned(as: Float16.self)
                #expect(
                    scale == ExpertStreamerTests.scale(layer: source, expert: expert, row: r),
                    sourceLocation: sourceLocation)
            }
        }

        func weight(layer: Int, position: Int) -> Float16 { w[layer * 2 + position] }
    }

    private func makeStreamer(
        url: URL, buffers: Buffers, cacheSlots: Int = 0, prefetch: Bool = false,
        order: ExpertStreamer.SlotOrder = .routed, fill: ExpertSlotLoader.Fill = .uncachedRead,
        config: ExpertSidecarConfig = ExpertStreamerTests.config
    ) throws -> ExpertStreamer {
        try ExpertStreamer(
            sidecar: url, config: config, parts: ["gate_q", "gate_s"],
            inputs: [buffers.inputs(layer: 0), buffers.inputs(layer: 1)], cacheSlotsPerLayer: cacheSlots,
            prefetch: prefetch, slotOrder: order, fill: fill)
    }

    @Test(
        "Routed order writes the selected experts and weights in rank order",
        arguments: [ExpertSlotLoader.Fill.uncachedRead, .mappedCopy])
    func routedOrder(fill: ExpertSlotLoader.Fill) throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let streamer = try makeStreamer(url: url, buffers: buffers, fill: fill)

        let routing = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])
        #expect(routing.experts == [0, 2])
        buffers.expectHolds(layer: 0, position: 0, expert: 0)
        buffers.expectHolds(layer: 0, position: 1, expert: 2)
        // Softmax over the selected logits 3 and 2.
        #expect(buffers.weight(layer: 0, position: 0) == Float16(Float(1 / (1 + exp(-1.0)))))
        #expect(buffers.weight(layer: 0, position: 1) == Float16(Float(1 / (1 + exp(1.0)))))
        #expect(streamer.statistics.misses == 2)
        // Each packed expert part is read once: 4 code bytes and 4 scale bytes.
        #expect(streamer.statistics.bytesRead == 2 * 8)

        // Expert 2 stays at rank 1; expert 3 replaces expert 0 at rank 0.
        _ = try streamer.prepare(layer: 0, hidden: [0, 1, 2, 3])
        buffers.expectHolds(layer: 0, position: 0, expert: 3)
        buffers.expectHolds(layer: 0, position: 1, expert: 2)
        #expect(streamer.statistics.inputHits == 1)
        #expect(streamer.statistics.misses == 3)
        // Layer 1 is untouched by layer 0.
        #expect(buffers.weight(layer: 1, position: 0) == 0)
    }

    @Test("An indexed sidecar of strided records in a raw file serves the same experts")
    func indexedSidecar() throws {
        let (directory, index) = try Self.writeIndexedSidecar()
        defer { try? FileManager.default.removeItem(at: directory) }
        var config = Self.config
        config.tensors = index
        let buffers = Buffers()
        let streamer = try makeStreamer(url: directory, buffers: buffers, cacheSlots: 2, config: config)
        let routing = try streamer.prepare(layer: 1, hidden: [0, 1, 3, 2])
        #expect(routing.experts == [2, 3])
        buffers.expectHolds(layer: 1, position: 0, expert: 2)
        buffers.expectHolds(layer: 1, position: 1, expert: 3)

        // A record that runs past the end of its file is rejected up front.
        var broken = index
        let entry = index["layers.1.gate_s"]!
        broken["layers.1.gate_s"] = ExpertStore.IndexEntry(
            file: entry.file, offset: entry.offset + 1000, nbytes: entry.nbytes, stride: entry.stride,
            shape: entry.shape, dtype: entry.dtype)
        #expect(throws: ExpertStore.StoreError.self) {
            try ExpertStore(index: broken, relativeTo: directory, parts: ["gate_s"])
        }
    }

    @Test("Stable order keeps an expert selected again at its position")
    func stableOrder() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let streamer = try makeStreamer(url: url, buffers: buffers, order: .stable)

        _ = try streamer.prepare(layer: 1, hidden: [3, 1, 2, 0])  // experts 0, 2 at positions 0, 1
        let routing = try streamer.prepare(layer: 1, hidden: [0, 1, 3, 2])  // experts 2 (rank 0), 3
        #expect(routing.experts == [2, 3])
        buffers.expectHolds(layer: 1, position: 1, expert: 2)
        buffers.expectHolds(layer: 1, position: 0, expert: 3)
        // The rank-0 weight follows expert 2 to position 1.
        #expect(buffers.weight(layer: 1, position: 1) == Float16(routing.weights[0]))
        #expect(buffers.weight(layer: 1, position: 0) == Float16(routing.weights[1]))
        #expect(streamer.statistics.inputHits == 1)
        #expect(streamer.statistics.misses == 3)
    }

    @Test("A prefetch fills the host cache, and the layer then copies from it")
    func prefetchThenHit() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let streamer = try makeStreamer(url: url, buffers: buffers, cacheSlots: 3, prefetch: true)
        #expect(streamer.cacheBytes == 2 * 3 * (8 + 4))

        // Predicted from an earlier hidden state: experts 2 and 3 for layer 1.
        streamer.startPrefetch(layer: 1, hidden: [0, 0, 5, 4])
        let routing = try streamer.prepare(layer: 1, hidden: [0, 1, 5, 4])
        #expect(routing.experts == [2, 3])
        buffers.expectHolds(layer: 1, position: 0, expert: 2)
        buffers.expectHolds(layer: 1, position: 1, expert: 3)
        let stats = streamer.statistics
        #expect(stats.prefetchLoads == 2)
        #expect(stats.prefetchHits == 2)
        #expect(stats.cacheHits == 2)
        #expect(stats.misses == 0)
        #expect(stats.bytesRead == 2 * 8)

        // A miss goes through the cache; an expert already at its input skips it.
        _ = try streamer.prepare(layer: 1, hidden: [6, 1, 5, 4])  // experts 0, 2
        buffers.expectHolds(layer: 1, position: 0, expert: 0)
        buffers.expectHolds(layer: 1, position: 1, expert: 2)
        #expect(streamer.statistics.misses == 1)
        #expect(streamer.statistics.cacheHits == 3)
        streamer.resetStatistics()
        #expect(streamer.statistics == .init())
    }

    @Test("Fill-ahead writes the predicted experts to the next layer's inputs while a block runs")
    func fillAhead() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let streamer = try ExpertStreamer(
            sidecar: url, config: Self.config, parts: ["gate_q", "gate_s"],
            inputs: [buffers.inputs(layer: 0), buffers.inputs(layer: 1)], cacheSlotsPerLayer: 3, prefetch: true,
            slotOrder: .routed, fillAhead: true)
        #expect(streamer.fillAheadEnabled)
        #expect(streamer.slotOrder == .stable)

        _ = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])  // layer 0's block runs next
        // Predicted for layer 1: experts 2 and 3, read into the cache and copied to layer 1's inputs.
        streamer.startPrefetch(layer: 1, hidden: [0, 0, 5, 4])
        streamer.finishPrefetch()
        let ahead = try #require(Self.positions(of: [2, 3], inSetOf: buffers, layer: 1))
        buffers.expectHolds(layer: 1, position: ahead[0], expert: 2)
        buffers.expectHolds(layer: 1, position: ahead[1], expert: 3)

        // Layer 1 routes to experts 0 and 2: expert 2 is in place, expert 0 replaces expert 3.
        let routing = try streamer.prepare(layer: 1, hidden: [6, 1, 5, 4])
        #expect(routing.experts == [0, 2])
        buffers.expectHolds(layer: 1, position: ahead[0], expert: 2)
        buffers.expectHolds(layer: 1, position: ahead[1], expert: 0)
        #expect(buffers.weight(layer: 1, position: ahead[0]) == Float16(routing.weights[1]))
        #expect(buffers.weight(layer: 1, position: ahead[1]) == Float16(routing.weights[0]))
        let stats = streamer.statistics
        #expect(stats.filledAhead == 1)
        #expect(stats.inputHits == 0)
        // Layer 0's two misses and expert 0 of layer 1; expert 2 is a cache hit on its prefetch.
        #expect(stats.misses == 3)
        #expect(stats.cacheHits == 1)
        #expect(stats.prefetchHits == 1)
    }

    @Test("Fill-ahead leaves the inputs of the running block alone when layers share one set")
    func fillAheadSharedSet() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let shared = buffers.inputs(layer: 0)
        let streamer = try ExpertStreamer(
            sidecar: url, config: Self.config, parts: ["gate_q", "gate_s"], inputs: [shared, shared],
            cacheSlotsPerLayer: 3, prefetch: true, slotOrder: .stable, fillAhead: true)
        _ = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])  // experts 0, 2 of layer 0
        let before = try #require(Self.positions(of: [0, 2], inSetOf: buffers, layer: 0))
        streamer.startPrefetch(layer: 1, hidden: [0, 0, 5, 4])
        streamer.finishPrefetch()
        buffers.expectHolds(layer: 0, position: before[0], expert: 0)
        buffers.expectHolds(layer: 0, position: before[1], expert: 2)
        // The prediction still warmed the cache.
        _ = try streamer.prepare(layer: 1, hidden: [0, 1, 5, 4])
        #expect(streamer.statistics.prefetchHits == 2)
        #expect(streamer.statistics.filledAhead == 0)
    }

    /// The input positions of `experts` (layer `layer`'s weights) in `layer`'s own buffers.
    static func positions(of experts: [Int], inSetOf buffers: Buffers, layer: Int) -> [Int]? {
        let found = experts.map { expert in
            (0..<2).first { position in
                let row = buffers.q.baseAddress! + layer * 32 + position * 16
                return (0..<4).allSatisfy {
                    row.load(fromByteOffset: $0, as: UInt8.self)
                        == code(layer: layer, expert: expert, row: 0, column: $0)
                }
            }
        }
        return found.contains(nil) ? nil : found.map { $0! }
    }

    @Test("Layers sharing one input set never count the other layer's experts as in place")
    func sharedInputSet() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        for order in [ExpertStreamer.SlotOrder.routed, .stable] {
            let buffers = Buffers()
            let shared = buffers.inputs(layer: 0)
            let streamer = try ExpertStreamer(
                sidecar: url, config: Self.config, parts: ["gate_q", "gate_s"], inputs: [shared, shared],
                cacheSlotsPerLayer: 0, prefetch: false, slotOrder: order)
            _ = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])  // layer 0: experts 0, 2
            #expect(streamer.statistics.misses == 2)
            // Layer 1 routes to the same expert ids, but its experts are different weights.
            let routing = try streamer.prepare(layer: 1, hidden: [3, 1, 2, 0])
            #expect(routing.experts == [0, 2])
            #expect(streamer.statistics.inputHits == 0)
            #expect(streamer.statistics.misses == 4)
            let positions =
                order == .routed ? [0, 1] : try #require(Self.positions(of: [0, 2], in: buffers, layer: 1))
            buffers.expectHolds(layer: 0, position: positions[0], expert: 0, sourceLayer: 1)
            buffers.expectHolds(layer: 0, position: positions[1], expert: 2, sourceLayer: 1)
            // Back to layer 0: the set now holds layer 1's experts, so layer 0 reads its own again.
            _ = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])
            #expect(streamer.statistics.inputHits == 0)
            #expect(streamer.statistics.misses == 6)
            // Layer 0 again with nothing in between: both are in place.
            _ = try streamer.prepare(layer: 0, hidden: [3, 1, 2, 0])
            #expect(streamer.statistics.inputHits == 2)
        }
    }

    /// The input positions of `experts` (layer `layer`'s weights) in the set at layer 0's buffers.
    static func positions(of experts: [Int], in buffers: Buffers, layer: Int) -> [Int]? {
        let found = experts.map { expert in
            (0..<2).first { position in
                let row = buffers.q.baseAddress! + position * 16
                return (0..<4).allSatisfy {
                    row.load(fromByteOffset: $0, as: UInt8.self)
                        == code(layer: layer, expert: expert, row: 0, column: $0)
                }
            }
        }
        return found.contains(nil) ? nil : found.map { $0! }
    }

    @Test("Inputs whose sizes do not match the sidecar are rejected")
    func shapeMismatch() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let wrong = ExpertInputBuffers(
            parts: [
                .init(base: buffers.q.baseAddress!, positionStride: 16, rowStride: 8, rows: 2, rowBytes: 3),
                buffers.inputs(layer: 0).parts[1],
            ],
            routeWeights: buffers.w.baseAddress!, routeWeightStride: 1)
        #expect(throws: ExpertStore.StoreError.self) {
            try ExpertStreamer(
                sidecar: url, config: Self.config, parts: ["gate_q", "gate_s"], inputs: [wrong, wrong],
                cacheSlotsPerLayer: 0)
        }
    }

    /// A directory with `experts.safetensors` holding `gate_q`, `gate_s` and a float32 selection bias
    /// `bias` per layer (`biasDType` F16 to store it in the wrong type), and `routers.safetensors` holding
    /// float16 identity routers, which `experts.safetensors` lacks.
    static func writeRoutingSidecar(bias: [Float], biasDType: String = "F32") throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("routing-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let biasBytes = bias.flatMap { biasDType == "F32" ? f32($0) : f16(Float16($0)) }
        let experts = (0..<2).flatMap { layer in
            partShapes.filter { $0.name != "router" }.map { name, dtype, shape in
                (
                    name: "layers.\(layer).\(name)", dtype: dtype, shape: shape,
                    bytes: (0..<numExperts).flatMap { record(layer: layer, expert: $0, part: name) }
                )
            } + [(name: "layers.\(layer).bias", dtype: biasDType, shape: [numExperts], bytes: biasBytes)]
        }
        try writeSafetensors(experts, to: directory.appendingPathComponent(ExpertSidecarNames.weightsFile))
        let identity = (0..<numExperts).flatMap { e in (0..<hidden).flatMap { f16($0 == e ? 1 : 0) } }
        let routers = (0..<2).map { layer in
            (name: "layers.\(layer).router", dtype: "F16", shape: [numExperts, hidden], bytes: identity)
        }
        try writeSafetensors(routers, to: directory.appendingPathComponent("routers.safetensors"))
        return directory
    }

    static var routingConfig: ExpertSidecarConfig {
        var config = ExpertStreamerTests.config
        config.scoring = "sigmoid"
        config.routeScale = 2.5
        config.selectionBias = "bias"
        config.routers = "routers.safetensors"
        return config
    }

    @Test("experts.json's scoring, route scale, selection bias and routers file reach the routing")
    func sidecarRoutingRule() throws {
        // The bias lifts expert 1 over experts 0 and 2: sigmoid([3, 1, 2, 0]) + bias ranks [1, 0].
        let bias: [Float] = [0, 0.3, 0, 0]
        let url = try Self.writeRoutingSidecar(bias: bias)
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        let streamer = try makeStreamer(url: url, buffers: buffers, config: Self.routingConfig)
        let hidden: [Float] = [3, 1, 2, 0]
        let expected = ExpertRouting.route(
            logits: hidden, k: 2, scoring: .sigmoid, selectionBias: bias, normalize: true, routeScale: 2.5)
        #expect(expected.experts == [1, 0])
        for layer in 0..<2 {
            let routing = try streamer.prepare(layer: layer, hidden: hidden)
            #expect(routing.experts == expected.experts)
            for (actual, wanted) in zip(routing.weights, expected.weights) { #expect(abs(actual - wanted) < 1e-6) }
            #expect(abs(routing.weights.reduce(0, +) - 2.5) < 1e-5)
            buffers.expectHolds(layer: layer, position: 0, expert: 1)
            buffers.expectHolds(layer: layer, position: 1, expert: 0)
            #expect(buffers.weight(layer: layer, position: 0) == Float16(expected.weights[0]))
        }
        // The predictor ranks with the same bias.
        #expect(streamer.predictor.predict(layer: 1, hidden: hidden) == expected.experts)
    }

    @Test("A selection bias that is not one float32 per expert is rejected")
    func selectionBiasMustBeFloat32() throws {
        let url = try Self.writeRoutingSidecar(bias: [0, 0.3, 0, 0], biasDType: "F16")
        defer { try? FileManager.default.removeItem(at: url) }
        let buffers = Buffers()
        #expect(throws: ExpertStore.StoreError.self) {
            try makeStreamer(url: url, buffers: buffers, config: Self.routingConfig)
        }
    }

    @Test("A separate routers file serves the router alone; a set that mixes it with other parts is refused")
    func routersFileServesRouterOnly() throws {
        let url = try Self.writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        // experts.safetensors holds the router too, so a mixed set looked up there would open quietly.
        var config = Self.config
        config.routers = ExpertSidecarNames.weightsFile
        #expect(try config.openStore(directory: url, parts: [ExpertSidecarNames.routerPart]).parts == ["router"])
        #expect(try config.openStore(directory: url, parts: ["gate_q"]).parts == ["gate_q"])
        #expect(throws: ExpertStore.StoreError.self) {
            try config.openStore(directory: url, parts: [ExpertSidecarNames.routerPart, "gate_q"])
        }
    }

    @Test("experts.json decodes, and affine quantization means unsigned codes")
    func sidecarConfig() throws {
        let json = """
            {"num_layers": 1, "num_experts": 8, "top_k": 2, "norm_topk_prob": true, "hidden": 64,
             "expert_intermediate": 128, "group": 64, "moe_layers": [1], "quant": "int4g64_affine",
             "tensors": {"layers.0.gate_q": {"file": "experts.bin", "offset": 0, "expert_stride": 2654208,
             "nbytes": 786432, "shape": [128, 768, 1024], "dtype": "uint8"}}}
            """
        let config = try JSONDecoder().decode(ExpertSidecarConfig.self, from: Data(json.utf8))
        try config.validate()
        #expect(config.modelLayers == [1])
        #expect(
            config.tensors?["layers.0.gate_q"]
                == ExpertStore.IndexEntry(
                    file: "experts.bin", offset: 0, nbytes: 786_432, stride: 2_654_208, shape: [128, 768, 1024],
                    dtype: "U8"))
        #expect(config.resolvedInt4Encoding == .unsigned)
        var symmetric = config
        symmetric.quant = "int4g64"
        #expect(symmetric.resolvedInt4Encoding == .twosComplement)
        symmetric.moeLayers = [1, 0]
        #expect(throws: ExpertStore.StoreError.self) { try symmetric.validate() }
    }
}
