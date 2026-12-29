// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

@Suite("Expert routing")
struct ExpertRoutingTests {
    private let logits: [Float] = [0.3, -1.2, 2.5, 0.9, 2.5, -0.4, 1.7, 0.0]

    @Test("Top-k breaks ties by the lower index")
    func topKTies() {
        let scores: [Float] = [1, 3, 2, 3, 2, 3, 0, 2]
        #expect(scores.withUnsafeBufferPointer { ExpertRouting.topK($0, k: 4) } == [1, 3, 5, 2])
        #expect(scores.withUnsafeBufferPointer { ExpertRouting.topK($0, k: 8) } == [1, 3, 5, 2, 4, 7, 0, 6])
    }

    // The expected values come from `coreai_models.primitives.moe_routing.route` on the same logits.

    @Test("Normalized softmax routing matches the exporter")
    func softmaxNormalized() {
        let (experts, weights) = ExpertRouting.route(logits: logits, k: 3)
        #expect(experts == [2, 4, 6])
        expectClose(weights, [0.4082751, 0.4082751, 0.1834498])
    }

    @Test("Unnormalized softmax routing matches the exporter")
    func softmaxUnnormalized() {
        let (experts, weights) = ExpertRouting.route(logits: logits, k: 3, normalize: false)
        #expect(experts == [2, 4, 6])
        expectClose(weights, [0.3420136, 0.3420136, 0.1536766])
    }

    @Test("Sigmoid routing ranks with the bias and weights without it")
    func sigmoidBias() {
        var bias = [Float](repeating: 0, count: 8)
        bias[5] = 0.6
        let (experts, weights) = ExpertRouting.route(
            logits: logits, k: 2, scoring: .sigmoid, selectionBias: bias, routeScale: 2.5)
        #expect(experts == [5, 2])
        expectClose(weights, [0.7569336, 1.7430663])
    }

    @Test("The predictor applies the layer's router and ranks its logits")
    func predictor() {
        let hidden: [Float] = [1, -2, 0.5]
        // Two layers, four experts, hidden size three.
        let layer0: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]
        let layer1: [Float] = [0, 0, -1, 0, -1, 0, -1, 0, 0, 2, 0, 0]
        let predictor = ExpertRouterPredictor(routers: [layer0, layer1], numExperts: 4, hiddenSize: 3, count: 2)
        expectClose(predictor.logits(layer: 0, hidden: hidden), [1, -2, 0.5, -0.5])
        #expect(predictor.predict(layer: 0, hidden: hidden) == [0, 2])
        expectClose(predictor.logits(layer: 1, hidden: hidden), [-0.5, 2, -1, 2])
        #expect(predictor.predict(layer: 1, hidden: hidden) == [1, 3])
    }

    @Test(
        "With a selection bias, the predictor ranks the experts route selects, softmax renormalized or not",
        arguments: [true, false])
    func predictorRanksLikeRoute(normalize: Bool) {
        // One layer, two experts, hidden size one: the logits are [0, 1]. Normalized softmax routing
        // ranks logits + bias, [0.5, 1], and selects expert 1; softmax + bias, [0.77, 0.73], selects
        // expert 0.
        let bias: [Float] = [0.5, 0]
        let predictor = ExpertRouterPredictor(
            routers: [[0, 1]], numExperts: 2, hiddenSize: 1, count: 1, scoring: .softmax, normalize: normalize,
            selectionBias: [bias])
        let routed = ExpertRouting.route(
            logits: predictor.logits(layer: 0, hidden: [1]), k: 1, scoring: .softmax, selectionBias: bias,
            normalize: normalize)
        #expect(routed.experts == (normalize ? [1] : [0]))
        #expect(predictor.predict(layer: 0, hidden: [1]) == routed.experts)
    }

    private func expectClose(_ actual: [Float], _ expected: [Float], tolerance: Float = 1e-6) {
        #expect(actual.count == expected.count)
        for (a, e) in zip(actual, expected) { #expect(abs(a - e) <= tolerance, "\(a) vs \(e)") }
    }
}

@Suite("Expert cache")
struct ExpertCacheTests {
    @Test("Misses fill empty slots, then hits reuse them")
    func missesThenHits() {
        let cache = ExpertCache(numLayers: 2, numExperts: 8, slotsPerLayer: 3)
        #expect(
            cache.acquire(layer: 0, experts: [5, 1])
                == [.init(slot: 0, needsLoad: true), .init(slot: 1, needsLoad: true)])
        #expect(
            cache.acquire(layer: 0, experts: [1, 5])
                == [.init(slot: 1, needsLoad: false), .init(slot: 0, needsLoad: false)])
        // Layers are independent.
        #expect(cache.acquire(layer: 1, experts: [5]) == [.init(slot: 0, needsLoad: true)])
        #expect(cache.statistics == .init(hits: 2, misses: 3, prefetchLoads: 0, prefetchHits: 0))
        #expect(abs(cache.statistics.hitRate - 0.4) < 1e-12)
    }

    @Test("The least recently used expert is evicted")
    func leastRecentlyUsed() {
        let cache = ExpertCache(numLayers: 1, numExperts: 8, slotsPerLayer: 3)
        _ = cache.acquire(layer: 0, experts: [0, 1, 2])
        _ = cache.acquire(layer: 0, experts: [0])
        _ = cache.acquire(layer: 0, experts: [2])
        // Expert 1 is the oldest.
        #expect(cache.acquire(layer: 0, experts: [3]) == [.init(slot: 1, needsLoad: true)])
        #expect(cache.slot(layer: 0, expert: 1) == nil)
        #expect(cache.slot(layer: 0, expert: 3) == 1)
    }

    @Test("A miss never evicts an expert acquired with it")
    func pinnedTogether() {
        let cache = ExpertCache(numLayers: 1, numExperts: 8, slotsPerLayer: 2)
        _ = cache.acquire(layer: 0, experts: [0])
        _ = cache.acquire(layer: 0, experts: [1])
        // Expert 0 is older, but it is acquired with the miss, so expert 1 goes.
        #expect(
            cache.acquire(layer: 0, experts: [4, 0])
                == [.init(slot: 1, needsLoad: true), .init(slot: 0, needsLoad: false)])
    }

    @Test("Prefetch takes free and old slots but not pinned ones")
    func prefetchRespectsPins() {
        let cache = ExpertCache(numLayers: 1, numExperts: 8, slotsPerLayer: 3)
        _ = cache.acquire(layer: 0, experts: [0, 1])
        let loads = cache.prefetch(layer: 0, experts: [1, 6, 7])
        // Expert 1 is resident; only one slot is free of pins, so expert 7 does not fit.
        #expect(loads.map(\.expert) == [6])
        #expect(loads.map(\.slot) == [2])
        #expect(cache.slot(layer: 0, expert: 0) == 0)
        #expect(cache.acquire(layer: 0, experts: [6]) == [.init(slot: 2, needsLoad: false)])
        #expect(cache.statistics.prefetchLoads == 1)
        #expect(cache.statistics.prefetchHits == 1)
    }

    @Test("A prefetched expert counts one prefetch hit")
    func prefetchHitOnce() {
        let cache = ExpertCache(numLayers: 1, numExperts: 4, slotsPerLayer: 2)
        _ = cache.prefetch(layer: 0, experts: [3])
        _ = cache.acquire(layer: 0, experts: [3])
        _ = cache.acquire(layer: 0, experts: [3])
        #expect(cache.statistics == .init(hits: 2, misses: 0, prefetchLoads: 1, prefetchHits: 1))
        cache.resetStatistics()
        #expect(cache.statistics == .init())
    }

    @Test("The decaying count keeps a frequently used expert over a recent one")
    func decayingFrequency() {
        let cache = ExpertCache(numLayers: 1, numExperts: 8, slotsPerLayer: 2, policy: .decayingFrequency())
        for _ in 0..<5 { _ = cache.acquire(layer: 0, experts: [0]) }
        _ = cache.acquire(layer: 0, experts: [1])
        // Least recently used would evict expert 0; its count (about 5) beats expert 1's (1).
        #expect(cache.acquire(layer: 0, experts: [2]) == [.init(slot: 1, needsLoad: true)])
        #expect(cache.slot(layer: 0, expert: 0) == 0)
    }

    @Test("An unconfirmed prefetch is the first expert a decaying count evicts")
    func decayingFrequencyPrefetch() {
        let cache = ExpertCache(numLayers: 1, numExperts: 8, slotsPerLayer: 3, policy: .decayingFrequency())
        _ = cache.acquire(layer: 0, experts: [0])
        #expect(cache.prefetch(layer: 0, experts: [5]).map(\.slot) == [1])
        _ = cache.acquire(layer: 0, experts: [1])
        // Slots: expert 0 (count ~0.99), expert 5 (prefetched, ~0.198), expert 1 (1). Expert 5 goes.
        #expect(cache.acquire(layer: 0, experts: [2]) == [.init(slot: 1, needsLoad: true)])
        #expect(cache.slot(layer: 0, expert: 5) == nil)
    }

    @Test("Invalidating a slot empties it")
    func invalidate() {
        let cache = ExpertCache(numLayers: 1, numExperts: 4, slotsPerLayer: 2)
        _ = cache.acquire(layer: 0, experts: [3])
        cache.invalidate(layer: 0, slot: 0)
        #expect(cache.slot(layer: 0, expert: 3) == nil)
        #expect(cache.acquire(layer: 0, experts: [3]) == [.init(slot: 0, needsLoad: true)])
    }
}

@Suite("Expert store and slot loader")
struct ExpertSlotLoaderTests {
    /// A sidecar with two layers, four experts, and parts `a` (6 bytes a record) and `b` (2 float16
    /// values a record). Byte `i` of a record for layer `l`, expert `e`, part `a` is
    /// `100 * l + 10 * e + i`.
    private func writeSidecar() throws -> URL {
        var header: [String: Any] = [:]
        var body: [UInt8] = []
        for layer in 0..<2 {
            let a = (0..<4).flatMap { e in (0..<6).map { UInt8(100 * layer + 10 * e + $0) } }
            let b = (0..<4).flatMap { e in
                [Float16(Float(layer * 4 + e)), Float16(-1)].flatMap { value in
                    withUnsafeBytes(of: value.bitPattern.littleEndian) { Array($0) }
                }
            }
            for (name, dtype, shape, bytes) in [
                ("layers.\(layer).a", "U8", [4, 6], a), ("layers.\(layer).b", "F16", [4, 2], b),
            ] {
                header[name] = [
                    "dtype": dtype, "shape": shape, "data_offsets": [body.count, body.count + bytes.count],
                ]
                body += bytes
            }
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var length = UInt64(json.count).littleEndian
        var file = Data(bytes: &length, count: 8)
        file.append(json)
        file.append(contentsOf: body)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            "experts-\(UUID().uuidString).safetensors")
        try file.write(to: url)
        return url
    }

    @Test("The store reads every layer's records")
    func storeLayout() throws {
        let url = try writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let store = try ExpertStore(contentsOf: url)
        #expect(store.numLayers == 2)
        #expect(store.numExperts == 4)
        #expect(store.parts == ["a", "b"])
        #expect(store.recordBytes == [6, 4])
        #expect(Array(store.record(layer: 1, expert: 2, part: 0)) == [120, 121, 122, 123, 124, 125])
        let b = store.record(layer: 1, expert: 3, part: 1).loadUnaligned(as: UInt16.self)
        #expect(Float16(bitPattern: UInt16(littleEndian: b)) == 7)
        store.prefetch(layer: 0, expert: 3)
    }

    @Test("The store rejects tensors that are not per-layer expert parts")
    func storeRejectsBadNames() throws {
        let header: [String: Any] = ["experts.a": ["dtype": "U8", "shape": [2, 1], "data_offsets": [0, 2]]]
        let json = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(json.count).littleEndian
        var file = Data(bytes: &length, count: 8)
        file.append(json)
        file.append(contentsOf: [0, 0])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("bad-\(UUID().uuidString).safetensors")
        try file.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: ExpertStore.StoreError.self) { try ExpertStore(contentsOf: url) }
    }

    @Test(
        "Loads and prefetches copy each expert into its slot",
        arguments: [ExpertSlotLoader.Fill.mappedCopy, .uncachedRead])
    func loaderFillsSlots(fill: ExpertSlotLoader.Fill) throws {
        let url = try writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let loader = ExpertSlotLoader(store: try ExpertStore(contentsOf: url), slotsPerLayer: 2, fill: fill)

        #expect(try loader.load(layer: 1, experts: [3, 0]) == [0, 1])
        #expect(Array(loader.slot(0, layer: 1, part: 0)) == [130, 131, 132, 133, 134, 135])
        #expect(Array(loader.slot(1, layer: 1, part: 0)) == [100, 101, 102, 103, 104, 105])
        let b = loader.slot(0, layer: 1, part: 1).loadUnaligned(as: UInt16.self)
        #expect(Float16(bitPattern: UInt16(littleEndian: b)) == 7)
        // Layer 0's slots are untouched.
        #expect(loader.layerSlots(layer: 0, part: 0).allSatisfy { $0 == 0 })

        try loader.prefetch(layer: 0, experts: [2])
        #expect(Array(loader.slot(0, layer: 0, part: 0)) == [20, 21, 22, 23, 24, 25])
        #expect(try loader.load(layer: 0, experts: [2]) == [0])
        #expect(loader.cache.statistics.prefetchHits == 1)

        // A third expert in layer 1 evicts the least recently used one (expert 3, slot 0).
        #expect(try loader.load(layer: 1, experts: [0]) == [1])
        #expect(try loader.load(layer: 1, experts: [1]) == [0])
        #expect(Array(loader.slot(0, layer: 1, part: 0)) == [110, 111, 112, 113, 114, 115])
    }

    @Test("A failed read leaves no expert of the call reported as resident, not even one that was read")
    func failedReadInvalidates() throws {
        let url = try writeSidecar()
        defer { try? FileManager.default.removeItem(at: url) }
        let loader = ExpertSlotLoader(store: try ExpertStore(contentsOf: url), slotsPerLayer: 2, fill: .uncachedRead)
        // Cut the file after the store has validated it. `layers.1.b` is the last tensor, four bytes per
        // expert: dropping 12 bytes keeps expert 0's record and cuts expert 3's, so only expert 3 fails.
        let size = try #require(try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(size - 12))
        try handle.close()

        #expect(throws: ExpertStore.StoreError.self) { try loader.load(layer: 1, experts: [0, 3]) }
        #expect(loader.cache.slot(layer: 1, expert: 0) == nil)
        #expect(loader.cache.slot(layer: 1, expert: 3) == nil)
    }

    /// An index of `layers.<L>.<part>` entries over raw files, each record `nbytes` bytes.
    private func indexEntry(
        file: String, offset: Int = 0, nbytes: Int = 4, stride: Int? = nil, experts: Int = 4
    ) -> ExpertStore.IndexEntry {
        ExpertStore.IndexEntry(
            file: file, offset: offset, nbytes: nbytes, stride: stride, shape: [experts, nbytes], dtype: "U8")
    }

    @Test("An indexed store opens only the files of the parts it serves")
    func indexedStoreOpensSelectedFiles() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("index-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data((0..<16).map(UInt8.init)).write(to: directory.appendingPathComponent("router.bin"))
        // The weights file is never written: a store of the router alone must not need it.
        let index: ExpertStore.Index = [
            "layers.0.router": indexEntry(file: "router.bin"),
            "layers.0.gate_q": indexEntry(file: "weights.bin"),
        ]
        let store = try ExpertStore(index: index, relativeTo: directory, parts: ["router"])
        #expect(store.parts == ["router"])
        #expect(Array(store.record(layer: 0, expert: 2, part: 0)) == [8, 9, 10, 11])
        #expect(throws: ExpertStore.StoreError.self) {
            try ExpertStore(index: index, relativeTo: directory, parts: ["gate_q"])
        }
    }

    @Test(
        "Offsets, strides and sizes too large to add up are rejected, not trapped on",
        arguments: [
            (offset: 0, nbytes: 4, stride: Int.max / 2),
            (offset: Int.max - 4, nbytes: 4, stride: 4),
            (offset: 0, nbytes: Int.max / 2, stride: Int.max / 2),
        ])
    func storeRejectsOverflowingIndex(offset: Int, nbytes: Int, stride: Int) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("index-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(repeating: 0, count: 16).write(to: directory.appendingPathComponent("experts.bin"))
        let index = ["layers.0.a": indexEntry(file: "experts.bin", offset: offset, nbytes: nbytes, stride: stride)]
        #expect(throws: ExpertStore.StoreError.self) { try ExpertStore(index: index, relativeTo: directory) }
    }
}
