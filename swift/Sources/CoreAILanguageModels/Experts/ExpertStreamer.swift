// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Dispatch
import Foundation

/// Where one layer's selected experts go: the `K` positions of each expert input of the block that
/// computes the layer's experts, and its route weights.
struct ExpertInputBuffers {
    /// One part of the `K` experts: `positions` blocks of `rows` rows of `rowBytes` bytes.
    struct Part {
        let base: UnsafeMutableRawPointer
        /// Bytes from one position (expert) to the next.
        let positionStride: Int
        /// Bytes from one row to the next within a position.
        let rowStride: Int
        let rows: Int
        let rowBytes: Int

        /// Bytes of one position's rows, packed.
        var recordBytes: Int { rows * rowBytes }

        /// Copies one packed record into `position`, row by row unless the rows are contiguous.
        func write(_ record: UnsafeRawPointer, position: Int) {
            let destination = base + position * positionStride
            if rowStride == rowBytes {
                destination.copyMemory(from: record, byteCount: recordBytes)
            } else {
                for row in 0..<rows {
                    (destination + row * rowStride).copyMemory(from: record + row * rowBytes, byteCount: rowBytes)
                }
            }
        }
    }

    /// Indexed like the streamer's ``ExpertStreamer/partNames``.
    let parts: [Part]
    /// `K` float16 route weights, `routeWeightStride` elements apart.
    let routeWeights: UnsafeMutablePointer<Float16>
    let routeWeightStride: Int
}

/// The host side of a streaming mixture-of-experts decode: routes each layer on the CPU and makes
/// its selected experts the inputs of the block that computes them.
///
/// Two levels hold experts in memory:
/// - The block inputs themselves (``ExpertInputBuffers``; layers may share a set, see
///   ``init(sidecar:config:parts:inputs:cacheSlotsPerLayer:policy:prefetch:slotOrder:fill:)``). With
///   ``SlotOrder/stable`` an expert selected again stays at its position and costs nothing; with
///   ``SlotOrder/routed`` position `k` holds the `k`-th selected expert, so only an expert selected
///   at the same rank again is free.
/// - An optional host cache (``ExpertSlotLoader``) of more experts per layer, which also takes the
///   experts ``ExpertRouterPredictor`` predicts for the next layer while the current block runs.
///
/// Experts in neither are read from the sidecar, all misses of a layer in parallel.
///
/// With `fillAhead`, the predicted experts also go straight into the next layer's input set while
/// the current block runs (when that set is not the one the current block reads), so the copy of a
/// correctly predicted expert is off the critical path: between two calls only the routing and the
/// mispredicted experts remain. Experts are then placed as ``SlotOrder/stable`` places them.
///
/// Not thread-safe: one decode loop owns it. Prefetch fills (and fill-ahead copies) run on a
/// background queue and are committed at the next ``prepare(layer:hidden:)``, ``finishPrefetch()``
/// or ``resetStatistics()``.
final class ExpertStreamer {
    /// How a layer's selected experts map to input positions.
    enum SlotOrder: String, Sendable {
        /// Position `k` holds the `k`-th ranked expert: the program sums the experts in routing order.
        case routed
        /// A selected expert keeps the position it already has, and its route weight moves with it.
        case stable
    }

    /// Counts since the streamer was created or ``resetStatistics()`` was called.
    struct Statistics: Equatable, Sendable {
        /// Layers routed.
        var layers = 0
        /// Selected experts already at an input position, fill-ahead ones excluded.
        var inputHits = 0
        /// Selected experts a fill-ahead had written to their input position (also counted by the
        /// host cache as hits).
        var filledAhead = 0
        /// Selected experts copied from the host cache.
        var cacheHits = 0
        /// Selected experts read from the sidecar when needed.
        var misses = 0
        /// Experts the predictor loaded ahead into the host cache.
        var prefetchLoads = 0
        /// Cache hits on a prefetched expert that no layer had used yet.
        var prefetchHits = 0
        /// Bytes read from the sidecar, prefetches included.
        var bytesRead = 0
        /// Seconds a ``prepare(layer:hidden:)`` waited for a prefetch (and fill-ahead) to finish.
        var prefetchWaitSeconds = 0.0
        /// Seconds a ``prepare(layer:hidden:)`` spent writing experts to the inputs, reads of misses
        /// included.
        var fillSeconds = 0.0

        /// Selected experts that needed no read when the layer ran.
        var hits: Int { inputHits + cacheHits }

        /// Fraction of selected experts that needed no read when the layer ran.
        var hitRate: Double {
            let total = hits + misses
            return total == 0 ? 0 : Double(hits) / Double(total)
        }
    }

    let config: ExpertSidecarConfig
    /// The sidecar parts written to the inputs, in the order of ``ExpertInputBuffers/parts``.
    let partNames: [String]
    let slotOrder: SlotOrder
    let prefetchEnabled: Bool
    /// Whether ``startPrefetch(layer:hidden:)`` also writes the predicted experts to their inputs.
    let fillAheadEnabled: Bool
    let store: ExpertStore
    /// The host cache, or nil when every expert outside the block inputs is read from the sidecar.
    let loader: ExpertSlotLoader?
    let predictor: ExpertRouterPredictor
    /// The routing rule of `experts.json`.
    let scoring: ExpertRouting.Scoring
    let routeScale: Float

    private let inputs: [ExpertInputBuffers]
    private let codecs: [ExpertSlotLoader.Codec]
    private let fill: ExpertSlotLoader.Fill
    /// The store's index of each part, indexed like ``partNames``.
    private let storePart: [Int]
    /// The expert at each input position (`-1` for none): `inputExpert[layer][position]`. Valid
    /// only while the layer owns its input set (``setOwner``).
    private var inputExpert: [[Int]]
    /// The input set of each layer: layers whose buffers share storage share a set.
    private let inputSet: [Int]
    /// The layer whose experts each input set holds, nil before any.
    private var setOwner: [Int?]
    /// Position bookkeeping for ``SlotOrder/stable``.
    private let positions: ExpertCache
    private var counts = Statistics()
    private var directBytesRead = 0
    /// The layer of the latest ``prepare(layer:hidden:)``: its block is the one running while a
    /// prefetch for another layer fills.
    private var preparedLayer: Int?
    /// Per layer, the experts a committed fill-ahead wrote to its inputs and no prepare has used.
    private var aheadExperts: [Set<Int>]

    private let prefetchQueue = DispatchQueue(label: "ExpertStreamer.prefetch", qos: .userInitiated)
    private var pendingPrefetch: PrefetchJob?

    /// - Parameters:
    ///   - directory: The directory of `experts.json`, which relative sidecar paths resolve against.
    ///   - parts: The sidecar parts to write (for example `gate_q`, `gate_s`), in the order of each
    ///     ``ExpertInputBuffers/parts``.
    ///   - inputs: The input buffers of each sidecar layer. Layers may share buffers (the same
    ///     storage): a layer then finds its last experts in place only if no other layer wrote the
    ///     buffers since.
    ///   - cacheSlotsPerLayer: Experts the host cache holds per layer; 0 for no host cache, otherwise
    ///     at least `top_k`.
    ///   - prefetch: Whether ``startPrefetch(layer:hidden:)`` loads anything; needs a host cache.
    ///   - slotOrder: How selected experts map to input positions; ``SlotOrder/stable`` with
    ///     `fillAhead`.
    ///   - fillAhead: Whether a prefetch also writes the predicted experts to the layer's inputs;
    ///     needs `prefetch`, and takes effect for a layer whose input set differs from the one of the
    ///     layer prepared last.
    init(
        sidecar directory: URL, config: ExpertSidecarConfig, parts: [String], inputs: [ExpertInputBuffers],
        cacheSlotsPerLayer: Int,
        policy: ExpertCache.ReplacementPolicy = .leastRecentlyUsed, prefetch: Bool = true,
        slotOrder: SlotOrder = .routed, fill: ExpertSlotLoader.Fill = .uncachedRead, fillAhead: Bool = false
    ) throws {
        try config.validate()
        guard !parts.isEmpty, Set(parts).count == parts.count, !parts.contains(ExpertSidecarNames.routerPart) else {
            throw ExpertStore.StoreError.invalid("expert parts must be distinct and not the router, got \(parts)")
        }
        let store = try config.openStore(directory: directory, parts: Set(parts))
        guard store.numLayers == config.numLayers, store.numExperts == config.numExperts else {
            throw ExpertStore.StoreError.invalid(
                "the sidecar has \(store.numLayers) layers of \(store.numExperts) experts; experts.json says "
                    + "\(config.numLayers) of \(config.numExperts)")
        }
        guard inputs.count == config.numLayers else {
            throw ExpertStore.StoreError.invalid("\(inputs.count) input buffer sets for \(config.numLayers) layers")
        }
        let storePart = parts.map { store.partIndex($0)! }
        let codecs = try Self.codecs(store: store, config: config, parts: parts, storePart: storePart, inputs: inputs)

        guard cacheSlotsPerLayer == 0 || (config.topK...config.numExperts).contains(cacheSlotsPerLayer) else {
            throw ExpertStore.StoreError.invalid(
                "the host cache needs 0 or \(config.topK)...\(config.numExperts) slots per layer, got "
                    + "\(cacheSlotsPerLayer)")
        }
        self.config = config
        self.partNames = parts
        let fillAhead = fillAhead && prefetch && cacheSlotsPerLayer > 0
        self.fillAheadEnabled = fillAhead
        self.slotOrder = fillAhead ? .stable : slotOrder
        self.store = store
        self.codecs = codecs
        self.fill = fill
        self.storePart = storePart
        self.inputs = inputs
        self.loader =
            cacheSlotsPerLayer > 0
            ? ExpertSlotLoader(
                store: store, slotsPerLayer: cacheSlotsPerLayer, policy: policy, fill: fill, codecs: codecs) : nil
        self.prefetchEnabled = prefetch && cacheSlotsPerLayer > 0
        self.scoring = try config.resolvedScoring
        self.routeScale = Float(config.routeScale ?? 1)
        self.predictor = ExpertRouterPredictor(
            routers: try Self.loadRouters(directory: directory, config: config), numExperts: config.numExperts,
            hiddenSize: config.hidden, count: config.topK, scoring: scoring,
            selectionBias: try Self.loadSelectionBias(directory: directory, config: config))
        self.inputExpert = Array(
            repeating: Array(repeating: -1, count: config.topK), count: config.numLayers)
        let firstBase = inputs.map { $0.parts.first?.base }
        let inputSet = firstBase.indices.map { layer in firstBase.firstIndex { $0 == firstBase[layer] }! }
        self.inputSet = inputSet
        self.setOwner = Array(repeating: nil, count: inputs.count)
        self.aheadExperts = Array(repeating: [], count: config.numLayers)
        self.positions = ExpertCache(
            numLayers: config.numLayers, numExperts: config.numExperts, slotsPerLayer: config.topK)
    }

    deinit { pendingPrefetch?.group.wait() }

    /// A prefetch fill running on the background queue. The decode loop does not touch the loader's
    /// planned slots, or read `result`, before it waits for `group`.
    private final class PrefetchJob: @unchecked Sendable {
        /// One predicted expert to copy from its host cache slot to an input position.
        typealias Copy = (expert: Int, slot: Int, position: Int)

        let loader: ExpertSlotLoader
        let layer: Int
        let loads: [ExpertSlotLoader.Load]
        /// Fill-ahead copies, after the loads; nil without fill-ahead.
        let copies: [Copy]
        let buffers: ExpertInputBuffers?
        let storePart: [Int]
        let group = DispatchGroup()
        var result: (failed: [ExpertSlotLoader.Load], error: (any Error)?) = ([], nil)

        init(
            loader: ExpertSlotLoader, layer: Int, loads: [ExpertSlotLoader.Load], copies: [Copy] = [],
            buffers: ExpertInputBuffers? = nil, storePart: [Int] = []
        ) {
            self.loader = loader
            self.layer = layer
            self.loads = loads
            self.copies = copies
            self.buffers = buffers
            self.storePart = storePart
        }

        /// The copies whose slot holds its expert after the loads.
        var completedCopies: [Copy] {
            let failed = Set(result.failed.map(\.slot))
            return copies.filter { !failed.contains($0.slot) }
        }

        func run() {
            result = loader.fill(loads, layer: layer)
            guard let buffers, !copies.isEmpty else { return }
            let copies = completedCopies
            let parts = storePart.count
            concurrentForEach(copies.count * parts) { task in
                let copy = copies[task / parts]
                let part = task % parts
                let source = loader.slot(copy.slot, layer: layer, part: storePart[part])
                buffers.parts[part].write(source.baseAddress!, position: copy.position)
            }
        }
    }

    /// Bytes of one expert at an input position (all parts, unpacked).
    var expertBytes: Int { inputs.first.map { $0.parts.reduce(0) { $0 + $1.recordBytes } } ?? 0 }

    /// Bytes of the host cache's slots.
    var cacheBytes: Int { loader?.totalSlotBytes ?? 0 }

    var statistics: Statistics {
        var result = counts
        result.bytesRead = directBytesRead + (loader?.bytesRead ?? 0)
        if let cache = loader?.cache.statistics {
            result.cacheHits = cache.hits
            result.misses = cache.misses
            result.prefetchLoads = cache.prefetchLoads
            result.prefetchHits = cache.prefetchHits
        }
        return result
    }

    func resetStatistics() {
        finishPrefetch()
        counts = Statistics()
        directBytesRead = 0
        loader?.resetStatistics()
    }

    /// The router logits of `layer` for `hidden` (`config.hidden` float32 values).
    func routerLogits(layer: Int, hidden: [Float]) -> [Float] { predictor.logits(layer: layer, hidden: hidden) }

    /// Routes `layer` for `hidden`, the input of the layer's experts, and writes the selected experts
    /// and their weights to the layer's input buffers.
    ///
    /// - Returns: The selected experts and their float32 weights, highest score first.
    @discardableResult
    func prepare(layer: Int, hidden: [Float]) throws -> (experts: [Int], weights: [Float]) {
        let waitStart = DispatchTime.now().uptimeNanoseconds
        finishPrefetch()
        counts.prefetchWaitSeconds += Double(DispatchTime.now().uptimeNanoseconds - waitStart) / 1e9
        let routing = ExpertRouting.route(
            logits: routerLogits(layer: layer, hidden: hidden), k: config.topK, scoring: scoring,
            selectionBias: predictor.selectionBias?[layer], normalize: config.normTopKProb, routeScale: routeScale)
        counts.layers += 1
        claimInputs(layer: layer)
        preparedLayer = layer
        let ahead = aheadExperts[layer]
        aheadExperts[layer] = []

        // Input position of each selected expert, and the positions to fill.
        var position = [Int](repeating: 0, count: config.topK)
        var toFill: [(expert: Int, position: Int)] = []
        switch slotOrder {
        case .routed:
            for (rank, expert) in routing.experts.enumerated() {
                position[rank] = rank
                if inputExpert[layer][rank] != expert { toFill.append((expert, rank)) }
            }
        case .stable:
            for (rank, placement) in positions.acquire(layer: layer, experts: routing.experts).enumerated() {
                position[rank] = placement.slot
                if placement.needsLoad { toFill.append((routing.experts[rank], placement.slot)) }
            }
        }
        // Experts a fill-ahead wrote: hits of the host cache they were copied from (which keeps their
        // eviction priority current), not of the inputs.
        let filled = Set(toFill.map(\.expert))
        let aheadHits = routing.experts.filter { ahead.contains($0) && !filled.contains($0) }
        counts.filledAhead += aheadHits.count
        counts.inputHits += config.topK - toFill.count - aheadHits.count

        let fillStart = DispatchTime.now().uptimeNanoseconds
        defer { counts.fillSeconds += Double(DispatchTime.now().uptimeNanoseconds - fillStart) / 1e9 }
        do {
            try fillInputs(toFill, layer: layer, touching: aheadHits)
        } catch {
            for item in toFill {
                inputExpert[layer][item.position] = -1
                if slotOrder == .stable { positions.invalidate(layer: layer, slot: item.position) }
            }
            throw error
        }
        let weights = inputs[layer]
        for (rank, weight) in routing.weights.enumerated() {
            weights.routeWeights[position[rank] * weights.routeWeightStride] = Float16(weight)
        }
        return routing
    }

    /// Predicts `layer`'s experts from `hidden` (an earlier layer's expert input) and starts loading
    /// those that fit into the host cache, on a background queue; with fill-ahead, also copies them to
    /// the layer's inputs. Does nothing without prefetch.
    func startPrefetch(layer: Int, hidden: [Float]) {
        guard prefetchEnabled, let loader else { return }
        finishPrefetch()
        if fillAheadEnabled, let running = preparedLayer, inputSet[running] != inputSet[layer] {
            startFillAhead(layer: layer, predicted: predictor.predict(layer: layer, hidden: hidden), loader: loader)
            return
        }
        let resident = setOwner[inputSet[layer]] == layer ? Set(inputExpert[layer]) : []
        let predicted = predictor.predict(layer: layer, hidden: hidden).filter { !resident.contains($0) }
        let loads = loader.planPrefetch(layer: layer, experts: predicted)
        guard !loads.isEmpty else { return }
        let job = PrefetchJob(loader: loader, layer: layer, loads: loads)
        pendingPrefetch = job
        prefetchQueue.async(group: job.group) { job.run() }
    }

    /// Places the `predicted` experts of `layer` at input positions (keeping those already there),
    /// plans the cache loads of the ones not resident, and starts a job that loads them and copies
    /// every placed expert from its cache slot to its position. The caller has checked that the
    /// block running now does not read `layer`'s input set.
    private func startFillAhead(layer: Int, predicted: [Int], loader: ExpertSlotLoader) {
        claimInputs(layer: layer)
        let placements = positions.acquire(layer: layer, experts: predicted)
        let toPlace = predicted.indices.filter { placements[$0].needsLoad }
        guard !toPlace.isEmpty else { return }
        let loads = loader.planPrefetch(layer: layer, experts: toPlace.map { predicted[$0] })
        var copies: [PrefetchJob.Copy] = []
        for index in toPlace {
            let position = placements[index].slot
            // The position's old expert is overwritten (or left stale when the prediction does not fit
            // the cache): no longer at its input either way.
            inputExpert[layer][position] = -1
            if let slot = loader.cache.slot(layer: layer, expert: predicted[index]) {
                copies.append((predicted[index], slot, position))
            } else {
                positions.invalidate(layer: layer, slot: position)
            }
        }
        let job = PrefetchJob(
            loader: loader, layer: layer, loads: loads, copies: copies, buffers: inputs[layer], storePart: storePart)
        pendingPrefetch = job
        prefetchQueue.async(group: job.group) { job.run() }
    }

    /// Waits for a running prefetch and records its fills. A failed prefetch only loses its head start.
    func finishPrefetch() {
        guard let job = pendingPrefetch else { return }
        job.group.wait()
        pendingPrefetch = nil
        job.loader.commit(job.loads, layer: job.layer, failed: job.result.failed)
        guard !job.copies.isEmpty else { return }
        let completed = job.completedCopies
        let placed = Set(completed.map(\.position))
        for copy in completed {
            inputExpert[job.layer][copy.position] = copy.expert
            aheadExperts[job.layer].insert(copy.expert)
        }
        for copy in job.copies where !placed.contains(copy.position) {
            positions.invalidate(layer: job.layer, slot: copy.position)
        }
    }

    /// Makes `layer` the owner of its input set; when another layer wrote the set since, forgets
    /// what `layer` left there.
    private func claimInputs(layer: Int) {
        let set = inputSet[layer]
        guard setOwner[set] != layer else { return }
        forgetInputs(layer: layer)
        setOwner[set] = layer
    }

    private func forgetInputs(layer: Int) {
        aheadExperts[layer] = []
        for position in inputExpert[layer].indices {
            inputExpert[layer][position] = -1
            positions.invalidate(layer: layer, slot: position)
        }
    }

    /// Forgets which experts the input buffers hold, for buffers that were overwritten.
    func invalidateInputs() {
        finishPrefetch()
        for layer in inputExpert.indices { forgetInputs(layer: layer) }
    }

    // MARK: - Filling

    /// Writes each `toFill` expert to its position, from the host cache or the sidecar. The
    /// `touching` experts (already at their positions) are acquired in the host cache too, as hits.
    private func fillInputs(_ toFill: [(expert: Int, position: Int)], layer: Int, touching: [Int] = []) throws {
        if !touching.isEmpty, toFill.isEmpty, let loader {
            _ = try loader.load(layer: layer, experts: touching)
        }
        guard !toFill.isEmpty else { return }
        let buffers = inputs[layer]
        let parts = partNames.count
        if let loader {
            let slots = try loader.load(layer: layer, experts: toFill.map(\.expert) + touching)
            let storePart = self.storePart
            concurrentForEach(toFill.count * parts) { task in
                let item = task / parts
                let part = task % parts
                let source = loader.slot(slots[item], layer: layer, part: storePart[part])
                buffers.parts[part].write(source.baseAddress!, position: toFill[item].position)
            }
        } else {
            counts.misses += toFill.count
            if let failure = decodeDirect(toFill, layer: layer, buffers: buffers) { throw failure }
            directBytesRead += toFill.count * store.recordBytes.reduce(0, +)
        }
        for item in toFill { inputExpert[layer][item.position] = item.expert }
    }

    /// Reads and decodes each expert straight into its input position, in parallel.
    private func decodeDirect(
        _ toFill: [(expert: Int, position: Int)], layer: Int, buffers: ExpertInputBuffers
    ) -> (any Error)? {
        let parts = partNames.count
        let store = self.store
        let fill = self.fill
        let codecs = self.codecs
        let storePart = self.storePart
        let errors = ErrorBox()
        concurrentForEach(toFill.count * parts) { task in
            let item = task / parts
            let part = task % parts
            let destination = buffers.parts[part]
            let index = storePart[part]
            do {
                if destination.rowStride == destination.rowBytes {
                    let start = destination.base + toFill[item].position * destination.positionStride
                    try ExpertSlotLoader.decode(
                        store: store, fill: fill, codec: codecs[index], layer: layer, expert: toFill[item].expert,
                        part: index,
                        into: UnsafeMutableRawBufferPointer(start: start, count: destination.recordBytes))
                } else {
                    let scratch = UnsafeMutableRawBufferPointer.allocate(
                        byteCount: destination.recordBytes, alignment: 64)
                    defer { scratch.deallocate() }
                    try ExpertSlotLoader.decode(
                        store: store, fill: fill, codec: codecs[index], layer: layer, expert: toFill[item].expert,
                        part: index, into: scratch)
                    destination.write(scratch.baseAddress!, position: toFill[item].position)
                }
            } catch {
                errors.record(error)
            }
        }
        return errors.first
    }

    // MARK: - Setup

    /// The codec of each store part: a part whose input holds twice its stored bytes is packed 4-bit
    /// codes, any other must match its input byte for byte.
    private static func codecs(
        store: ExpertStore, config: ExpertSidecarConfig, parts: [String], storePart: [Int],
        inputs: [ExpertInputBuffers]
    ) throws -> [ExpertSlotLoader.Codec] {
        var codecs = [ExpertSlotLoader.Codec](repeating: .copy, count: store.parts.count)
        for (input, name) in parts.enumerated() {
            let index = storePart[input]
            let stored = store.recordBytes[index]
            let wanted = inputs[0].parts[input].recordBytes
            if wanted == 2 * stored, store.dtypes[index] == "U8" || store.dtypes[index] == "I8" {
                codecs[index] = .int4ToInt8(config.resolvedInt4Encoding)
            } else if wanted != stored {
                throw ExpertStore.StoreError.invalid(
                    "layers.*.\(name) holds \(stored) bytes per expert (\(store.dtypes[index]) "
                        + "\(store.shapes[index])); its input takes \(wanted)")
            }
            for (layer, buffers) in inputs.enumerated() where buffers.parts[input].recordBytes != wanted {
                throw ExpertStore.StoreError.invalid(
                    "layer \(layer)'s \(name) input takes \(buffers.parts[input].recordBytes) bytes per expert, "
                        + "layer 0's \(wanted)")
            }
        }
        return codecs
    }

    /// Every layer's selection bias (`experts.json` `selection_bias`, one float32 per expert), or nil.
    static func loadSelectionBias(directory: URL, config: ExpertSidecarConfig) throws -> [[Float]]? {
        guard let part = config.selectionBias else { return nil }
        let store = try config.openStore(directory: directory, parts: [part])
        guard store.dtypes[0] == "F32", store.recordBytes[0] == 4 else {
            throw ExpertStore.StoreError.invalid(
                "layers.*.\(part) must hold one float32 per expert, has \(store.dtypes[0]) \(store.shapes[0])")
        }
        return (0..<config.numLayers).map { layer in
            (0..<config.numExperts).map { expert in
                store.record(layer: layer, expert: expert, part: 0).loadUnaligned(as: Float.self)
            }
        }
    }

    /// Every layer's router as float32 `[num_experts, hidden]`.
    static func loadRouters(directory: URL, config: ExpertSidecarConfig) throws -> [[Float]] {
        let store = try config.openStore(directory: directory, parts: [ExpertSidecarNames.routerPart])
        let count = config.numExperts * config.hidden
        guard store.shapes[0] == [config.numExperts, config.hidden] else {
            throw ExpertStore.StoreError.invalid(
                "layers.*.router has shape \(store.shapes[0]), expected [\(config.numExperts), \(config.hidden)]")
        }
        let hidden = config.hidden
        return try (0..<config.numLayers).map { layer in
            var router = [Float](repeating: 0, count: count)
            for expert in 0..<config.numExperts {
                // One expert's row; rows need not be adjacent in an indexed sidecar.
                let row = store.record(layer: layer, expert: expert, part: 0)
                let start = expert * hidden
                switch store.dtypes[0] {
                case "F32":
                    for i in 0..<hidden { router[start + i] = row.loadUnaligned(fromByteOffset: 4 * i, as: Float.self) }
                case "F16":
                    for i in 0..<hidden {
                        router[start + i] = Float(row.loadUnaligned(fromByteOffset: 2 * i, as: Float16.self))
                    }
                case "BF16":
                    for i in 0..<hidden {
                        let bits = UInt32(row.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self)) << 16
                        router[start + i] = Float(bitPattern: bits)
                    }
                default:
                    throw ExpertStore.StoreError.invalid("unsupported router dtype \(store.dtypes[0])")
                }
            }
            return router
        }
    }
}

/// Runs `body` for `0..<count` on several threads, or inline for a single item. Each call must touch
/// memory no other call touches.
func concurrentForEach(_ count: Int, _ body: (Int) -> Void) {
    if count == 1 {
        body(0)
    } else if count > 1 {
        withoutActuallyEscaping(body) { body in
            nonisolated(unsafe) let body = body
            DispatchQueue.concurrentPerform(iterations: count) { body($0) }
        }
    }
}

/// Keeps the first error thrown by any of several threads.
private final class ErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var error: (any Error)?

    func record(_ error: any Error) {
        lock.lock()
        if self.error == nil { self.error = error }
        lock.unlock()
    }

    var first: (any Error)? {
        lock.lock()
        defer { lock.unlock() }
        return error
    }
}
