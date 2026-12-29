// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Synchronization

/// Slot buffers for resident experts, filled from an ``ExpertStore`` as an ``ExpertCache`` directs.
///
/// Each expert part has its own contiguous, page-aligned buffer laid out `[layer][slot][record]`, so
/// one layer's slots for a part are one contiguous range that a graph can take as a state or input
/// without a copy. Keeping parts in separate buffers (structure of arrays) rather than interleaving
/// a whole expert's parts keeps every per-layer range contiguous.
///
/// A part can be stored packed and held unpacked: with ``Codec/int4ToInt8(_:)`` a slot holds one
/// signed byte per value of the store's two-values-per-byte record (``slotRecordBytes`` is then twice
/// the store's ``ExpertStore/recordBytes``).
///
/// The misses of one call are filled in parallel, one task per expert and part.
final class ExpertSlotLoader {
    /// How a slot is filled from the store.
    enum Fill: Sendable {
        /// Copy from the store's mapping (``ExpertStore/copy(layer:expert:part:into:)``).
        case mappedCopy
        /// Read into the slot without caching the file (``ExpertStore/read(layer:expert:part:into:)``).
        case uncachedRead
    }

    /// How a part's stored record becomes its slot record.
    enum Codec: Equatable, Sendable {
        /// The slot holds the stored bytes.
        case copy
        /// The store packs two 4-bit values per byte; the slot holds one `Int8` per value.
        case int4ToInt8(ExpertSidecarConfig.Int4Encoding)
    }

    /// One expert to place in a slot of a layer.
    typealias Load = (expert: Int, slot: Int)

    let store: ExpertStore
    let cache: ExpertCache
    let fill: Fill
    /// One codec per part of ``ExpertStore/parts``.
    let codecs: [Codec]
    /// Bytes of one slot's record for each part, indexed like ``ExpertStore/parts``.
    let slotRecordBytes: [Int]
    /// Bytes read from the store so far: the stored size of every expert part filled.
    private(set) var bytesRead = 0
    /// One buffer per part of ``ExpertStore/parts``.
    private let buffers: [UnsafeMutableRawBufferPointer]

    init(
        store: ExpertStore, slotsPerLayer: Int, policy: ExpertCache.ReplacementPolicy = .leastRecentlyUsed,
        fill: Fill = .mappedCopy, codecs: [Codec]? = nil
    ) {
        let codecs = codecs ?? Array(repeating: .copy, count: store.parts.count)
        precondition(codecs.count == store.parts.count, "one codec per part")
        self.store = store
        self.fill = fill
        self.codecs = codecs
        self.slotRecordBytes = zip(store.recordBytes, codecs).map { bytes, codec in
            codec == .copy ? bytes : 2 * bytes
        }
        self.cache = ExpertCache(
            numLayers: store.numLayers, numExperts: store.numExperts, slotsPerLayer: slotsPerLayer, policy: policy)
        // Anonymous mappings: page-aligned, zero-filled, and committed only as slots are filled, so a
        // large cache costs memory as it warms up rather than all at once.
        buffers = slotRecordBytes.map { bytes in
            let size = max(1, store.numLayers * slotsPerLayer * bytes)
            guard let base = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), base != MAP_FAILED
            else { preconditionFailure("cannot map \(size) bytes of expert slots (errno \(errno))") }
            return UnsafeMutableRawBufferPointer(start: base, count: size)
        }
    }

    deinit { for buffer in buffers { munmap(buffer.baseAddress, buffer.count) } }

    /// Bytes of one expert's slots across every part.
    var slotExpertBytes: Int { slotRecordBytes.reduce(0, +) }

    /// Bytes of every slot buffer.
    var totalSlotBytes: Int { buffers.reduce(0) { $0 + $1.count } }

    /// Every slot of `layer` for `part`: `slotsPerLayer * slotRecordBytes[part]` bytes.
    func layerSlots(layer: Int, part: Int) -> UnsafeMutableRawBufferPointer {
        let bytes = cache.slotsPerLayer * slotRecordBytes[part]
        return UnsafeMutableRawBufferPointer(rebasing: buffers[part][(layer * bytes)..<((layer + 1) * bytes)])
    }

    /// One slot of `layer` for `part`.
    func slot(_ slot: Int, layer: Int, part: Int) -> UnsafeMutableRawBufferPointer {
        let bytes = slotRecordBytes[part]
        let layerSlots = layerSlots(layer: layer, part: part)
        return UnsafeMutableRawBufferPointer(rebasing: layerSlots[(slot * bytes)..<((slot + 1) * bytes)])
    }

    /// Makes `experts` resident in `layer`, copying the misses from the store.
    ///
    /// - Returns: The slot of each expert, in the order given; the values a graph reads its experts by.
    func load(layer: Int, experts: [Int]) throws -> [Int] {
        let placements = cache.acquire(layer: layer, experts: experts)
        let misses = placements.indices.filter { placements[$0].needsLoad }.map { (experts[$0], placements[$0].slot) }
        try fillAndCommit(misses, layer: layer)
        return placements.map(\.slot)
    }

    /// Starts reading `experts` of `layer` from storage and fills those that fit into free or
    /// lowest-priority slots. Call it off the critical path, for example while the previous
    /// layer computes. With ``Fill/mappedCopy`` it first asks the system to read the pages ahead.
    func prefetch(layer: Int, experts: [Int]) throws {
        try fillAndCommit(planPrefetch(layer: layer, experts: experts), layer: layer)
    }

    /// The bookkeeping half of ``prefetch(layer:experts:)``: places the experts that fit and returns
    /// the slots to fill, without filling them. Pass the result to ``fill(_:layer:)`` (on any thread)
    /// and then to ``commit(_:layer:failed:)`` before the next acquire of `layer`.
    func planPrefetch(layer: Int, experts: [Int]) -> [Load] {
        if case .mappedCopy = fill {
            for expert in experts where cache.slot(layer: layer, expert: expert) == nil {
                store.prefetch(layer: layer, expert: expert)
            }
        }
        return cache.prefetch(layer: layer, experts: experts)
    }

    /// Fills each `(expert, slot)` of `layer` from the store, in parallel. Touches only those slots'
    /// bytes, not the cache, so it may run on another thread while the owner of the cache waits.
    ///
    /// - Returns: The loads that failed, with the first error.
    func fill(_ loads: [Load], layer: Int) -> (failed: [Load], error: (any Error)?) {
        let parts = store.parts.count
        guard !loads.isEmpty else { return ([], nil) }
        let failures = Mutex<(indices: Set<Int>, error: (any Error)?)>(([], nil))
        let work = { (task: Int) in
            let index = task / parts
            let part = task % parts
            do {
                try self.copyPart(part, slot: loads[index].slot, layer: layer, expert: loads[index].expert)
            } catch {
                failures.withLock { state in
                    state.indices.insert(index)
                    if state.error == nil { state.error = error }
                }
            }
        }
        concurrentForEach(loads.count * parts, work)
        let (indices, error) = failures.withLock { state in (state.indices, state.error) }
        return (indices.sorted().map { loads[$0] }, error)
    }

    /// Records the fills of `loads` in `layer`: counts their bytes and empties the slots of the
    /// `failed` ones, so a slot without its expert's bytes is never reported as resident.
    func commit(_ loads: [Load], layer: Int, failed: [Load]) {
        bytesRead += (loads.count - failed.count) * store.recordBytes.reduce(0, +)
        for load in failed { cache.invalidate(layer: layer, slot: load.slot) }
    }

    /// Copies `slot` of `layer` for `part` into `destination` (``slotRecordBytes`` bytes).
    func copySlot(_ slot: Int, layer: Int, part: Int, into destination: UnsafeMutableRawPointer) {
        let source = self.slot(slot, layer: layer, part: part)
        destination.copyMemory(from: source.baseAddress!, byteCount: source.count)
    }

    func resetStatistics() {
        cache.resetStatistics()
        bytesRead = 0
    }

    private func fillAndCommit(_ loads: [Load], layer: Int) throws {
        let (failed, error) = fill(loads, layer: layer)
        commit(loads, layer: layer, failed: failed)
        if let error {
            // The loads after a failure may have succeeded, but report the whole call as failed.
            for load in loads { cache.invalidate(layer: layer, slot: load.slot) }
            throw error
        }
    }

    private func copyPart(_ part: Int, slot: Int, layer: Int, expert: Int) throws {
        try Self.decode(
            store: store, fill: fill, codec: codecs[part], layer: layer, expert: expert, part: part,
            into: self.slot(slot, layer: layer, part: part))
    }

    /// Writes `expert`'s record for `part` of `layer`, decoded with `codec`, to `destination`.
    static func decode(
        store: ExpertStore, fill: Fill, codec: Codec, layer: Int, expert: Int, part: Int,
        into destination: UnsafeMutableRawBufferPointer
    ) throws {
        switch (codec, fill) {
        case (.copy, .mappedCopy):
            store.copy(layer: layer, expert: expert, part: part, into: destination)
        case (.copy, .uncachedRead):
            try store.read(layer: layer, expert: expert, part: part, into: destination)
        case (.int4ToInt8(let encoding), .mappedCopy):
            Int4Unpacker.unpack(
                store.record(layer: layer, expert: expert, part: part), into: destination, encoding: encoding)
        case (.int4ToInt8(let encoding), .uncachedRead):
            let packed = UnsafeMutableRawBufferPointer.allocate(
                byteCount: store.recordBytes[part], alignment: Int(getpagesize()))
            defer { packed.deallocate() }
            try store.read(layer: layer, expert: expert, part: part, into: packed)
            Int4Unpacker.unpack(UnsafeRawBufferPointer(packed), into: destination, encoding: encoding)
        }
    }
}
