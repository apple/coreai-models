// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// Decides which experts of a mixture-of-experts model stay resident, in a fixed number of slots per
/// layer.
///
/// A model whose experts do not all fit in memory keeps `slotsPerLayer` of each layer's experts in
/// slot buffers that the model's graph reads by slot index. Before a layer runs, ``acquire(layer:experts:canEvict:)``
/// maps the layer's selected experts to slots and reports which slots must be filled from storage.
/// Experts acquired together are never evicted by each other. Eviction follows a ``ReplacementPolicy``:
/// least recently used, or a decaying use count.
///
/// ``prefetch(layer:experts:keepingAcquired:canEvict:)`` places experts a later layer is predicted to need. It only takes
/// slots that hold no expert or have the lowest priority, never a slot acquired by the current step of
/// the same layer.
///
/// The cache only does bookkeeping: callers copy the bytes (see ``ExpertStore``). It is not
/// thread-safe; one decode loop owns it.
final class ExpertCache {
    /// Which resident expert a miss evicts.
    enum ReplacementPolicy: Equatable, Sendable {
        /// Evict the expert whose last acquire of its layer is oldest.
        case leastRecentlyUsed
        /// Evict the expert with the lowest decaying use count. Every acquire of a layer multiplies
        /// the counts of that layer's experts by `decay`; an acquired expert then adds 1. An expert
        /// loaded by a miss starts at 1 and one loaded by a prefetch at `prefetchScore`, so an
        /// unconfirmed prediction is the first to go.
        case decayingFrequency(decay: Double = 0.99, prefetchScore: Double = 0.2)
    }

    /// What advances a layer's clock, the time unit of ``ReplacementPolicy/decayingFrequency(decay:prefetchScore:)``
    /// decay and of least-recently-used order.
    enum Clock: Equatable, Sendable {
        /// One tick per ``acquire(layer:experts:canEvict:)`` of the layer.
        case acquire
        /// One tick per expert an acquire places, taken just before that expert is placed, so each
        /// expert of an acquire is a later use than the one before it.
        case expert
    }

    /// What a caller must do to make one expert resident.
    struct Placement: Equatable, Sendable {
        /// The expert's slot in its layer.
        let slot: Int
        /// Whether the slot must be filled from storage (a miss) or already holds the expert.
        let needsLoad: Bool
    }

    /// Counts since the cache was created or ``resetStatistics()`` was called.
    struct Statistics: Equatable, Sendable {
        /// Acquired experts that were already resident.
        var hits = 0
        /// Acquired experts that had to be loaded.
        var misses = 0
        /// Experts loaded by ``prefetch(layer:experts:keepingAcquired:canEvict:)``.
        var prefetchLoads = 0
        /// Hits on an expert that a prefetch loaded and no acquire had used yet.
        var prefetchHits = 0

        /// Fraction of acquired experts that were resident; 0 before any acquire.
        var hitRate: Double {
            let total = hits + misses
            return total == 0 ? 0 : Double(hits) / Double(total)
        }
    }

    let numLayers: Int
    let numExperts: Int
    let slotsPerLayer: Int
    let policy: ReplacementPolicy
    let clock: Clock
    private(set) var statistics = Statistics()

    /// Expert in each slot (`-1` for empty): `slotExpert[layer][slot]`.
    private var slotExpert: [[Int]]
    /// Slot of each resident expert (`-1` if not resident): `expertSlot[layer][expert]`.
    private var expertSlot: [[Int]]
    /// Acquires of each layer so far; the layer's logical time.
    private var step: [UInt64]
    /// The layer step at which each slot's ``score`` was last set.
    private var stamp: [[UInt64]]
    /// The decaying use count of each slot as of its stamp (``ReplacementPolicy/decayingFrequency``).
    private var score: [[Double]]
    /// Slots filled by a prefetch and not yet acquired.
    private var prefetched: [[Bool]]
    /// Slots acquired by the latest ``acquire(layer:experts:canEvict:)`` of each layer.
    private var pinned: [Set<Int>]

    init(
        numLayers: Int, numExperts: Int, slotsPerLayer: Int, policy: ReplacementPolicy = .leastRecentlyUsed,
        clock: Clock = .acquire
    ) {
        precondition(numLayers > 0 && numExperts > 0, "the cache needs at least one layer and one expert")
        precondition(slotsPerLayer > 0 && slotsPerLayer <= numExperts, "slotsPerLayer must be in 1...numExperts")
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.slotsPerLayer = slotsPerLayer
        if case .decayingFrequency(let decay, let prefetchScore) = policy {
            precondition(decay > 0 && decay <= 1, "decay must be in (0, 1]")
            precondition(prefetchScore >= 0, "prefetchScore must not be negative")
        }
        self.policy = policy
        self.clock = clock
        slotExpert = Array(repeating: Array(repeating: -1, count: slotsPerLayer), count: numLayers)
        expertSlot = Array(repeating: Array(repeating: -1, count: numExperts), count: numLayers)
        step = Array(repeating: 0, count: numLayers)
        stamp = Array(repeating: Array(repeating: 0, count: slotsPerLayer), count: numLayers)
        score = Array(repeating: Array(repeating: 0, count: slotsPerLayer), count: numLayers)
        prefetched = Array(repeating: Array(repeating: false, count: slotsPerLayer), count: numLayers)
        pinned = Array(repeating: [], count: numLayers)
    }

    /// The slot holding `expert` in `layer`, or nil if it is not resident.
    func slot(layer: Int, expert: Int) -> Int? {
        let slot = expertSlot[layer][expert]
        return slot < 0 ? nil : slot
    }

    /// Places every expert in `experts` (distinct, at most `slotsPerLayer`) in a slot of `layer`
    /// and pins them until the next acquire of the same layer.
    ///
    /// - Parameter canEvict: Whether a resident expert's slot may be taken now; a caller whose slot
    ///   is still being filled returns false for it, and the next candidate is evicted instead.
    /// - Returns: One placement per expert, in the order given.
    func acquire(layer: Int, experts: [Int], canEvict: (Int) -> Bool = { _ in true }) -> [Placement] {
        precondition(experts.count <= slotsPerLayer, "\(experts.count) experts do not fit in \(slotsPerLayer) slots")
        precondition(Set(experts).count == experts.count, "experts must be distinct")
        if clock == .acquire { step[layer] += 1 }
        pinned[layer] = []
        // Pin the resident experts first so that loading a miss cannot evict one of them.
        for expert in experts {
            if let slot = slot(layer: layer, expert: expert) { pinned[layer].insert(slot) }
        }
        var placements: [Placement] = []
        placements.reserveCapacity(experts.count)
        for expert in experts {
            if clock == .expert { step[layer] += 1 }
            if let slot = slot(layer: layer, expert: expert) {
                statistics.hits += 1
                if prefetched[layer][slot] { statistics.prefetchHits += 1 }
                prefetched[layer][slot] = false
                setPriority(layer: layer, slot: slot, score: priority(layer: layer, slot: slot) + 1)
                placements.append(Placement(slot: slot, needsLoad: false))
            } else {
                statistics.misses += 1
                let slot = place(layer: layer, expert: expert, avoiding: pinned[layer], canEvict: canEvict, score: 1)
                pinned[layer].insert(slot)
                placements.append(Placement(slot: slot, needsLoad: true))
            }
        }
        return placements
    }

    /// Places the experts in `experts` that are not yet resident in `layer`, in order, while a slot
    /// that is neither pinned nor holding another expert of `experts` remains.
    ///
    /// - Parameters:
    ///   - keepingAcquired: Whether the experts of the layer's latest acquire stay. Pass false when
    ///     that acquire's call has finished, so they compete on priority like any other expert.
    ///   - canEvict: As for ``acquire(layer:experts:canEvict:)``.
    /// - Returns: The `(expert, slot)` pairs the caller must fill from storage.
    func prefetch(
        layer: Int, experts: [Int], keepingAcquired: Bool = true, canEvict: (Int) -> Bool = { _ in true }
    ) -> [(expert: Int, slot: Int)] {
        var keep = keepingAcquired ? pinned[layer] : []
        for expert in experts {
            if let slot = slot(layer: layer, expert: expert) { keep.insert(slot) }
        }
        var loads: [(expert: Int, slot: Int)] = []
        for expert in experts where slot(layer: layer, expert: expert) == nil {
            guard keep.count < slotsPerLayer else { break }
            let slot = place(layer: layer, expert: expert, avoiding: keep, canEvict: canEvict, score: prefetchScore)
            keep.insert(slot)
            prefetched[layer][slot] = true
            statistics.prefetchLoads += 1
            loads.append((expert, slot))
        }
        return loads
    }

    func resetStatistics() { statistics = Statistics() }

    /// Empties `slot` of `layer`, for a slot whose fill failed. Its expert is no longer resident.
    func invalidate(layer: Int, slot: Int) {
        let expert = slotExpert[layer][slot]
        if expert >= 0 { expertSlot[layer][expert] = -1 }
        slotExpert[layer][slot] = -1
        prefetched[layer][slot] = false
        pinned[layer].remove(slot)
    }

    /// The score a prefetched expert enters with.
    private var prefetchScore: Double {
        switch policy {
        case .leastRecentlyUsed: return 0
        case .decayingFrequency(_, let prefetchScore): return prefetchScore
        }
    }

    /// The eviction priority of `slot` in `layer` now; the lowest is evicted first.
    private func priority(layer: Int, slot: Int) -> Double {
        switch policy {
        case .leastRecentlyUsed:
            return Double(stamp[layer][slot])
        case .decayingFrequency(let decay, _):
            return score[layer][slot] * pow(decay, Double(step[layer] - stamp[layer][slot]))
        }
    }

    /// Records a use of `slot` in `layer` now, with `score` as its decaying count.
    private func setPriority(layer: Int, slot: Int, score: Double) {
        stamp[layer][slot] = step[layer]
        self.score[layer][slot] = score
    }

    /// Puts `expert` in the empty or lowest-priority slot of `layer` outside `avoiding` (and that
    /// `canEvict` allows), starting it at `score`. Among equal priorities the lowest slot index goes
    /// first.
    private func place(
        layer: Int, expert: Int, avoiding: Set<Int>, canEvict: (Int) -> Bool = { _ in true }, score: Double
    ) -> Int {
        var victim = -1
        var victimPriority = 0.0
        for slot in 0..<slotsPerLayer where !avoiding.contains(slot) {
            if slotExpert[layer][slot] >= 0 && !canEvict(slot) { continue }
            if slotExpert[layer][slot] < 0 {
                victim = slot
                break
            }
            let p = priority(layer: layer, slot: slot)
            if victim < 0 || p < victimPriority {
                victim = slot
                victimPriority = p
            }
        }
        precondition(victim >= 0, "no slot left to place expert \(expert) in layer \(layer)")
        let evicted = slotExpert[layer][victim]
        if evicted >= 0 { expertSlot[layer][evicted] = -1 }
        slotExpert[layer][victim] = expert
        expertSlot[layer][expert] = victim
        setPriority(layer: layer, slot: victim, score: score)
        prefetched[layer][victim] = false
        return victim
    }
}
