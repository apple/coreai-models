// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI

// MARK: - Generation Session State

/// The state store of a Sequential session: an NDArray-backed KV cache plus any hybrid states.
package final class NDArraySessionStore: SessionStateStore {
    /// KV cache — grows dynamically as tokens are processed.
    let kvCache: any SyncStateHandler

    /// Optional persistent fixed-shape states for hybrid models.
    let additionalStates: FixedNDArrayState?

    /// Whether the session carries non-truncatable (recurrent) state.
    /// Fixed by the model/handlers at creation time — never varies per request.
    package let hasNonTruncatableStates: Bool

    /// Ring capacity of an engine-managed sliding-window KV state, nil without one.
    let ringCapacity: Int?

    init(
        kvCache: any SyncStateHandler,
        additionalStates: FixedNDArrayState?,
        hasNonTruncatableStates: Bool,
        ringCapacity: Int?
    ) {
        self.kvCache = kvCache
        self.additionalStates = additionalStates
        self.hasNonTruncatableStates = hasNonTruncatableStates
        self.ringCapacity = ringCapacity
    }

    package func canRewind(from processed: Int, to target: Int, alignment _: Int) -> Bool {
        if hasNonTruncatableStates && target != 0 && target != processed { return false }
        return StateHandlerFactory.ringRewindIsSafe(from: processed, to: target, ringCapacity: ringCapacity)
    }

    package func reset() {
        kvCache.reset()
        additionalStates?.reset()
    }

    package var estimatedBytes: Int { kvCache.estimatedBytes + (additionalStates?.estimatedBytes ?? 0) }
}

/// Single-owner container for the per-request mutable state of an idempotent engine.
///
/// It holds a `SessionCursor` (the processed-token cursor, the prefix-cache history, the in-flight
/// generation token, and the last prefix-hit count) and an `NDArraySessionStore` (the KV cache and
/// any hybrid states), plus the Sequential engine's per-session scratch (logits buffer, input
/// handler). Use a new session for each conversation, or reuse one to keep its prefix.
///
/// Not thread-safe. Only one generation drives a session at a time: starting a generation cancels
/// the previous one on the same session through its own `GenerationTokenBox`. Other sessions are
/// not affected.
///
/// It is deliberately not `Sendable`: it holds non-`Sendable`, NDArray-backed
/// state (`SyncStateHandler` / `FixedNDArrayState`) and is confined to the engine's
/// single isolation domain, so it never crosses a concurrency boundary (region
/// isolation covers the `generate()` async call). If a future scheduler ever drives
/// sessions from another isolation domain, revisit its concurrency story then rather
/// than reaching for `@unchecked` now.
///
/// It is a reference type on purpose: `processedTokenCount` and `history` are mutated
/// by the generation `Iterator` and observed by the engine's `generate()` shim across
/// calls. A value type would give the iterator its own copy and break prefix reuse.
package final class GenerationSessionState: IdempotentSession {
    package let cursor = SessionCursor()
    package let store: NDArraySessionStore

    // Forwarders, so BatchScheduler, SchedulerKV, BatchScheduler+Scorer and the engine compile unchanged.
    var kvCache: any SyncStateHandler { store.kvCache }
    var additionalStates: FixedNDArrayState? { store.additionalStates }
    var hasNonTruncatableStates: Bool { store.hasNonTruncatableStates }
    var processedTokenCount: Int {
        get { cursor.processedTokenCount }
        set { cursor.processedTokenCount = newValue }
    }
    var tokenBox: GenerationTokenBox { cursor.tokenBox }
    var lastPrefixHitCount: Int {
        get { cursor.lastPrefixHitCount }
        set { cursor.lastPrefixHitCount = newValue }
    }
    // NO `history` forwarder: a get/set forwarder copies the token array on every append (O(n) per token).
    // Call sites use `cursor.history` directly.

    /// Reusable logits output for the single-row path, reallocated when the step's token count
    /// changes. `decodeBatch` does not use it.
    var logitsScratch: NDArray?
    /// Token count `logitsScratch` was sized for.
    var logitsScratchBatchSize: Int = 0

    /// This session's own input handler, so sessions never share input buffers.
    var inputHandler: (any SyncInputHandler)?

    /// Unchanged signature (test mocks and BatchScheduler tests call it); `ringCapacity` defaults to nil.
    init(
        kvCache: any SyncStateHandler,
        additionalStates: FixedNDArrayState?,
        hasNonTruncatableStates: Bool,
        ringCapacity: Int? = nil
    ) {
        self.store = NDArraySessionStore(
            kvCache: kvCache, additionalStates: additionalStates,
            hasNonTruncatableStates: hasNonTruncatableStates, ringCapacity: ringCapacity)
    }

    /// Bytes held by this session's KV cache and persistent states at their current capacity.
    var estimatedStateBytes: Int { store.estimatedBytes }

    /// Bytes held by this session's reusable logits buffer; 0 until it is first allocated.
    var estimatedLogitsScratchBytes: Int { logitsScratch.map(estimatedArrayBytes) ?? 0 }
}
