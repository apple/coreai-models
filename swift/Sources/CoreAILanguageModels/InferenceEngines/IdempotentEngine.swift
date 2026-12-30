// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

// MARK: - Idempotent Engine

/// The engine-specific state of one session: KV caches, recurrent states, anything the model binds.
package protocol SessionStateStore: AnyObject {
    /// Whether the store holds recurrent state that cannot be rewound partway.
    var hasNonTruncatableStates: Bool { get }
    /// Whether the states, with `processed` positions written, can be rewound to `target`, when the
    /// forward that restarts there runs in batches of `alignment` positions. Ask only when
    /// `target < processed`: an extension is no rewind, yet a hybrid store answers false for it.
    func canRewind(from processed: Int, to target: Int, alignment: Int) -> Bool
    /// Clears every state, as for a restart at position 0.
    func reset()
    /// Bytes held by the states at their current capacity.
    var estimatedBytes: Int { get }
}

/// One conversation's state on an idempotent engine: a cursor plus the engine's state store.
package protocol IdempotentSession: AnyObject {
    associatedtype Store: SessionStateStore
    var cursor: SessionCursor { get }
    var store: Store { get }
}

/// An inference engine that keeps a request's KV cache and history in a
/// caller-owned session (`Session`) instead of on the engine, so one engine
/// can serve independent sessions. Detected with `engine is any IdempotentEngine`
/// (like `ConstrainedGenerationCapable`).
///
/// Example:
///
///     let state = try engine.makeSessionState()
///     let output = try await engine.generate(
///         with: promptTokens, sessionState: state,
///         samplingConfiguration: sampling, inferenceOptions: options)
///     // Continue the same conversation on `state` to reuse its prefix:
///     let next = try await engine.generate(
///         with: followUpTokens, sessionState: state,
///         samplingConfiguration: sampling, inferenceOptions: options)
///     // Or call `makeSessionState()` again for an independent conversation.
///
/// Caveats:
/// - A session is single-owner: only one active generation may drive a given state
///   at a time. Starting a generation cancels the previous one on the same session.
/// - Sessions do not affect each other. The engine-level `lastPrefixHitCount` reports only the
///   session that ran last.
package protocol IdempotentEngine: InferenceEngine {
    /// The engine's session type.
    associatedtype Session: IdempotentSession

    /// Mint a fresh, independent per-request state (fresh states + empty history).
    func makeSessionState() throws -> Session

    /// Generate over the given session: resolve any reusable prefix from the
    /// session cursor's `history`, run the model, and advance the session's cursor and
    /// history as generation proceeds. Returns the output sequence, which yields
    /// each generated token and, when `inferenceOptions` requests it, its logits.
    func generate(
        with input: [TokenId],
        sessionState: Session,
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> OutputSequence
}
