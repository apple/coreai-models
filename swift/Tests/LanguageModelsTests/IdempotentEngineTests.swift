// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

// MARK: - Fixtures

/// Builds a `GenerationSessionState` backed by the in-module `MockStateHandler`
/// (defined in `StateHandlerTests.swift`), so state round-trip and prefix-cache
/// behavior can be exercised without a compiled model asset.
private func makeSessionState(
    hasNonTruncatableStates: Bool = false, ringCapacity: Int? = nil
) -> GenerationSessionState {
    let kv = MockStateHandler(names: ["key_cache", "value_cache"], shape: [1, 8, 16, 32])
    return GenerationSessionState(
        kvCache: kv,
        additionalStates: nil,
        hasNonTruncatableStates: hasNonTruncatableStates,
        ringCapacity: ringCapacity
    )
}

// MARK: - Session State Round-Trip (model-free)

@Suite("GenerationSessionState round-trip")
struct GenerationSessionStateTests {
    @Test("two sessions are independent and do not alias")
    func sessionsDoNotAlias() {
        // Distinct sessions must carry their own cursor + history. Mutating one
        // leaves the other untouched, so one engine can serve them sequentially.
        let first = makeSessionState()
        let second = makeSessionState()

        first.processedTokenCount = 5
        first.cursor.history.append(contentsOf: [1, 2, 3, 4, 5][...])

        #expect(first !== second)
        #expect(first.cursor !== second.cursor)
        #expect(second.processedTokenCount == 0)
        #expect(second.cursor.history.count == 0)
        #expect(second.cursor.history.tokens.isEmpty)
    }

    @Test("the NDArray store refuses partial rewinds of recurrent state and into an overwritten ring")
    func storeRefusesUnsafeRewinds() {
        // (hybrid, ringCapacity, processed, target) -> expected
        let rows: [(Bool, Int?, Int, Int, Bool)] = [
            (false, nil, 10, 3, true),
            (true, nil, 10, 3, false),
            (true, nil, 10, 0, true),
            (true, nil, 10, 10, false),
            (false, 2048, 2600, 2100, false),
            (false, 2048, 2000, 1500, true),
            (false, 2048, 3000, 2999, true),
        ]
        for (hybrid, ring, processed, target, expected) in rows {
            let session = makeSessionState(hasNonTruncatableStates: hybrid, ringCapacity: ring)
            #expect(
                session.store.canRewind(from: processed, to: target, alignment: 1) == expected,
                "hybrid=\(hybrid) ring=\(String(describing: ring)) processed=\(processed) target=\(target)")
        }
    }
}

// MARK: - Single-Active-Generation Contract (model-free)

/// A `GenerationSessionState` is single-owner: only one active generation may drive
/// it at a time. The shim enforces this with a `GenerationTokenBox`, cancelling any
/// prior token before installing a new one (see generate(with:sessionState:)).
/// This checks the box only; the engine path needs a compiled model.
@Suite("Single-active-generation contract")
struct SingleActiveGenerationTests {
    @Test("the token box cancels the token it replaces")
    func tokenBoxCancelsReplaced() {
        // The steps generate(with:sessionState:) takes: cancelActive() then install(newToken).
        let box = GenerationTokenBox()
        let first = GenerationToken()
        box.install(first)

        // New generation supersedes.
        box.cancelActive()
        let second = GenerationToken()
        box.install(second)

        #expect(first.isCancelled)
        #expect(!second.isCancelled)
        #expect(box.isBusy)
    }
}

// MARK: - Prefix Reset Plan (model-free)

/// `CoreAISequentialEngine.prefixResetPlan` is the pure decision shared by the text
/// engines' implicit prefix-cache routing. It maps (commonPrefix, history/cursor,
/// input, hybrid?) to a reset target and prefix hit count.
@Suite("Prefix reset plan routing")
struct PrefixResetPlanTests {
    private struct Case {
        let name: String
        let commonPrefix: Int
        let historyCount: Int
        let processedTokenCount: Int
        let inputCount: Int
        let hasNonTruncatableStates: Bool
        let expectedResetTo: Int?
        let expectedHitCount: Int
    }

    @Test("routing maps each branch to its reset target and hit count")
    func routingTable() {
        let cases: [Case] = [
            Case(
                name: "empty history resolves as all-new, no reset",
                commonPrefix: 0, historyCount: 0, processedTokenCount: 0, inputCount: 3,
                hasNonTruncatableStates: false, expectedResetTo: nil, expectedHitCount: 0),
            Case(
                name: "empty history with empty input needs no reset",
                commonPrefix: 0, historyCount: 0, processedTokenCount: 0, inputCount: 0,
                hasNonTruncatableStates: false, expectedResetTo: nil, expectedHitCount: 0),
            Case(
                name: "exact re-submission rewinds one token to reseed",
                commonPrefix: 3, historyCount: 3, processedTokenCount: 3, inputCount: 3,
                hasNonTruncatableStates: false, expectedResetTo: 2, expectedHitCount: 3),
            Case(
                name: "extension beyond history keeps history, no reset",
                commonPrefix: 3, historyCount: 3, processedTokenCount: 3, inputCount: 5,
                hasNonTruncatableStates: false, expectedResetTo: nil, expectedHitCount: 3),
            Case(
                name: "mid-sequence divergence rewinds to common prefix",
                commonPrefix: 2, historyCount: 4, processedTokenCount: 4, inputCount: 4,
                hasNonTruncatableStates: false, expectedResetTo: 2, expectedHitCount: 2),
            Case(
                name: "mid-sequence divergence with longer suffix rewinds to common prefix",
                commonPrefix: 3, historyCount: 5, processedTokenCount: 5, inputCount: 8,
                hasNonTruncatableStates: false, expectedResetTo: 3, expectedHitCount: 3),
            Case(
                name: "first-token divergence triggers a full reset",
                commonPrefix: 0, historyCount: 3, processedTokenCount: 3, inputCount: 3,
                hasNonTruncatableStates: false, expectedResetTo: 0, expectedHitCount: 0),
            Case(
                name: "input shorter than history rewinds one token",
                commonPrefix: 3, historyCount: 5, processedTokenCount: 5, inputCount: 3,
                hasNonTruncatableStates: false, expectedResetTo: 2, expectedHitCount: 3),
            Case(
                name: "unrecorded trailing steps rewind to common prefix on extension",
                commonPrefix: 4, historyCount: 4, processedTokenCount: 5, inputCount: 6,
                hasNonTruncatableStates: false, expectedResetTo: 4, expectedHitCount: 4),
            Case(
                name: "hybrid full-resets on rewind (commonPrefix < history)",
                commonPrefix: 2, historyCount: 4, processedTokenCount: 4, inputCount: 5,
                hasNonTruncatableStates: true, expectedResetTo: 0, expectedHitCount: 0),
            Case(
                name: "hybrid full-resets when processed exceeds history",
                commonPrefix: 4, historyCount: 4, processedTokenCount: 5, inputCount: 6,
                hasNonTruncatableStates: true, expectedResetTo: 0, expectedHitCount: 0),
            Case(
                name: "hybrid full-resets on re-submission (processed >= input)",
                commonPrefix: 3, historyCount: 3, processedTokenCount: 3, inputCount: 3,
                hasNonTruncatableStates: true, expectedResetTo: 0, expectedHitCount: 0),
            Case(
                name: "hybrid pure-extension keeps state, no reset",
                commonPrefix: 3, historyCount: 3, processedTokenCount: 3, inputCount: 5,
                hasNonTruncatableStates: true, expectedResetTo: nil, expectedHitCount: 0),
        ]

        for c in cases {
            let plan = CoreAISequentialEngine.prefixResetPlan(
                commonPrefix: c.commonPrefix,
                historyCount: c.historyCount,
                processedTokenCount: c.processedTokenCount,
                inputCount: c.inputCount,
                hasNonTruncatableStates: c.hasNonTruncatableStates)
            #expect(plan.resetTo == c.expectedResetTo, "\(c.name): resetTo")
            #expect(plan.prefixHitCount == c.expectedHitCount, "\(c.name): prefixHitCount")
        }
    }

    @Test("a rewind into overwritten sliding-ring slots replays from scratch")
    func ringRewind() {
        // Regenerate after a reply: 2,600 processed, the 2,100-token prompt resent, ring of 2,048.
        let wrapped = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 2100, historyCount: 2600, processedTokenCount: 2600, inputCount: 2100,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(wrapped.resetTo == 0)
        #expect(wrapped.prefixHitCount == 0)

        // Divergence into overwritten sliding-ring slots also replays from scratch.
        let wrappedDivergence = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 2100, historyCount: 2600, processedTokenCount: 2600, inputCount: 2250,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(wrappedDivergence.resetTo == 0)
        #expect(wrappedDivergence.prefixHitCount == 0)

        // Before the ring wraps, both shorter-prefix and divergent rewinds are safe.
        let unwrapped = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 1500, historyCount: 2000, processedTokenCount: 2000, inputCount: 1500,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(unwrapped.resetTo == 1499)
        #expect(unwrapped.prefixHitCount == 1500)

        let unwrappedDivergence = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 1500, historyCount: 2000, processedTokenCount: 2000, inputCount: 1650,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(unwrappedDivergence.resetTo == 1500)
        #expect(unwrappedDivergence.prefixHitCount == 1500)

        // Single-token rewind past the ring (reseed or final-token divergence) is safe.
        let reseed = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 3000, historyCount: 3000, processedTokenCount: 3000, inputCount: 3000,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(reseed.resetTo == 2999)
        #expect(reseed.prefixHitCount == 3000)

        let oneTokenDivergence = CoreAISequentialEngine.prefixResetPlan(
            commonPrefix: 2999, historyCount: 3000, processedTokenCount: 3000, inputCount: 3010,
            hasNonTruncatableStates: false, ringCapacity: 2048)
        #expect(oneTokenDivergence.resetTo == 2999)
        #expect(oneTokenDivergence.prefixHitCount == 2999)
    }
}

// MARK: - Pipelined Prefix Resolution (model-free)

@Suite("Pipelined prefix resolution")
struct PipelinedPrefixResolutionTests {
    @Test("re-rendered multi-turn prompt rewinds to shared prefix instead of resetting")
    func multiTurnDivergenceRewinds() {
        var history = TokenHistory()
        // Turn 1: prompt [1, 2, 3], model generated <think> 10 </think> 20, plus final yielded 30.
        // Pipelined decode leaves the final sampled token (30) out of the KV cache.
        history.append(contentsOf: [1, 2, 3, 10, 20, 30][...])
        let processedAfterTurn1 = 5  // [1, 2, 3, 10, 20] in KV cache

        // Turn 2: re-rendered chat template strips <think> 10 </think>, diverging at index 3.
        let turn2Input: [Int32] = [1, 2, 3, 20, 30, 77, 78]
        let resolved = CoreAIPipelinedEngine.resolvePrefix(
            input: turn2Input,
            history: &history,
            processedTokenCount: processedAfterTurn1,
            hasNonTruncatableStates: false)

        #expect(resolved.resetTo == 3)
        #expect(resolved.prefixHitCount == 3)
        #expect(resolved.newTokens == [20, 30, 77, 78])
        #expect(history.tokens == [1, 2, 3])
    }

    @Test("pure extension re-includes the unprocessed trailing pipelined token without resetting")
    func extensionWithPipelinedTrailingToken() {
        var history = TokenHistory()
        history.append(contentsOf: [1, 2, 3, 10, 20, 30][...])
        let processed = 5  // 30 was yielded, not fed back

        let resolved = CoreAIPipelinedEngine.resolvePrefix(
            input: [1, 2, 3, 10, 20, 30, 77, 78],
            history: &history,
            processedTokenCount: processed,
            hasNonTruncatableStates: false)

        #expect(resolved.resetTo == nil)
        #expect(resolved.prefixHitCount == 5)
        #expect(resolved.newTokens == [30, 77, 78])
        #expect(history.tokens == [1, 2, 3, 10, 20])
    }

    @Test("divergence only at the unprocessed trailing token keeps state even on hybrid models")
    func divergenceAtUnprocessedTrailingTokenNeedsNoReset() {
        var history = TokenHistory()
        history.append(contentsOf: [1, 2, 3, 10, 20][...])
        let processed = 4  // 20 was never written to KV or recurrent state

        let resolved = CoreAIPipelinedEngine.resolvePrefix(
            input: [1, 2, 3, 10, 99],
            history: &history,
            processedTokenCount: processed,
            hasNonTruncatableStates: true)

        #expect(resolved.resetTo == nil)
        #expect(resolved.prefixHitCount == 0)
        #expect(resolved.newTokens == [99])
        #expect(history.tokens == [1, 2, 3, 10])
    }

    @Test("hybrid and wrapped-ring divergences fall back to a full reset")
    func unsafeDivergencesFullReset() {
        var hybridHistory = TokenHistory()
        hybridHistory.append(contentsOf: [1, 2, 3, 10, 20][...])
        let hybridResolved = CoreAIPipelinedEngine.resolvePrefix(
            input: [1, 2, 99, 100],
            history: &hybridHistory,
            processedTokenCount: 4,
            hasNonTruncatableStates: true)
        #expect(hybridResolved.resetTo == 0)
        #expect(hybridResolved.prefixHitCount == 0)
        #expect(hybridResolved.newTokens == [1, 2, 99, 100])
        #expect(hybridHistory.tokens.isEmpty)

        var ringHistory = TokenHistory()
        let pastRing = Array(0..<Int32(2601))
        ringHistory.append(contentsOf: pastRing[...])
        let diverged = Array(pastRing.prefix(2100)) + [9999, 10000]
        let ringResolved = CoreAIPipelinedEngine.resolvePrefix(
            input: diverged,
            history: &ringHistory,
            processedTokenCount: 2600,
            hasNonTruncatableStates: false,
            ringCapacity: 2048)
        #expect(ringResolved.resetTo == 0)
        #expect(ringResolved.prefixHitCount == 0)
        #expect(ringResolved.newTokens == diverged)
        #expect(ringHistory.tokens.isEmpty)
    }

    @Test("shorter prefix rewinds one token to reseed sampling")
    func shorterPrefixReseeds() {
        var history = TokenHistory()
        history.append(contentsOf: [1, 2, 3, 10, 20][...])

        let resolved = CoreAIPipelinedEngine.resolvePrefix(
            input: [1, 2, 3],
            history: &history,
            processedTokenCount: 4,
            hasNonTruncatableStates: false)

        #expect(resolved.resetTo == 2)
        #expect(resolved.prefixHitCount == 3)
        #expect(resolved.newTokens == [3])
        #expect(history.tokens == [1, 2])
    }
}

// MARK: - Idempotent Capability Routing (model-free)

/// A minimal `IdempotentEngine` conformer used purely to prove the capability-signal
/// routing (`engine is any IdempotentEngine`) matches the mechanism the codebase uses
/// for `ConstrainedGenerationCapable`.
private final class IdempotentMockEngine: MockEngine, IdempotentEngine, @unchecked Sendable {
    func makeSessionState() throws -> GenerationSessionState {
        GenerationSessionState(
            kvCache: MockStateHandler(names: ["key_cache", "value_cache"], shape: [1, 4]),
            additionalStates: nil,
            hasNonTruncatableStates: false,
            ringCapacity: nil
        )
    }

    func generate(
        with input: [TokenId],
        sessionState: GenerationSessionState,
        samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> MockEngine.GenerationSequence {
        // Capability signal only — delegate to the base mock's streaming path.
        try await generate(
            with: input,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions
        )
    }
}

@Suite("IdempotentEngine capability routing")
struct IdempotentEngineRoutingTests {
    /// Runtime metatype conformance check — mirrors `engine as? any IdempotentEngine`
    /// but on the type, so real engines can be probed without a compiled model.
    private func reportsIdempotent(_ type: Any.Type) -> Bool {
        type is any IdempotentEngine.Type
    }

    @Test("an IdempotentEngine conformer routes as idempotent")
    func conformerReportsCapability() {
        let engine: any InferenceEngine = IdempotentMockEngine()
        #expect(engine is any IdempotentEngine)
        #expect(engine as? any IdempotentEngine != nil)
    }

    @Test("a plain engine does not route as idempotent")
    func plainEngineDoesNotReportCapability() {
        let engine: any InferenceEngine = MockEngine()
        #expect(!(engine is any IdempotentEngine))
        #expect(engine as? any IdempotentEngine == nil)
    }

    @Test("CoreAISequentialEngine (text and vision-language) is the idempotent engine")
    func sequentialEngineIsIdempotent() {
        #expect(reportsIdempotent(CoreAISequentialEngine.self))
    }

    @Test("the other engines do not report the idempotent capability")
    func otherEnginesAreNotIdempotent() {
        #expect(!reportsIdempotent(CoreAIPipelinedEngine.self))
        #expect(!reportsIdempotent(StaticShapeEngine.self))
    }
}

// MARK: - Per-session generation state (model-free)

/// The token box and `lastPrefixHitCount` live on `GenerationSessionState`, so sessions sharing one
/// engine cannot cancel or overwrite each other.
@Suite("Per-session generation state")
struct PerSessionStateTests {
    @Test("each session owns an independent in-flight token box")
    func independentTokenBoxes() {
        let a = makeSessionState()
        let b = makeSessionState()
        let tokenA = GenerationToken()
        a.tokenBox.install(tokenA)
        #expect(a.tokenBox.isBusy)
        #expect(!b.tokenBox.isBusy)  // installing on A must not make B busy
        b.tokenBox.cancelActive()
        #expect(a.tokenBox.isBusy)  // cancelling B must not clear A's token
    }

    @Test("each session tracks its own prefix hit count")
    func independentPrefixHitCount() {
        let a = makeSessionState()
        let b = makeSessionState()
        a.lastPrefixHitCount = 7
        #expect(a.lastPrefixHitCount == 7)
        #expect(b.lastPrefixHitCount == 0)
    }
}

// MARK: - Parity Scaffold (Phase 2 — requires an on-device compiled model)

/// Model-backed parity checks for the idempotent-engine refactor.
///
/// These are deliberately gated: they need a compiled `.aimodel` asset and therefore
/// cannot run in model-free CI. Provide the fixture via environment variables:
///
///   IDEMPOTENT_PARITY_CONFIG — path to the model's config JSON
///   IDEMPOTENT_PARITY_MODEL  — path to the Core AI model
///
/// When either is unset the whole suite is skipped. This is a scaffold:
/// run it on-device to validate that (1) the idempotent path is
/// bit-identical to the pre-refactor engine-owned shim, and (2) a snapshot →
/// restore → continue sequence equals an uninterrupted run.
private enum ParityFixture {
    static let configPath = ProcessInfo.processInfo.environment["IDEMPOTENT_PARITY_CONFIG"]
    static let modelPath = ProcessInfo.processInfo.environment["IDEMPOTENT_PARITY_MODEL"]
    static var isAvailable: Bool { configPath != nil && modelPath != nil }

    /// Deterministic prompt tokens. Kept small and model-agnostic; the parity
    /// assertions compare the engine against itself, so exact token IDs only need
    /// to be in-vocabulary for the fixture model.
    static let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8]
    static let halfTokens = 8
}

/// On-device suites share one Core AI runtime and GPU; they run one test at a time because
/// generating with a sequential and a pipelined engine concurrently in one process deadlocks
/// inside the runtime.
@Suite("On-device engine tests", .serialized, .enabled(if: ParityFixture.isAvailable))
enum OnDeviceEngineTests {}

extension OnDeviceEngineTests {
    /// The idempotent engines the parity suite runs. A new conformer adds a case; the exhaustive switches below
    /// then refuse to compile until it says how to build its engine and what it expects.
    enum EngineKind: String, CaseIterable, CustomTestStringConvertible {
        case sequential

        var testDescription: String { rawValue }

        var hasFixture: Bool {
            switch self {
            case .sequential: ParityFixture.isAvailable
            }
        }

        func makeEngine() async throws -> any IdempotentEngine {
            switch self {
            case .sequential: try await Self.makeSequential()
            }
        }

        /// Builds the sequential engine from the fixture; `makeEngine()` and the reset tests share it.
        fileprivate static func makeSequential() async throws -> CoreAISequentialEngine {
            let configData = try Data(contentsOf: URL(fileURLWithPath: ParityFixture.configPath!))
            let modelURL = URL(fileURLWithPath: ParityFixture.modelPath!)
            let engine = try await EngineFactory.createEngine(
                config: configData,
                modelURL: modelURL,
                options: EngineOptions(variant: "coreai-sequential")
            )
            return try #require(
                engine as? CoreAISequentialEngine,
                "Fixture must resolve to CoreAISequentialEngine")
        }

        /// Kinds whose fixture is set; the parameterized tests run only these.
        static var withFixtures: [EngineKind] { allCases.filter(\.hasFixture) }
    }

    /// Expected prefix hit count after a divergent follow-up that shares `shared` tokens.
    static func expectedDivergenceHitCount(_ kind: EngineKind, recurrent: Bool, shared: Int) -> Int {
        switch kind {
        case .sequential: recurrent ? 0 : shared
        }
    }
}

/// Token IDs of a generation, in order.
private func collectTokens<S: AsyncSequence>(_ sequence: S) async throws -> [Int32]
where S.Element == InferenceOutput {
    var tokens: [Int32] = []
    for try await output in sequence {
        tokens.append(output.tokenId)
    }
    return tokens
}

extension OnDeviceEngineTests {
    @Suite("Idempotent engine parity (Phase 2, on-device)")
    struct IdempotentEngineParityTests {
        /// The sequential engine, for the Sequential-only reset contract.
        private func makeSequentialEngine() async throws -> CoreAISequentialEngine {
            try await EngineKind.makeSequential()
        }

        @Test(
            "the default generate(with:) matches a fresh session, bit-for-bit",
            arguments: EngineKind.withFixtures)
        func sessionMatchesDefault(kind: EngineKind) async throws {
            try await checkSessionMatchesDefault(try await kind.makeEngine())
        }

        @Test(
            "snapshot → restore → continue equals an uninterrupted run",
            arguments: EngineKind.withFixtures)
        func snapshotRestoreContinue(kind: EngineKind) async throws {
            try await checkSnapshotRestoreContinue(try await kind.makeEngine())
        }

        @Test(
            "divergent follow-up matches a fresh session",
            arguments: EngineKind.withFixtures)
        func divergentFollowUpMatchesFresh(kind: EngineKind) async throws {
            try await checkDivergentFollowUp(try await kind.makeEngine(), kind: kind)
        }

        @Test(
            "two sessions on one engine do not interfere",
            arguments: EngineKind.withFixtures)
        func sessionsDoNotInterfere(kind: EngineKind) async throws {
            try await checkSessionsDoNotInterfere(try await kind.makeEngine())
        }

        /// `reset(to:)` contract. Gated with the rest of the parity suite because it
        /// needs a live engine (and therefore a compiled model); it cannot run model-free.
        /// The out-of-range branch is a `precondition` (a trap, not a throw), so it is not
        /// exercised here — only the hybrid partial-reset `throw` and the valid path are.
        @Test("reset(to:) enforces its hybrid partial-reset contract")
        func resetContract() async throws {
            let engine = try await makeSequentialEngine()

            // Advance the session so the cursor is non-zero.
            _ = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    samplingConfiguration: .greedy,
                    inferenceOptions: InferenceOptions(maxTokens: ParityFixture.halfTokens)))
            #expect(engine.processedTokenCount > 0)

            if engine.hasRecurrentState {
                // Hybrid recurrent state cannot be partially rewound.
                await #expect(throws: InferenceRuntimeError.self) {
                    try await engine.reset(to: 1)
                }
                // Full reset is always allowed.
                try await engine.reset(to: 0)
                #expect(engine.processedTokenCount == 0)
            } else {
                // Non-hybrid: partial reset moves the cursor back.
                try await engine.reset(to: 1)
                #expect(engine.processedTokenCount == 1)
                try await engine.reset(to: 0)
                #expect(engine.processedTokenCount == 0)
            }
        }

        private func checkSessionMatchesDefault<E: IdempotentEngine>(_ engine: E) async throws {
            let options = InferenceOptions(maxTokens: ParityFixture.halfTokens)

            // Default path: the engine-owned session behind the plain `generate(with:)` shim.
            let defaultTokens = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    samplingConfiguration: .greedy,
                    inferenceOptions: options))

            // Explicit path over a caller-owned, freshly minted session.
            let session = try engine.makeSessionState()
            let sessionTokens = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    sessionState: session,
                    samplingConfiguration: .greedy,
                    inferenceOptions: options))

            #expect(sessionTokens == defaultTokens)
            #expect(!sessionTokens.isEmpty)
        }

        private func checkSnapshotRestoreContinue<E: IdempotentEngine>(_ engine: E) async throws {
            let n = ParityFixture.halfTokens

            // Uninterrupted reference: one session generates 2N tokens straight through.
            let referenceSession = try engine.makeSessionState()
            let reference = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    sessionState: referenceSession,
                    samplingConfiguration: .greedy,
                    inferenceOptions: InferenceOptions(maxTokens: 2 * n)))
            #expect(reference.count == 2 * n)

            // Interrupted: generate the first N, then "restore" by replaying the exact
            // prefix (prompt + firstHalf) against the same session — implicit prefix
            // caching rewinds the KV to the checkpoint — and continue for N more.
            let session = try engine.makeSessionState()
            let firstHalf = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    sessionState: session,
                    samplingConfiguration: .greedy,
                    inferenceOptions: InferenceOptions(maxTokens: n)))
            #expect(firstHalf == Array(reference.prefix(n)))

            let continuationInput = ParityFixture.prompt + firstHalf
            let secondHalf = try await collectTokens(
                engine.generate(
                    with: continuationInput,
                    sessionState: session,
                    samplingConfiguration: .greedy,
                    inferenceOptions: InferenceOptions(maxTokens: n)))

            // Prefix reuse must have kicked in on the continue (at least the prompt).
            // A recurrent (hybrid) session keeps its state on a pure extension and reports 0 hits.
            if session.store.hasNonTruncatableStates {
                #expect(session.cursor.lastPrefixHitCount == 0)
                #expect(engine.lastPrefixHitCount == 0)
            } else {
                #expect(session.cursor.lastPrefixHitCount >= ParityFixture.prompt.count)
                #expect(engine.lastPrefixHitCount >= ParityFixture.prompt.count)
            }

            #expect(firstHalf + secondHalf == reference)
        }

        private func checkDivergentFollowUp<E: IdempotentEngine>(_ engine: E, kind: EngineKind) async throws {
            let options = InferenceOptions(maxTokens: ParityFixture.halfTokens)

            // Warm a session on `prompt` + `halfTokens` generated tokens.
            let reusedSession = try engine.makeSessionState()
            _ = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt,
                    sessionState: reusedSession,
                    samplingConfiguration: .greedy,
                    inferenceOptions: options))

            // Divergent follow-up shares the first half of `prompt`, then takes a different suffix
            // drawn from the same in-vocabulary token set.
            let sharedCount = ParityFixture.prompt.count / 2
            let divergentPrompt = Array(ParityFixture.prompt.prefix(sharedCount)) + [8, 7, 6, 5]

            let reusedTokens = try await collectTokens(
                engine.generate(
                    with: divergentPrompt,
                    sessionState: reusedSession,
                    samplingConfiguration: .greedy,
                    inferenceOptions: options))

            let expectedHitCount = OnDeviceEngineTests.expectedDivergenceHitCount(
                kind, recurrent: reusedSession.store.hasNonTruncatableStates, shared: sharedCount)
            #expect(reusedSession.cursor.lastPrefixHitCount == expectedHitCount)
            #expect(engine.lastPrefixHitCount == expectedHitCount)

            // Compare against a freshly minted session with no cached history.
            let freshSession = try engine.makeSessionState()
            let freshTokens = try await collectTokens(
                engine.generate(
                    with: divergentPrompt,
                    sessionState: freshSession,
                    samplingConfiguration: .greedy,
                    inferenceOptions: options))

            #expect(reusedTokens == freshTokens)
        }

        private func checkSessionsDoNotInterfere<E: IdempotentEngine>(_ engine: E) async throws {
            let n = ParityFixture.halfTokens
            let options = InferenceOptions(maxTokens: n)
            let otherPrompt: [Int32] = [8, 7, 6, 5, 4, 3, 2, 1]

            // Session A takes turn one, session B runs in between, then A takes turn two.
            let a = try engine.makeSessionState()
            let aTurnOne = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt, sessionState: a,
                    samplingConfiguration: .greedy, inferenceOptions: options))

            let b = try engine.makeSessionState()
            _ = try await collectTokens(
                engine.generate(
                    with: otherPrompt, sessionState: b,
                    samplingConfiguration: .greedy, inferenceOptions: options))

            let aTurnTwo = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt + aTurnOne, sessionState: a,
                    samplingConfiguration: .greedy, inferenceOptions: options))
            // A recurrent session reports 0 hits on a pure extension, so its count cannot show
            // shared history; the output checks below cover that.
            if a.store.hasNonTruncatableStates {
                #expect(a.cursor.lastPrefixHitCount == 0)
            } else {
                #expect(a.cursor.lastPrefixHitCount >= ParityFixture.prompt.count)
            }

            // Reference: one fresh session runs A's two turns with nothing in between.
            let reference = try engine.makeSessionState()
            let referenceTurnOne = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt, sessionState: reference,
                    samplingConfiguration: .greedy, inferenceOptions: options))
            let referenceTurnTwo = try await collectTokens(
                engine.generate(
                    with: ParityFixture.prompt + referenceTurnOne, sessionState: reference,
                    samplingConfiguration: .greedy, inferenceOptions: options))

            #expect(aTurnOne == referenceTurnOne)
            #expect(aTurnTwo == referenceTurnTwo)
        }
    }
}

// MARK: - Pipelined Engine Divergence (on-device)

/// On-device coverage for the pipelined engine's divergence rewind. A divergent follow-up on a
/// reused engine rewinds to the shared prefix (rather than resetting) and must still produce the
/// same tokens as a fresh engine. Rewinding resets `step`, which selects the pipeline's rotating
/// cache-position, logits and output buffers (`step % pipelineDepth`), so the shared-prefix length
/// is swept to land the rewind on every rotation phase. Uses the same fixture as the parity suite.
extension OnDeviceEngineTests {
    @Suite("Pipelined engine divergence (on-device)")
    struct PipelinedEngineDivergenceTests {
        private func makePipelinedEngine() async throws -> CoreAIPipelinedEngine {
            let configData = try Data(contentsOf: URL(fileURLWithPath: ParityFixture.configPath!))
            let modelURL = URL(fileURLWithPath: ParityFixture.modelPath!)
            let engine = try await EngineFactory.createEngine(
                config: configData,
                modelURL: modelURL,
                options: EngineOptions(variant: "coreai-pipelined")
            )
            return try #require(
                engine as? CoreAIPipelinedEngine,
                "Fixture must resolve to CoreAIPipelinedEngine")
        }

        private func collect(_ sequence: CoreAIPipelinedEngine.GenerationSequence) async throws -> [Int32] {
            var tokens: [Int32] = []
            for try await output in sequence {
                tokens.append(output.tokenId)
            }
            return tokens
        }

        @Test(
            "divergent follow-up rewinds to the shared prefix and matches a fresh engine",
            arguments: 1..<ParityFixture.prompt.count)
        func divergentFollowUpMatchesFreshEngine(sharedCount: Int) async throws {
            let options = InferenceOptions(maxTokens: ParityFixture.halfTokens)

            // Warm the engine on `prompt` + `halfTokens` generated tokens.
            let reused = try await makePipelinedEngine()
            _ = try await collect(
                reused.generate(
                    with: ParityFixture.prompt, samplingConfiguration: .greedy,
                    inferenceOptions: options))

            // Diverge right after `sharedCount` tokens: 9+ never occurs in `prompt`.
            let divergentPrompt = Array(ParityFixture.prompt.prefix(sharedCount)) + [9, 10, 11, 12]
            let reusedTokens = try await collect(
                reused.generate(
                    with: divergentPrompt, samplingConfiguration: .greedy,
                    inferenceOptions: options))

            // Hybrid models cannot rewind recurrent state, so they still replay from scratch.
            let expectedHitCount = reused.hasRecurrentState ? 0 : sharedCount
            #expect(reused.lastPrefixHitCount == expectedHitCount)

            let fresh = try await makePipelinedEngine()
            let freshTokens = try await collect(
                fresh.generate(
                    with: divergentPrompt, samplingConfiguration: .greedy,
                    inferenceOptions: options))

            #expect(reusedTokens == freshTokens)
        }
    }
}

// MARK: - Pipelined Engine Cancellation (on-device)

/// On-device coverage for cancelling pipelined generation. The gate's `acquire()`
/// throws `CancellationError` into `runCompletion`; a step cancelled at the gate wrote
/// no KV and must not be counted as cached, and the end-of-generation sentinel must
/// still drain before the error propagates so `cancel()` returns only once submitted
/// GPU steps have finished. Uses the same fixture as the parity suite.
extension OnDeviceEngineTests {
    @Suite("Pipelined engine cancellation (on-device)")
    struct PipelinedEngineCancellationTests {
        private func makePipelinedEngine() async throws -> CoreAIPipelinedEngine {
            let configData = try Data(contentsOf: URL(fileURLWithPath: ParityFixture.configPath!))
            let modelURL = URL(fileURLWithPath: ParityFixture.modelPath!)
            let engine = try await EngineFactory.createEngine(
                config: configData,
                modelURL: modelURL,
                options: EngineOptions(variant: "coreai-pipelined")
            )
            return try #require(
                engine as? CoreAIPipelinedEngine,
                "Fixture must resolve to CoreAIPipelinedEngine")
        }

        private func collect(_ sequence: CoreAIPipelinedEngine.GenerationSequence) async throws -> [Int32] {
            var tokens: [Int32] = []
            for try await output in sequence {
                tokens.append(output.tokenId)
            }
            return tokens
        }

        /// Hold every gate slot so the generation's next step parks as a waiter,
        /// deterministically, instead of racing the generation task.
        private func holdGateSlots(_ engine: CoreAIPipelinedEngine) async throws {
            for _ in 0..<engine.engine.inFlightGate._capacityForTesting {
                try await engine.engine.inFlightGate.acquire()
            }
        }

        private func releaseGateSlots(_ engine: CoreAIPipelinedEngine) {
            for _ in 0..<engine.engine.inFlightGate._capacityForTesting {
                engine.engine.inFlightGate.release()
            }
        }

        private func waitForGateWaiter(_ engine: CoreAIPipelinedEngine) async throws {
            for _ in 0..<10_000 {
                if engine.engine.inFlightGate._waitersForTesting == 1 { return }
                try await Task.sleep(for: .milliseconds(1))
            }
            Issue.record("generation never parked at the gate")
        }

        @Test("gate-cancelled step does not count the unwritten prompt as cached")
        func gateCancelDoesNotCountPrompt() async throws {
            let engine = try await makePipelinedEngine()
            let options = InferenceOptions(maxTokens: ParityFixture.halfTokens)

            // Hold all gate slots: prefill runs, then the final prefill step
            // parks at the gate as a waiter. Cancelling there is the
            // parked-waiter path, with no race against the generation task.
            try await holdGateSlots(engine)
            let sequence = try await engine.generate(
                with: ParityFixture.prompt, samplingConfiguration: .greedy,
                inferenceOptions: InferenceOptions(maxTokens: 512))
            try await waitForGateWaiter(engine)

            // Legitimately encoded prefill chunks may count; the parked final
            // step may not. Its count must not move across the cancel.
            let countWhileParked = engine.processedTokenCount
            #expect(countWhileParked < ParityFixture.prompt.count)

            try await engine.cancel()
            releaseGateSlots(engine)
            _ = try await collect(sequence)

            #expect(engine.processedTokenCount == countWhileParked)

            // Re-sending the same prompt replays the unwritten tail instead of
            // reusing it as cached KV: greedy output matches a fresh engine.
            let reusedTokens = try await collect(
                engine.generate(
                    with: ParityFixture.prompt, samplingConfiguration: .greedy,
                    inferenceOptions: options))

            let fresh = try await makePipelinedEngine()
            let freshTokens = try await collect(
                fresh.generate(
                    with: ParityFixture.prompt, samplingConfiguration: .greedy,
                    inferenceOptions: options))

            #expect(reusedTokens == freshTokens)
            #expect(!reusedTokens.isEmpty)
        }

        @Test("GPU error recorded before a gate cancel outranks the cancellation")
        func gpuErrorOutranksGateCancel() async throws {
            let engine = try await makePipelinedEngine()

            try await holdGateSlots(engine)
            let sequence = try await engine.generate(
                with: ParityFixture.prompt, samplingConfiguration: .greedy,
                inferenceOptions: InferenceOptions(maxTokens: 512))
            try await waitForGateWaiter(engine)

            // A step already submitted failed on the GPU. Cancelling must not
            // swallow that error and keep the failed step's KV for reuse:
            // the recorded error propagates and generate() resets.
            let recorded = NSError(domain: "GPUErrorRecordingTests", code: 1)
            engine.engine.gpuErrors.record(recorded)
            try await engine.cancel()
            releaseGateSlots(engine)

            await #expect(throws: recorded) {
                _ = try await collect(sequence)
            }
            #expect(engine.processedTokenCount == 0)
        }

        @Test("cancel during decode drains the sentinel before returning")
        func cancelDuringDecodeDrainsSentinel() async throws {
            let engine = try await makePipelinedEngine()

            let sequence = try await engine.generate(
                with: ParityFixture.prompt, samplingConfiguration: .greedy,
                inferenceOptions: InferenceOptions(maxTokens: 512))

            // Read the first token so decode steps are submitted and in flight,
            // then cancel mid-generation.
            var iterator = sequence.makeAsyncIterator()
            let first = try await iterator.next()
            #expect(first != nil)

            try await engine.cancel()

            // Only the sentinel drain sets penaltyStateIdle on this path, so
            // true here proves runCompletion drained before rethrowing — and
            // cancel() returned only after submitted steps finished.
            #expect(engine.engine.penaltyStateIdle == true)
            #expect(engine.engine.inFlightGate._inFlightForTesting == 0)
        }
    }
}
