// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import Testing

@testable import CoreAILanguageModels

/// Covers the decisions the engines make around the optional `prefill` entrypoint: whether
/// to chunk, how wide a chunk may be, how a prompt splits, and whether a descriptor may be
/// bound at all. These call the same functions the engines call, so a behaviour change in
/// either engine shows up here.
@Suite("Prefill Graph")
struct PrefillGraphTests {
    // MARK: - Query length clamp

    @Test("Query length is the chunk size when it fits the context")
    func queryLengthUsesChunkSize() {
        #expect(prefillQueryLength(prefillChunkSize: 64, maxContextLength: 4096) == 64)
    }

    @Test("Query length is clamped to the context")
    func queryLengthClampedToContext() {
        // A chunk wider than the context could never be traced, let alone run.
        #expect(prefillQueryLength(prefillChunkSize: 512, maxContextLength: 256) == 256)
    }

    @Test("Query length is at least one token")
    func queryLengthFloorsAtOne() {
        // A zero or negative config must not produce an empty or negative chunk width:
        // prefillChunkSizes would then loop forever or emit nonsense.
        #expect(prefillQueryLength(prefillChunkSize: 0, maxContextLength: 4096) == 1)
        #expect(prefillQueryLength(prefillChunkSize: -8, maxContextLength: 4096) == 1)
        #expect(prefillQueryLength(prefillChunkSize: 64, maxContextLength: 0) == 1)
    }

    // MARK: - Whether to chunk

    @Test("With a prefill graph, prefill chunks at any size")
    func chunksAtAnySizeWithPrefillGraph() {
        // No LM head per chunk, so there is no threshold to clear.
        for count in [1, 2, 17, 4096] {
            #expect(
                shouldChunkPrefill(
                    tokenCount: count, hasPrefillGraph: true, chunkThreshold: 512),
                "expected chunking at \(count) tokens")
        }
    }

    @Test("Without a prefill graph, chunking waits for the threshold")
    func honoursThresholdWithoutPrefillGraph() {
        #expect(
            !shouldChunkPrefill(tokenCount: 512, hasPrefillGraph: false, chunkThreshold: 512),
            "at the threshold, not past it")
        #expect(
            shouldChunkPrefill(tokenCount: 513, hasPrefillGraph: false, chunkThreshold: 512))
    }

    // MARK: - How the prompt splits

    @Test("A prompt shorter than one chunk prefills in a single chunk")
    func singleChunk() {
        // 40 tokens, one held back for `main`, so 39 go through the prefill graph at once.
        #expect(prefillChunkSizes(tokenCount: 40, chunkSize: 64, heldBack: 1) == [39])
    }

    @Test("A long prompt splits into full chunks plus a remainder")
    func multipleChunks() {
        // 400 tokens, 399 to prefill: six 64s and a 15.
        let sizes = prefillChunkSizes(tokenCount: 400, chunkSize: 64, heldBack: 1)
        #expect(sizes == [64, 64, 64, 64, 64, 64, 15])
        #expect(sizes.reduce(0, +) == 399)
    }

    @Test("An exact multiple leaves no remainder chunk")
    func exactMultiple() {
        // 129 tokens, 128 to prefill, so two full chunks and nothing trailing.
        #expect(prefillChunkSizes(tokenCount: 129, chunkSize: 64, heldBack: 1) == [64, 64])
    }

    @Test("The held-back token is always excluded from the plan")
    func heldBackExcluded() {
        // The invariant the engines depend on: chunks cover exactly count - heldBack, so the
        // caller's suffix(1) is never prefilled twice.
        for count in [1, 2, 5, 63, 64, 65, 128, 400] {
            let sizes = prefillChunkSizes(tokenCount: count, chunkSize: 64, heldBack: 1)
            #expect(sizes.reduce(0, +) == count - 1, "at \(count) tokens")
        }
    }

    @Test("A one-token prompt prefills nothing")
    func oneTokenPromptPrefillsNothing() {
        // The single token is the one that has to reach `main` for logits, so there is
        // nothing left for the prefill graph and the loop must not run.
        #expect(prefillChunkSizes(tokenCount: 1, chunkSize: 64, heldBack: 1).isEmpty)
    }

    @Test("An empty prompt prefills nothing")
    func emptyPromptPrefillsNothing() {
        // Callers guard on isEmpty, but underflowing to -1 here would hang the loop.
        #expect(prefillChunkSizes(tokenCount: 0, chunkSize: 64, heldBack: 1).isEmpty)
    }

    @Test("With nothing held back, chunks cover the whole prompt")
    func noneHeldBackCoversEverything() {
        // The no-prefill-graph path: the trailing chunk carries the logits, so every token
        // is chunked and none is held back.
        let sizes = prefillChunkSizes(tokenCount: 400, chunkSize: 64, heldBack: 0)
        #expect(sizes.reduce(0, +) == 400)
        #expect(sizes == [64, 64, 64, 64, 64, 64, 16])
    }

    @Test(
        "With a sliding ring, chunks end at ring boundaries",
        arguments: [
            // A 4096-token chunk (the >=64GB default) against a 2048-slot ring.
            (5000, 4096, 0, [2048, 2048, 903]),
            // Second turn with 3000 tokens cached: the first write starts at slot 952.
            (3001, 2048, 3000, [1096, 1904]),
        ])
    func ringAlignedChunks(plan: (tokens: Int, chunk: Int, start: Int, sizes: [Int])) {
        #expect(
            prefillChunkSizes(
                tokenCount: plan.tokens, chunkSize: plan.chunk, heldBack: 1, startOffset: plan.start,
                ringCapacity: 2048) == plan.sizes)
    }

    @Test("Ring-aligned chunks never cross a ring boundary and cover the prompt")
    func ringAlignedInvariant() {
        for ring in [8, 64, 2048] {
            for start in [0, 1, 7, 100, 2047, 3000] {
                for width in [1, 3, 8, 64, 512, 4096] {
                    let sizes = prefillChunkSizes(
                        tokenCount: 1000, chunkSize: width, heldBack: 1, startOffset: start,
                        ringCapacity: ring)
                    #expect(sizes.reduce(0, +) == 999)
                    var position = start
                    for size in sizes {
                        #expect(size >= 1 && size <= width)
                        #expect(
                            position % ring + size <= ring,
                            "ring=\(ring) start=\(start) width=\(width) crosses at \(position)")
                        position += size
                    }
                }
            }
        }
    }

    @Test("Without a ring, the start offset does not change the plan")
    func startOffsetIgnoredWithoutRing() {
        #expect(
            prefillChunkSizes(tokenCount: 400, chunkSize: 64, heldBack: 1, startOffset: 37)
                == prefillChunkSizes(tokenCount: 400, chunkSize: 64, heldBack: 1))
    }

    @Test("A degenerate chunk size still terminates")
    func degenerateChunkSizeTerminates() {
        // Belt and braces: prefillQueryLength already floors at 1, but a direct caller
        // passing 0 must not spin forever.
        #expect(prefillChunkSizes(tokenCount: 4, chunkSize: 0, heldBack: 1) == [1, 1, 1])
    }

    @Test("Chunks never exceed the query length the graph was traced for")
    func chunksNeverExceedQueryLength() {
        // Running a chunk wider than the traced query length would fail at encode time.
        let width = prefillQueryLength(prefillChunkSize: 64, maxContextLength: 256)
        for count in [1, 65, 200, 257, 1000] {
            for chunk in prefillChunkSizes(tokenCount: count, chunkSize: width, heldBack: 1) {
                #expect(chunk <= width, "chunk \(chunk) exceeds width \(width) at \(count)")
                #expect(chunk >= 1)
            }
        }
    }

    // MARK: - Falling back to `main` when there is no prefill graph

    @Test("Without a prefill graph, nothing is held back")
    func nothingHeldBackWithoutPrefillGraph() {
        // `main` serves prefill itself, so its trailing chunk carries the logits and no
        // token needs reserving.
        #expect(prefillHeldBackTokens(hasPrefillGraph: false) == 0)
    }

    @Test("With a prefill graph, exactly one token is held back")
    func oneHeldBackWithPrefillGraph() {
        #expect(prefillHeldBackTokens(hasPrefillGraph: true) == 1)
    }

    @Test("Without a prefill graph, every token is prefilled on `main`")
    func fallbackPrefillsEverythingOnMain() {
        // The whole point of the fallback: no token is reserved, so the chunks account for
        // the entire prompt and `main` has done all the work when the walk ends.
        let heldBack = prefillHeldBackTokens(hasPrefillGraph: false)
        for count in [1, 2, 63, 64, 65, 400] {
            let sizes = prefillChunkSizes(tokenCount: count, chunkSize: 64, heldBack: heldBack)
            #expect(sizes.reduce(0, +) == count, "at \(count) tokens")
        }
    }

    @Test("Without a prefill graph, a short prompt is one whole-batch chunk")
    func fallbackShortPromptIsOneChunk() {
        // Below the chunk width there is nothing to split, and nothing held back, so the
        // prompt goes through `main` in a single pass.
        let heldBack = prefillHeldBackTokens(hasPrefillGraph: false)
        #expect(prefillChunkSizes(tokenCount: 40, chunkSize: 64, heldBack: heldBack) == [40])
    }

    @Test("Without a prefill graph, the logits buffer starts prompt-sized")
    func fallbackLogitsBufferIsPromptSized() {
        // `main` sees whole chunks in the fallback, so the buffer cannot start at one row.
        #expect(
            prefillLogitsInitialCapacity(hasPrefillGraph: false, averagePromptSize: 256) == 256)
    }

    @Test("With a prefill graph, the logits buffer starts at one token")
    func logitsBufferIsOneTokenWithPrefillGraph() {
        // `main` only ever sees the held-back token, so a prompt-sized buffer would waste
        // hundreds of MB at large vocabularies.
        #expect(prefillLogitsInitialCapacity(hasPrefillGraph: true, averagePromptSize: 256) == 1)
    }

    /// The walk `prefillChunkSizes` replaced in `processChunkedPrompt`, kept as a reference
    /// so the extraction can be held to it.
    private func legacyChunkWalk(tokenCount: Int, chunkSize: Int, floor: Int) -> [Int] {
        var sizes: [Int] = []
        var remaining = tokenCount
        while remaining > floor {
            let chunk = min(chunkSize, remaining - floor)
            sizes.append(chunk)
            remaining -= chunk
        }
        return sizes
    }

    @Test("The plan matches the loop it replaced, with and without a prefill graph")
    func planMatchesLegacyWalk() {
        // Guards the "no behaviour change" claim for both engines across the seams.
        for hasPrefillGraph in [true, false] {
            let heldBack = prefillHeldBackTokens(hasPrefillGraph: hasPrefillGraph)
            for chunkSize in [1, 8, 64, 512] {
                for count in [0, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 400, 1000] {
                    #expect(
                        prefillChunkSizes(
                            tokenCount: count, chunkSize: chunkSize, heldBack: heldBack)
                            == legacyChunkWalk(
                                tokenCount: count, chunkSize: chunkSize, floor: heldBack),
                        "prefillGraph=\(hasPrefillGraph) chunkSize=\(chunkSize) count=\(count)")
                }
            }
        }
    }

    // MARK: - Policy

    private static let gb = 1_000_000_000

    @Test(
        "auto loads the graph only if two copies of the weights fit",
        arguments: [
            // 35 GB of weights against a 53 GB recommendation: two copies do not fit.
            (35 * gb, 53 * gb, false),
            // The same weights against 154 GB.
            (35 * gb, 154 * gb, true),
            // 1.2 GB of weights against 10.7 GB.
            (1_200_000_000, 10_700_000_000, true),
            // On the line: 2 x 45 = 90% of 100 loads; a byte more doesn't.
            (45 * gb, 100 * gb, true),
            (45 * gb + 1, 100 * gb, false),
        ] as [(Int, Int, Bool)])
    func autoPolicy(case: (weights: Int, recommended: Int, load: Bool)) {
        #expect(
            shouldLoadPrefillGraph(
                policy: .auto, weightBytes: `case`.weights, recommendedWorkingSet: `case`.recommended)
                == `case`.load)
    }

    @Test("auto loads the graph when it has nothing to go on")
    func autoLoadsWithoutFigures() {
        #expect(shouldLoadPrefillGraph(policy: .auto, weightBytes: nil, recommendedWorkingSet: 53 * Self.gb))
        #expect(shouldLoadPrefillGraph(policy: .auto, weightBytes: 0, recommendedWorkingSet: 53 * Self.gb))
        #expect(shouldLoadPrefillGraph(policy: .auto, weightBytes: 35 * Self.gb, recommendedWorkingSet: 0))
    }

    @Test("on and off ignore the figures")
    func onAndOffIgnoreFigures() {
        for (weights, recommended) in [(35 * Self.gb, 53 * Self.gb), (Self.gb, 154 * Self.gb)] as [(Int?, Int)] {
            #expect(shouldLoadPrefillGraph(policy: .on, weightBytes: weights, recommendedWorkingSet: recommended))
            #expect(!shouldLoadPrefillGraph(policy: .off, weightBytes: weights, recommendedWorkingSet: recommended))
        }
    }

    @Test("Engine options default to auto")
    func optionsDefaultToAuto() {
        #expect(EngineOptions().prefillGraphPolicy == .auto)
    }

    @Test("Asset size sums the files under a directory, or is a single file's size")
    func recursiveFileSizeSumsFiles() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(
            "PrefillGraphTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let nested = dir.appendingPathComponent("weights", isDirectory: true)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        try Data(count: 100).write(to: dir.appendingPathComponent("main.mlirb"))
        try Data(count: 23).write(to: nested.appendingPathComponent("blob.bin"))
        #expect(dir.recursiveFileSizeInBytes() == 123)
        #expect(dir.appendingPathComponent("main.mlirb").recursiveFileSizeInBytes() == 100)
        #expect(dir.appendingPathComponent("missing").recursiveFileSizeInBytes() == nil)
    }

    @Test("Asset size follows symlinks: a linked asset, linked weight files, a linked directory, once each")
    func recursiveFileSizeFollowsSymlinks() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "PrefillGraphTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: root) }
        // A Hugging Face cache layout: the blobs hold the bytes, the snapshot's asset links to them.
        let blobs = root.appendingPathComponent("blobs", isDirectory: true)
        let asset = root.appendingPathComponent("snapshot/model.aimodel", isDirectory: true)
        let weights = asset.appendingPathComponent("weights", isDirectory: true)
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: weights, withIntermediateDirectories: true)
        try Data(count: 1_000).write(to: asset.appendingPathComponent("main.mlirb"))
        try Data(count: 1_000_000).write(to: blobs.appendingPathComponent("a"))
        try Data(count: 20_000).write(to: blobs.appendingPathComponent("b"))
        try fm.createSymbolicLink(
            at: weights.appendingPathComponent("weight.bin"), withDestinationURL: blobs.appendingPathComponent("a"))
        #expect(asset.recursiveFileSizeInBytes() == 1_001_000)

        // The asset itself reached through a link.
        let linkedAsset = root.appendingPathComponent("linked.aimodel")
        try fm.createSymbolicLink(at: linkedAsset, withDestinationURL: asset)
        #expect(linkedAsset.recursiveFileSizeInBytes() == 1_001_000)

        // A linked directory of weights, and a second link to a blob already counted.
        let more = root.appendingPathComponent("more", isDirectory: true)
        try fm.createDirectory(at: more, withIntermediateDirectories: true)
        try fm.createSymbolicLink(
            at: more.appendingPathComponent("b.bin"), withDestinationURL: blobs.appendingPathComponent("b"))
        try fm.createSymbolicLink(at: asset.appendingPathComponent("more"), withDestinationURL: more)
        try fm.createSymbolicLink(
            at: asset.appendingPathComponent("again.bin"), withDestinationURL: blobs.appendingPathComponent("a"))
        #expect(asset.recursiveFileSizeInBytes() == 1_021_000)
        #expect(linkedAsset.recursiveFileSizeInBytes() == 1_021_000)

        // A link back up the tree is not followed round, and a dangling link counts nothing.
        try fm.createSymbolicLink(at: more.appendingPathComponent("loop"), withDestinationURL: asset)
        try fm.createSymbolicLink(
            at: asset.appendingPathComponent("dangling"), withDestinationURL: root.appendingPathComponent("gone"))
        #expect(asset.recursiveFileSizeInBytes() == 1_021_000)
    }

    // MARK: - Descriptor validation

    private let mainInputs = ["input_ids", "position_ids"]
    private let mainStates = ["keyCache", "valueCache"]

    @Test("A matching descriptor validates")
    func matchingDescriptorValidates() throws {
        try validatePrefillShape(
            prefillInputs: mainInputs,
            prefillStates: mainStates,
            prefillOutputs: [],
            mainInputs: mainInputs,
            mainStates: mainStates,
            mainName: "main")
    }

    @Test("States may be in a different order")
    func stateOrderDoesNotMatter() throws {
        // States are bound by name, so order carries no meaning -- compared as sets.
        try validatePrefillShape(
            prefillInputs: mainInputs,
            prefillStates: ["valueCache", "keyCache"],
            prefillOutputs: [],
            mainInputs: mainInputs,
            mainStates: mainStates,
            mainName: "main")
    }

    @Test("Mismatched inputs are rejected")
    func mismatchedInputsRejected() {
        #expect(throws: InferenceRuntimeError.self) {
            try validatePrefillShape(
                prefillInputs: ["input_ids"],
                prefillStates: mainStates,
                prefillOutputs: [],
                mainInputs: mainInputs,
                mainStates: mainStates,
                mainName: "main")
        }
    }

    @Test("Input order is significant")
    func inputOrderIsSignificant() {
        // Inputs bind positionally, so a reordering is a real mismatch, unlike states.
        #expect(throws: InferenceRuntimeError.self) {
            try validatePrefillShape(
                prefillInputs: ["position_ids", "input_ids"],
                prefillStates: mainStates,
                prefillOutputs: [],
                mainInputs: mainInputs,
                mainStates: mainStates,
                mainName: "main")
        }
    }

    @Test("Mismatched states are rejected")
    func mismatchedStatesRejected() {
        #expect(throws: InferenceRuntimeError.self) {
            try validatePrefillShape(
                prefillInputs: mainInputs,
                prefillStates: ["keyCache"],
                prefillOutputs: [],
                mainInputs: mainInputs,
                mainStates: mainStates,
                mainName: "main")
        }
    }

    @Test("A declared output is rejected")
    func declaredOutputRejected() {
        // The load-bearing one: a `prefill` graph carrying `logits` is an asset exported
        // before the LM head was dropped, and binding it would silently cost the head.
        #expect(throws: InferenceRuntimeError.self) {
            try validatePrefillShape(
                prefillInputs: mainInputs,
                prefillStates: mainStates,
                prefillOutputs: ["logits"],
                mainInputs: mainInputs,
                mainStates: mainStates,
                mainName: "main")
        }
    }

    @Test("The rejection message names the entrypoint and the fix")
    func rejectionMessageIsActionable() {
        // A stale asset is fixed by re-exporting, so the error has to say so.
        do {
            try validatePrefillShape(
                prefillInputs: mainInputs,
                prefillStates: mainStates,
                prefillOutputs: ["logits"],
                mainInputs: mainInputs,
                mainStates: mainStates,
                mainName: "main")
            Issue.record("expected a throw")
        } catch {
            let message = "\(error)"
            #expect(message.contains(prefillGraphFunctionName))
            #expect(message.contains("Re-export"))
        }
    }
}

@Suite("Main Graph Step Sizes")
struct MainGraphStepSizesTests {
    @Test(
        "Chunks while inside the ring, single tokens past it",
        arguments: [
            (5000, 2048, 3000, nil, [2048, 2048, 904]),  // no ring: plain chunk walk
            (1500, 512, 0, 2048, [512, 512, 476]),  // inside the ring
            (2051, 1024, 0, 2048, [1024, 1024, 1, 1, 1]),  // crossing it
            (10, 8, 2044, 2048, [4, 1, 1, 1, 1, 1, 1]),  // mid-ring start
            (4, 512, 3000, 2048, [1, 1, 1, 1]),  // past it
        ] as [(Int, Int, Int, Int?, [Int])])
    func plans(plan: (tokens: Int, chunk: Int, start: Int, ring: Int?, sizes: [Int])) {
        #expect(
            mainGraphStepSizes(
                tokenCount: plan.tokens, chunkSize: plan.chunk, startOffset: plan.start,
                ringCapacity: plan.ring) == plan.sizes)
    }

    @Test("No step evicts or exceeds the chunk, and the steps cover every token")
    func invariant() {
        let ring = 64
        for start in [0, 1, 63, 64, 200] {
            for count in [1, 2, 64, 65, 130] {
                for chunk in [1, 7, 64, 100] {
                    let steps = mainGraphStepSizes(
                        tokenCount: count, chunkSize: chunk, startOffset: start, ringCapacity: ring)
                    #expect(steps.reduce(0, +) == count)
                    var offset = start
                    for q in steps {
                        #expect(q <= chunk)
                        #expect(
                            !StateHandlerFactory.writeFirstStepEvicts(
                                offset: offset, queryLength: q, ringCapacity: ring))
                        offset += q
                    }
                }
            }
        }
    }
}
