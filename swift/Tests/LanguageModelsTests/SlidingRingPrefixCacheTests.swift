// Copyright 2027 alexvresearch
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

#if (arch(arm64) || arch(arm64e)) && canImport(CoreAI)
@Suite(.serialized)
struct SlidingRingPrefixCacheTests {
    private func prefix(_ count: Int) -> [Int32] {
        (0..<count).map { index -> Int32 in
            Int32(4 + (index * 31 + index / 7) % 900)
        }
    }

    private func makeEngine(
        bundle: LanguageModelBundle, budget: Int, directory: URL? = nil
    ) async throws -> CoreAIPipelinedEngine {
        let engine = try await EngineFactory.createEngine(
            bundle: bundle,
            options: EngineOptions(
                variant: "coreai-pipelined", prefillChunkSize: 256, prefillChunkThreshold: 1,
                tensorData: bundle.tensorData, prefixCacheBytes: budget,
                prefixCacheDiskBytes: directory == nil ? 0 : budget, prefixCacheDirectory: directory))
        return try #require(engine as? CoreAIPipelinedEngine)
    }

    private func run(_ engine: CoreAIPipelinedEngine, _ input: [Int32]) async throws -> [Int32] {
        var tokens = [Int32]()
        let stream = try await engine.generate(
            with: input, samplingConfiguration: .greedy,
            inferenceOptions: InferenceOptions(maxTokens: 8))
        for try await output in stream { tokens.append(output.tokenId) }
        for _ in 0..<250 where engine.isBusy { try await Task.sleep(for: .milliseconds(20)) }
        try #require(!engine.isBusy)
        try #require(tokens.count == 8)
        return tokens
    }

    @Test(
        .enabled(if: ProcessInfo.processInfo.environment["COREAI_TEST_RING_BUNDLE"] != nil),
        arguments: [300, 1077, 2101])
    func ringReplay(shared: Int) async throws {
        let env = ProcessInfo.processInfo.environment
        let bundle = try LanguageModelBundle(from: try #require(env["COREAI_TEST_RING_BUNDLE"]))
        let cached = try await makeEngine(bundle: bundle, budget: 1 << 30)
        let ring = cached.engine.slidingRingCapacity
        let capacity = try #require(ring)
        #expect(capacity == 512)
        let prefix = prefix(shared)
        let first = prefix + [950, 951, 952, 953]
        let second = prefix + [911, 912, 913, 914]
        #expect(cached.prefixCacheEnabled)
        let a = try await run(cached, first)
        try await cached.reset(to: 0)
        let b = try await run(cached, second)
        let hit = cached.lastPrefixHitCount
        try await cached.reset(to: 0)
        let again = try await run(cached, first)
        let cold = try await makeEngine(bundle: bundle, budget: 0)
        let reference = try await run(cold, second)
        #expect(b == reference)
        #expect(a == again)
        let expectedHit = shared / PrefixSnapshotPlan.gridTokens * PrefixSnapshotPlan.gridTokens
        #expect(hit == expectedHit)
        #expect(cached.lastPrefixHitCount == expectedHit)
        try await cached.cancel()
        try await cold.cancel()
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["COREAI_TEST_RING_BUNDLE"] != nil))
    func diskReplay() async throws {
        let bundle = try LanguageModelBundle(
            from: try #require(ProcessInfo.processInfo.environment["COREAI_TEST_RING_BUNDLE"]))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let prefix = prefix(1077)
        let first = prefix + [950, 951, 952, 953]
        let second = prefix + [911, 912, 913, 914]
        do {
            let writer = try await makeEngine(bundle: bundle, budget: 1 << 30, directory: directory)
            try #require(writer.prefixStore != nil)
            _ = try await run(writer, first)
            try await writer.reset(to: 0)
            writer.prefixStore?.flush()
        }
        let reader = try await makeEngine(bundle: bundle, budget: 1 << 30, directory: directory)
        try #require(reader.prefixStore != nil)
        let cached = try await run(reader, second)
        let cold = try await makeEngine(bundle: bundle, budget: 0)
        let reference = try await run(cold, second)
        #expect(reader.lastPrefixHitCount == 1024)
        #expect(cached == reference)
        try await reader.cancel()
        try await cold.cancel()
    }
}
#endif
