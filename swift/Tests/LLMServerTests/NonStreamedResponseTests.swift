// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import Synchronization
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

/// A shared count.
final class Counter: Sendable {
    private let count = Atomic<Int>(0)
    func add() { count.add(1, ordering: .relaxed) }
    var value: Int { count.load(ordering: .relaxed) }
}

/// An engine that generates token 65 forever, a few milliseconds apart, and counts the tokens it hands out.
final class EndlessEngine: InferenceEngine, @unchecked Sendable {
    struct Config: Codable, InferenceConfiguration {
        var maxContextLength: Int
    }

    struct Tokens: InferenceOutputSequence {
        typealias Element = InferenceOutput
        typealias Failure = any Error
        let produced: Counter

        var stopReason: StopReason? { nil }
        func setStopReason(_ reason: StopReason) {}

        struct Iterator: AsyncIteratorProtocol {
            let produced: Counter
            mutating func next() async throws -> InferenceOutput? {
                try await Task.sleep(for: .milliseconds(2))
                produced.add()
                return InferenceOutput(tokenId: 65)
            }
        }
        func makeAsyncIterator() -> Iterator { Iterator(produced: produced) }
    }

    let config = Config(maxContextLength: 1 << 20)
    let produced = Counter()

    func generate(
        with input: [TokenId], samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions
    ) async throws -> Tokens { Tokens(produced: produced) }

    func reset(to tokenIndex: Int) async throws {}
}

@Suite("A non-streamed request whose client hangs up")
struct NonStreamedResponseTests {
    @Test("A task that finishes in time returns its value; a slower one keeps running")
    func graceRace() async throws {
        let quick = Task { () throws -> Int in 7 }
        #expect(try await value(of: quick, within: .seconds(1)) == 7)

        let slow = Task {
            try await Task.sleep(for: .milliseconds(300))
            return 8
        }
        #expect(try await value(of: slow, within: .milliseconds(20)) == nil)
        #expect(!slow.isCancelled)
        #expect(try await slow.value == 8)
    }

    @Test("Heartbeats run while the task works, and the task's value comes back")
    func heartbeatsUntilDone() async throws {
        let task = Task {
            try await Task.sleep(for: .milliseconds(250))
            return "done"
        }
        let beats = Counter()
        let result = try await value(of: task, heartbeatEvery: .milliseconds(50)) {
            beats.add()
        }
        #expect(result == "done")
        #expect(beats.value >= 3)
    }

    @Test("A failed heartbeat cancels the task and waits for it to stop")
    func failedHeartbeatCancels() async throws {
        let ticks = Counter()
        let task = Task { () throws -> Int in
            while true {
                try await Task.sleep(for: .milliseconds(5))
                ticks.add()
            }
        }
        await #expect(throws: ClientDisconnected.self) {
            try await value(of: task, heartbeatEvery: .milliseconds(30)) { throw CancellationError() }
        }
        #expect(task.isCancelled)
        let stopped = ticks.value
        try await Task.sleep(for: .milliseconds(60))
        #expect(ticks.value == stopped)
    }

    @Test("Cancelling a non-streamed chat generation stops the engine")
    func cancelStopsGeneration() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 1_000_000, defaultTemperature: 0, defaultTopP: nil,
            defaultTopK: nil, defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false,
            maxContextLength: 1 << 20, vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let engine = EndlessEngine()
        let state = ServerState(
            engine: engine, tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1000000}"#.utf8))

        let generation = Task { try await runChatCompletion(chatRequest: request, state: state) }
        await #expect(throws: ClientDisconnected.self) {
            try await value(of: generation, heartbeatEvery: .milliseconds(100)) { throw CancellationError() }
        }
        let stopped = engine.produced.value
        #expect(stopped > 0)
        try await Task.sleep(for: .milliseconds(100))
        #expect(engine.produced.value <= stopped + 1)
    }
}
