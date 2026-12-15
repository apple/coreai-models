// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAIShared

@Suite("backpressuredStream")
struct BackpressuredStreamTests {
    /// Records how far the producer has run and whether it ever unwound, so a test can read
    /// both while the producer is parked. `finished` is what distinguishes a producer that
    /// was resumed and cancelled from one still parked on a permit.
    private actor Progress {
        private(set) var produced = 0
        private(set) var finished = false
        func record() { produced += 1 }
        func finish() { finished = true }
    }

    /// A producer that counts up to `limit`, reporting progress and its own unwind.
    ///
    /// `defer` cannot await, so the unwind is recorded in a `catch` before rethrowing.
    private func countingProducer(
        upTo limit: Int, reporting progress: Progress
    ) -> @Sendable (@Sendable @escaping (Int) async throws -> Void) async throws -> Void {
        { yield in
            do {
                for value in 0..<limit {
                    try Task.checkCancellation()
                    await progress.record()
                    try await yield(value)
                }
            } catch {
                await progress.finish()
                throw error
            }
        }
    }

    /// Thrown when a polling wait times out, so a hang fails here with a clear
    /// message instead of at a later expect.
    private enum WaitTimeout: Error, CustomStringConvertible {
        case waiters(count: Int, observed: Int)
        case produced(count: Int, observed: Int)
        case finished

        var description: String {
            switch self {
            case .waiters(let count, let observed):
                return "Timed out waiting for \(count) parked waiter(s); observed \(observed)."
            case .produced(let count, let observed):
                return "Timed out waiting for \(count) produced value(s); observed \(observed)."
            case .finished:
                return "Timed out waiting for the producer to unwind."
            }
        }
    }

    /// Poll until `permits` has `count` parked waiters, or throw.
    /// A timeout throws instead of returning silently, so a hang fails here
    /// with a clear message instead of at a later expect.
    private func waitForWaiters(_ permits: AsyncPermits, count: Int) async throws {
        for _ in 0..<200 {
            if await permits.waiterCount == count { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        throw WaitTimeout.waiters(count: count, observed: await permits.waiterCount)
    }

    /// Poll until `progress` has recorded `count` values, or throw.
    private func waitForProduced(_ progress: Progress, count: Int) async throws {
        for _ in 0..<200 {
            if await progress.produced >= count { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        throw WaitTimeout.produced(count: count, observed: await progress.produced)
    }

    /// Poll until `progress` records that the producer unwound, or throw.
    private func waitForFinished(_ progress: Progress) async throws {
        for _ in 0..<200 {
            if await progress.finished { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        throw WaitTimeout.finished
    }

    @Test("Every element arrives, in order")
    func deliversEverything() async throws {
        let stream = backpressuredStream(depth: 2) { yield in
            for value in 0..<20 { try await yield(value) }
        }
        var received: [Int] = []
        for try await value in stream { received.append(value) }
        #expect(received == Array(0..<20))
    }

    @Test("A producer error reaches the consumer")
    func propagatesError() async throws {
        struct Boom: Error {}
        let stream = backpressuredStream(depth: 2) { yield in
            try await yield(1)
            throw Boom()
        }
        var received: [Int] = []
        await #expect(throws: Boom.self) {
            for try await value in stream { received.append(value) }
        }
        #expect(received == [1])
    }

    @Test("A depth below one is clamped rather than deadlocking")
    func clampsDepthToOne() async throws {
        // `AsyncPermits.init` clamps with `max(1, count)`. Without it a zero depth would hand
        // out no permits and the first yield would park forever.
        let stream = backpressuredStream(depth: 0) { yield in
            for value in 0..<5 { try await yield(value) }
        }
        var received: [Int] = []
        for try await value in stream { received.append(value) }
        #expect(received == Array(0..<5))
    }

    @Test("A producer that yields nothing completes the stream")
    func emptyProducerCompletes() async throws {
        let stream: AsyncThrowingStream<Int, Error> = backpressuredStream(depth: 2) { _ in }
        var received: [Int] = []
        for try await value in stream { received.append(value) }
        #expect(received.isEmpty)
    }

    @Test("A cancelled acquire throws CancellationError promptly and leaks no permit")
    func cancelledAcquireThrows() async throws {
        let permits = AsyncPermits(1)
        try await permits.acquire()
        let parked = Task<Void, Error> { try await permits.acquire() }
        try await waitForWaiters(permits, count: 1)
        #expect(await permits.waiterCount == 1)

        parked.cancel()
        await #expect(throws: CancellationError.self) {
            try await parked.value
        }

        // The cancelled waiter was removed, not left parked, and it never
        // consumed a permit: the semaphore is still usable afterwards.
        #expect(await permits.waiterCount == 0)
        #expect(await permits.availableCount == 0)
        await permits.release()
        #expect(await permits.availableCount == 1)
        try await permits.acquire()
        #expect(await permits.availableCount == 0)
    }

    @Test("An already-cancelled acquire with a permit available throws and takes no permit")
    func alreadyCancelledAcquireThrows() async throws {
        let permits = AsyncPermits(1)
        let task = Task<Void, Error> {
            // Sleep so the cancel below always lands before acquire() runs.
            // `try?` swallows the sleep's own CancellationError so the
            // throw under test comes from acquire().
            try? await Task.sleep(for: .milliseconds(10))
            try await permits.acquire()
        }
        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await task.value
        }
        #expect(await permits.availableCount == 1)
    }

    @Test("A waiter granted a permit and then cancelled hands the permit back and throws")
    func cancelledAfterGrantReturnsPermit() async throws {
        let permits = AsyncPermits(1)
        try await permits.acquire()
        let parked = Task<Void, Error> { try await permits.acquire() }
        try await waitForWaiters(permits, count: 1)
        #expect(await permits.waiterCount == 1)

        // Cancel first, then release. The onCancel handler removes the waiter
        // from an unstructured task, so release() normally wins that race and
        // grants the permit; the waiter then sees the cancellation, hands the
        // permit back, and throws — the post-grant check in acquire(). If the
        // unstructured task wins instead, the waiter throws from the queue and
        // the end state is identical, so this test never fails spuriously; it
        // just covers the post-grant branch on the runs where release wins.
        parked.cancel()
        await permits.release()
        await #expect(throws: CancellationError.self) {
            try await parked.value
        }
        #expect(await permits.waiterCount == 0)
        #expect(await permits.availableCount == 1)
    }

    @Test("Permits are handed out in FIFO order")
    func fifoOrder() async throws {
        let permits = AsyncPermits(1)
        try await permits.acquire()
        let first = Task<Void, Error> { try await permits.acquire() }
        try await waitForWaiters(permits, count: 1)
        let second = Task<Void, Error> { try await permits.acquire() }
        try await waitForWaiters(permits, count: 2)
        #expect(await permits.waiterCount == 2)

        await permits.release()
        try await first.value
        #expect(await permits.waiterCount == 1)
        await permits.release()
        try await second.value
        #expect(await permits.waiterCount == 0)
        #expect(await permits.availableCount == 0)
    }

    @Test("Cancelling the consumer unwinds a parked producer")
    func cancelledConsumerUnwindsParkedProducer() async throws {
        let progress = Progress()
        // Held in a var so the test can drop it after cancelling the
        // consumer: onTermination (which cancels the producer) only fires
        // once the last reference to the stream is released.
        var stream: AsyncThrowingStream<Int, Error>? = backpressuredStream(
            depth: 1, produce: countingProducer(upTo: 10, reporting: progress))
        // A slow consumer, so the fast producer parks on its fourth yield
        // well before the consumer could drain the stream.
        // `[stream]` captures the stream value, not the var: a @Sendable
        // Task closure cannot capture a mutable variable, and the test
        // still drops its own reference with `stream = nil` below.
        let consumer = Task<Void, Error> { [stream] in
            for try await _ in stream! {
                try await Task.sleep(for: .milliseconds(50))
            }
        }
        try await waitForProduced(progress, count: 3)
        #expect(await progress.produced >= 3)

        consumer.cancel()
        stream = nil
        await #expect(throws: CancellationError.self) {
            try await consumer.value
        }

        // The producer unwound instead of running to completion.
        try await waitForFinished(progress)
        #expect(await progress.finished)
        #expect(await progress.produced < 10)
    }

    @Test("A cancelled producer that never checks cancellation still stops at yield")
    func cancelledProducerWithoutCancellationChecksStopsAtYield() async throws {
        // Mirrors the VideoSegmenter flush loop: the producer never calls
        // Task.checkCancellation() itself, so only the throwing yield can stop it.
        // Teardown cancels the producer task and drains the semaphore
        // concurrently; if drain() wins that race, the old code let the producer
        // run to completion. Run several trials so the race is exercised both ways.
        for _ in 0..<20 {
            let progress = Progress()
            var stream: AsyncThrowingStream<Int, Error>? = backpressuredStream(depth: 1) { yield in
                do {
                    for value in 0..<10 {
                        await progress.record()
                        try await yield(value)
                    }
                } catch {
                    await progress.finish()
                    throw error
                }
            }
            // A slow consumer, so the fast producer parks on its second yield.
            let consumer = Task<Void, Error> { [stream] in
                for try await _ in stream! {
                    try await Task.sleep(for: .milliseconds(50))
                }
            }
            try await waitForProduced(progress, count: 2)
            consumer.cancel()
            stream = nil

            // The producer unwound instead of running to completion. This is
            // the verdict: the consumer task's own error is timing-dependent
            // (it depends on where the consumer was suspended when cancelled),
            // so it is not asserted here.
            try await waitForFinished(progress)
            #expect(await progress.finished)
            #expect(await progress.produced < 10)

            // Let the consumer task end now that the stream finished with the
            // producer's error. Skip this if the producer never unwound, so a
            // stuck consumer cannot hang the test run.
            if await progress.finished {
                _ = try? await consumer.value
            }
        }
    }
}
