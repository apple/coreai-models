// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Synchronization
import Testing

@testable import CoreAILanguageModels

@Suite("AsyncFIFOLock")
struct AsyncFIFOLockTests {
    // MARK: - Barrier helper
    //
    // Synchronize on observable state (waiter/held counters) instead of
    // wall-clock sleeps. `Task.yield()` gives the runtime a chance to schedule
    // the target task without blocking a thread. Bounded by a total-yield budget
    // so a regression (waiter never enqueues) fails the test instead of hanging.
    static func waitUntil(
        _ condition: @Sendable () -> Bool,
        maxYields: Int = 10_000,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        for _ in 0..<maxYields {
            if condition() { return }
            await Task.yield()
        }
        try #require(condition(), "Barrier condition not met within \(maxYields) yields")
    }

    @Test("waiters are granted the lock in FIFO order")
    func fifoOrder() async throws {
        let lock = AsyncFIFOLock()
        try await lock.lock()

        // Enqueue waiters serially: spawn each task only after the previous one
        // has reached the lock() enqueue point. Guarantees FIFO enqueue
        // order without wall-clock staggering.
        let (stream, continuation) = AsyncStream.makeStream(of: Int.self)
        var tasks: [Task<Void, Error>] = []
        for i in 0..<4 {
            tasks.append(
                Task {
                    try await lock.lock()
                    continuation.yield(i)
                    lock.unlock()
                })
            // Barrier: wait for task i to be the (i+1)-th waiter.
            try await Self.waitUntil { lock._waitersForTesting == i + 1 }
        }

        lock.unlock()
        var order: [Int] = []
        for _ in 0..<4 {
            for await value in stream.prefix(1) {
                order.append(value)
            }
        }
        continuation.finish()
        for t in tasks { _ = try await t.value }

        #expect(order == [0, 1, 2, 3])
        #expect(!lock._heldForTesting)
        #expect(lock._waitersForTesting == 0)
    }

    @Test("unlocking and relocking queues behind existing waiters")
    func relockQueuesBehindWaiters() async throws {
        let lock = AsyncFIFOLock()
        try await lock.lock()

        let (stream, continuation) = AsyncStream.makeStream(of: Int.self)
        var tasks: [Task<Void, Error>] = []
        for i in 0..<2 {
            tasks.append(
                Task {
                    try await lock.lock()
                    continuation.yield(i)
                    lock.unlock()
                })
            try await Self.waitUntil { lock._waitersForTesting == i + 1 }
        }

        // The holder relocks: it must queue behind the two waiters, not
        // jump ahead of them when it unlocks.
        let relock = Task {
            try await lock.lock()
            continuation.yield(99)
            lock.unlock()
        }
        try await Self.waitUntil { lock._waitersForTesting == 3 }

        lock.unlock()
        var order: [Int] = []
        for _ in 0..<3 {
            for await value in stream.prefix(1) {
                order.append(value)
            }
        }
        continuation.finish()
        for t in tasks { _ = try await t.value }
        _ = try await relock.value

        #expect(order == [0, 1, 99])
        #expect(!lock._heldForTesting)
    }

    @Test("cancelled waiter unwinds promptly and the handoff skips it")
    func cancelledWaiterUnwinds() async throws {
        let lock = AsyncFIFOLock()
        try await lock.lock()

        let waiter = Task { try await lock.lock() }
        try await Self.waitUntil { lock._waitersForTesting == 1 }
        let next = Task { try await lock.lock() }
        try await Self.waitUntil { lock._waitersForTesting == 2 }

        waiter.cancel()
        await #expect(throws: CancellationError.self) { try await waiter.value }

        // The cancelled waiter is gone; the lock is still held by us.
        #expect(lock._waitersForTesting == 1)
        #expect(lock._heldForTesting)

        lock.unlock()
        _ = try await next.value
        // Handed directly to the next waiter, skipping the cancelled one.
        #expect(lock._heldForTesting)
        lock.unlock()
        #expect(!lock._heldForTesting)
        #expect(lock._waitersForTesting == 0)
    }

    @Test("already-cancelled caller throws even when the lock is free")
    func cancelledCallerThrowsWithFreeLock() async throws {
        let lock = AsyncFIFOLock()

        // Hold the task before lock() so cancellation lands first,
        // deterministically.
        let (ready, readyContinuation) = AsyncStream.makeStream(of: Void.self)
        let (go, goContinuation) = AsyncStream.makeStream(of: Void.self)
        let task = Task {
            readyContinuation.yield()
            for await _ in go { break }
            try await lock.lock()
        }
        for await _ in ready { break }
        task.cancel()
        goContinuation.yield()

        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(!lock._heldForTesting)
        #expect(lock._waitersForTesting == 0)
    }

    @Test("unlock racing cancellation keeps the lock consistent")
    func unlockCancelRace() async throws {
        // Grant and cancellation race: the waiter may acquire, throw from
        // the queued path, or throw from the post-grant check. The outcome
        // varies per trial; the invariant does not — the waiter always
        // finishes and the lock is never lost.
        for trial in 0..<50 {
            let lock = AsyncFIFOLock()
            try await lock.lock()

            let done = Atomic(false)
            let waiter = Task { () -> Bool in
                defer { done.store(true, ordering: .relaxed) }
                do {
                    try await lock.lock()
                    lock.unlock()
                    return true
                } catch {
                    return false
                }
            }
            try await Self.waitUntil { lock._waitersForTesting == 1 }

            if trial % 2 == 0 {
                lock.unlock()
                waiter.cancel()
            } else {
                waiter.cancel()
                lock.unlock()
            }

            try await Self.waitUntil { done.load(ordering: .relaxed) }
            _ = await waiter.value
            #expect(!lock._heldForTesting)
            #expect(lock._waitersForTesting == 0)
        }
    }

    @Test("many concurrent lock/unlock cycles preserve mutual exclusion")
    func stressMutualExclusion() async throws {
        let lock = AsyncFIFOLock()
        let counter = Atomic(0)
        let violations = Atomic(0)
        let inside = Atomic(false)

        try await withThrowingTaskGroup(of: Void.self) { group in
            for _ in 0..<50 {
                group.addTask {
                    try await lock.lock()
                    if inside.exchange(true, ordering: .relaxed) {
                        violations.wrappingAdd(1, ordering: .relaxed)
                    }
                    counter.wrappingAdd(1, ordering: .relaxed)
                    inside.store(false, ordering: .relaxed)
                    lock.unlock()
                }
            }
            try await group.waitForAll()
        }

        #expect(counter.load(ordering: .relaxed) == 50)
        #expect(violations.load(ordering: .relaxed) == 0)
        #expect(!lock._heldForTesting)
        #expect(lock._waitersForTesting == 0)
    }
}
