// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// An async counting semaphore.
///
/// `acquire()` is cancellable: a task cancelled while parked in `acquire()`
/// throws `CancellationError` promptly instead of hanging until `drain()` or
/// `release()` resumes it. A cancelled caller always throws, even after
/// `drain()`. `drain` exists for stream teardown: it resumes every parked caller
/// and makes later `acquire` calls by tasks that aren't cancelled return immediately.
actor AsyncPermits {
    private var available: Int
    private var waiters: [(id: UInt64, cont: CheckedContinuation<Void, any Error>)] = []
    private var drained = false
    private var nextID: UInt64 = 0

    init(_ count: Int) {
        self.available = max(1, count)
    }

    /// Number of callers currently parked in `acquire()`. For tests only.
    var waiterCount: Int {
        waiters.count
    }

    /// Number of permits currently available. For tests only.
    var availableCount: Int {
        available
    }

    func acquire() async throws {
        // Check before `drained` and before parking, so a cancelled task never
        // takes a permit or slips past a drained semaphore. Teardown runs
        // `drain()` and the producer's cancellation concurrently, and if
        // `drain()` won, a cancelled producer would otherwise run to completion.
        try Task.checkCancellation()
        if drained { return }
        if available > 0 {
            available -= 1
            return
        }
        let id = nextID
        nextID &+= 1

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
                if Task.isCancelled {
                    cont.resume(throwing: CancellationError())
                } else if drained {
                    cont.resume()
                } else {
                    waiters.append((id, cont))
                }
            }
        } onCancel: {
            Task { [weak self] in
                await self?.cancelWaiter(id: id)
            }
        }

        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(id: UInt64) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else {
            return
        }

        let waiter = waiters.remove(at: index)
        waiter.cont.resume(throwing: CancellationError())
    }

    func release() {
        guard !drained else { return }
        if waiters.isEmpty {
            available += 1
        } else {
            let waiter = waiters.removeFirst()
            waiter.cont.resume()
        }
    }

    /// Resume every parked caller and make later `acquire` calls return immediately.
    func drain() {
        drained = true
        let parked = waiters
        waiters.removeAll()
        for waiter in parked { waiter.cont.resume() }
    }
}

/// Holds a stream iterator so an `unfolding` closure can advance it across calls.
///
/// `@unchecked Sendable` rests on `AsyncThrowingStream(unfolding:)` calling its closure
/// serially, so only one `next` is ever in flight.
private final class IteratorBox<Element: Sendable>: @unchecked Sendable {
    private var iterator: AsyncThrowingStream<Element, Error>.AsyncIterator

    init(_ stream: AsyncThrowingStream<Element, Error>) {
        self.iterator = stream.makeAsyncIterator()
    }

    func next() async throws -> Element? {
        try await iterator.next()
    }
}

/// An `AsyncThrowingStream` that holds its producer to at most `depth` unconsumed elements.
///
/// `AsyncThrowingStream`'s own buffering is unbounded, which for large elements such as
/// decoded video frames lets a slow consumer grow the backlog without limit. Here the
/// producer takes a permit before each yield and the consumer returns one after each pull,
/// so nothing is dropped and the backlog is capped.
///
/// - Parameters:
///   - depth: Maximum unconsumed elements. Clamped to at least 1.
///   - produce: The producer body. Its `yield` argument suspends while the consumer is behind.
public func backpressuredStream<Element: Sendable>(
    depth: Int,
    produce:
        @escaping @Sendable (_ yield: @Sendable @escaping (Element) async throws -> Void)
        async throws -> Void
) -> AsyncThrowingStream<Element, Error> {
    let permits = AsyncPermits(depth)
    let (inner, continuation) = AsyncThrowingStream<Element, Error>.makeStream()

    let task = Task {
        do {
            try await produce { element in
                try await permits.acquire()
                continuation.yield(element)
            }
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }
    continuation.onTermination = { _ in
        task.cancel()
        Task { await permits.drain() }
    }

    let box = IteratorBox(inner)
    return AsyncThrowingStream {
        do {
            guard let element = try await box.next() else {
                await permits.drain()
                return nil
            }
            await permits.release()
            return element
        } catch {
            await permits.drain()
            throw error
        }
    }
}
