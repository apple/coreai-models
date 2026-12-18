// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Synchronization

/// A non-streamed reply ready within this time is sent as an ordinary response.
let nonStreamedGracePeriod: Duration = .seconds(10)
/// How often a slower reply writes a space while its JSON is not ready.
let nonStreamedHeartbeat: Duration = .seconds(1)

/// Thrown when a heartbeat write fails: the client is gone.
struct ClientDisconnected: Error {}

/// The value of `task` if it finishes within `limit`, or nil if it is still running. The task keeps running
/// either way; its error, if it ends with one in time, is rethrown. Cancelling this call cancels the wait,
/// not the task.
func value<T: Sendable>(of task: Task<T, any Error>, within limit: Duration) async throws -> T? {
    let first = FirstResult<T?>()
    return try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation { continuation in
            first.start(continuation)
            Task { first.finish(await task.result.map { Optional($0) }) }
            Task {
                try? await Task.sleep(for: limit)
                first.finish(.success(nil))
            }
        }
    } onCancel: {
        first.finish(.failure(CancellationError()))
    }
}

/// Resumes a continuation with the first result it is given and ignores the rest.
private final class FirstResult<T: Sendable>: Sendable {
    private struct State {
        var continuation: CheckedContinuation<T, any Error>?
        var early: Result<T, any Error>?
        var done = false
    }
    private let state = Mutex(State())

    func start(_ continuation: CheckedContinuation<T, any Error>) {
        let early: Result<T, any Error>? = state.withLock { state in
            if let early = state.early { return early }
            state.continuation = continuation
            return nil
        }
        if let early { continuation.resume(with: early) }
    }

    func finish(_ result: Result<T, any Error>) {
        let continuation: CheckedContinuation<T, any Error>? = state.withLock { state in
            guard !state.done else { return nil }
            state.done = true
            guard let continuation = state.continuation else {
                state.early = result
                return nil
            }
            state.continuation = nil
            return continuation
        }
        continuation?.resume(with: result)
    }
}

/// The value of `task`, calling `heartbeat` every `interval` while it runs. When a heartbeat throws, or this
/// call is cancelled, `task` is cancelled and awaited, so its work has stopped by the time this throws
/// `ClientDisconnected` (or `CancellationError`).
func value<T: Sendable>(
    of task: Task<T, any Error>, heartbeatEvery interval: Duration, _ heartbeat: () async throws -> Void
) async throws -> T {
    do {
        while true {
            if let value = try await value(of: task, within: interval) { return value }
            do { try await heartbeat() } catch { throw ClientDisconnected() }
        }
    } catch {
        task.cancel()
        _ = try? await task.value
        throw error
    }
}
