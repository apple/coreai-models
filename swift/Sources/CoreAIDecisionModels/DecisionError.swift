// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// Errors from reading a decision bundle or running a request.
public enum DecisionError: Error, Equatable, CustomStringConvertible, LocalizedError {
    /// The `decision` block of `metadata.json` breaks the bundle contract (C2, C6).
    case invalidMetadata(String)
    /// A task is malformed: fewer than two labels, a repeated label, a description of an unknown label, or a
    /// threshold on a single-label task or outside [0, 1].
    case invalidTask(String)
    /// The request cannot run on the bundle: no tasks, too many labels, or tasks too long.
    case requestTooLarge(String)
    /// The caller asked for a compute unit the bundle's `compute_units` does not list.
    case unsupportedComputeUnit(String)
    /// The bundled tokenizer could not be loaded.
    case tokenizerFailed(String)
    /// Loading or running the model failed.
    case programFailed(String)

    public var description: String {
        switch self {
        case .invalidMetadata(let message): return "invalid decision bundle: \(message)"
        case .invalidTask(let message): return "invalid task: \(message)"
        case .requestTooLarge(let message): return "request does not fit the bundle: \(message)"
        case .unsupportedComputeUnit(let message): return "unsupported compute unit: \(message)"
        case .tokenizerFailed(let message): return "tokenizer failed: \(message)"
        case .programFailed(let message): return "model failed: \(message)"
        }
    }

    public var errorDescription: String? { description }
}
