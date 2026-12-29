// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

extension ExpertStreamingStatistics {
    /// One line: the tokens, expert residency and reads, and time per token.
    package func summary(label: String) -> String {
        guard tokens > 0 else { return "\(label): no tokens" }
        let perToken = { (seconds: Double) in String(format: "%.1f", seconds * 1000 / Double(tokens)) }
        return "\(label): \(tokens) tokens, hit rate \(String(format: "%.1f", hitRate * 100))% "
            + "(\(hits) hits: \(inputHits) at their input, \(cacheHits) from the cache, \(filledAhead) of them filled "
            + "ahead; \(misses) misses), "
            + "prefetch \(prefetchLoads) loads / \(prefetchHits) hits, "
            + "\(String(format: "%.1f", megabytesReadPerToken)) MB read/token, "
            + "experts \(perToken(expertSeconds)) ms/token (\(perToken(prefetchWaitSeconds)) waiting for prefetch, "
            + "\(perToken(fillSeconds)) filling inputs), functions \(perToken(functionSeconds)) ms/token"
    }
}

extension ExpertStreamingEngine {
    /// Lines describing the expert cache and the prompt and decode statistics.
    package var expertStreamingReport: [String] {
        let mb = { (bytes: Int) in String(format: "%.0f", Double(bytes) / 1e6) }
        return [
            "Expert memory: \(mb(expertInputBytes)) MB of block inputs + \(mb(expertCacheBytes)) MB host cache "
                + "(\(expertCacheSlotsPerLayer) experts per layer)",
            promptExpertStatistics.summary(label: "Prompt"),
            decodeExpertStatistics.summary(label: "Decode"),
        ]
    }
}
