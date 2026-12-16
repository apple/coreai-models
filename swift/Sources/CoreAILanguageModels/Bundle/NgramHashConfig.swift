// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

/// `language.ngram_hash` of `metadata.json`: the constants of the hashed bigram and trigram
/// per-layer embedding (Qwen4), for a graph that takes the hashed row ids as its `ngram_ids` input
/// instead of hashing the tokens itself. ``NgramHasher`` computes the ids from them.
///
/// The value at position `p` is `(t[p] * m0) ^ (t[p-1] * m1)` for the bigram heads and that
/// `^ (t[p-2] * m2)` for the trigram heads, as exact unsigned integers, reduced modulo each head's
/// prime. Positions before the sequence read `initialHistory`, and the trigram's oldest token reads
/// as `eosTokenId` when the token between is the EOS.
public struct NgramHashConfig: Codable, Sendable, Hashable {
    /// One odd multiplier per n-gram position, newest token first.
    public let multipliers: [UInt64]
    /// The prime table size of each head: `headsPerNgram` bigram heads, then as many trigram heads.
    public let headPrimes: [UInt64]
    public let headsPerNgram: Int
    public let eosTokenId: Int32
    /// Tokens of context before each position: 2 for bigrams and trigrams.
    public let historyLen: Int
    /// The two tokens before the first position, oldest first.
    public let initialHistory: [Int32]

    public init(
        multipliers: [UInt64], headPrimes: [UInt64], headsPerNgram: Int, eosTokenId: Int32, historyLen: Int,
        initialHistory: [Int32]
    ) {
        self.multipliers = multipliers
        self.headPrimes = headPrimes
        self.headsPerNgram = headsPerNgram
        self.eosTokenId = eosTokenId
        self.historyLen = historyLen
        self.initialHistory = initialHistory
    }

    enum CodingKeys: String, CodingKey {
        case multipliers
        case headPrimes = "head_primes"
        case headsPerNgram = "heads_per_ngram"
        case eosTokenId = "eos_token_id"
        case historyLen = "history_len"
        case initialHistory = "initial_history"
    }
}
