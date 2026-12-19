// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI

/// The two tokens before a position, oldest first: all an n-gram row id needs besides the token itself.
struct NgramContext: Sendable, Equatable {
    var older: Int32
    var newer: Int32
}

/// Computes the `ngram_ids` graph input of a hashed-n-gram per-layer embedding (Qwen4) from the
/// constants in ``NgramHashConfig``: per position, one row id per head, `[S, headCount]`, bigram
/// heads first.
///
/// Must match the export's `NGramEmbedding.hash_ids` (`qwen4.py`) bit for bit. The products are
/// exact 128-bit values, so the XOR of products matches Python's unbounded integers.
struct NgramHasher: Sendable, Equatable {
    /// The graph input this hasher fills.
    static let inputName = "ngram_ids"

    let config: NgramHashConfig
    /// Each head's prime.
    var primes: [UInt64] { config.headPrimes }
    /// `2^64 mod p` for each head's prime.
    let wordModPrimes: [UInt64]

    /// Throws unless the constants describe bigram and trigram heads the hasher can compute.
    init(_ config: NgramHashConfig) throws {
        func refuse(_ reason: String) -> InferenceRuntimeError {
            .invalidArgument("metadata.json language.ngram_hash: \(reason)")
        }
        guard config.historyLen == 2, config.multipliers.count == 3 else {
            throw refuse(
                "only bigram and trigram heads are supported (history_len 2, 3 multipliers), got history_len "
                    + "\(config.historyLen) and \(config.multipliers.count) multipliers")
        }
        guard config.initialHistory.count == config.historyLen else {
            throw refuse(
                "initial_history has \(config.initialHistory.count) tokens, history_len is \(config.historyLen)")
        }
        guard config.headsPerNgram > 0, config.headPrimes.count == 2 * config.headsPerNgram else {
            throw refuse(
                "expected 2 * heads_per_ngram (\(config.headsPerNgram)) head_primes, got \(config.headPrimes.count)")
        }
        // Row ids are int32.
        guard config.headPrimes.allSatisfy({ $0 >= 2 && $0 <= UInt64(Int32.max) }) else {
            throw refuse("every head prime must be in [2, 2^31)")
        }
        self.config = config
        self.wordModPrimes = config.headPrimes.map { (UInt64.max % $0 + 1) % $0 }
    }

    /// Row ids per position: one per head.
    var headCount: Int { primes.count }

    /// The context of the first position of a sequence.
    var initialContext: NgramContext {
        NgramContext(older: config.initialHistory[0], newer: config.initialHistory[1])
    }

    /// The context of the position after `preceding`, the tokens from the start of the sequence on
    /// (only the last two are read).
    func context(after preceding: some BidirectionalCollection<Int32>) -> NgramContext {
        var context = initialContext
        for token in preceding.suffix(2) {
            context = NgramContext(older: context.newer, newer: token)
        }
        return context
    }

    /// Writes the row ids of `tokens`, which follow `context`, to `out`: `tokens.count * headCount`
    /// values, position-major. Returns the context after the last token.
    @discardableResult
    func writeRowIDs(
        of tokens: some Collection<Int32>, after context: NgramContext, into out: UnsafeMutablePointer<Int32>
    ) -> NgramContext {
        var context = context
        var row = out
        for token in tokens {
            writeRow(t0: token, t1: context.newer, t2: context.older, into: row)
            context = NgramContext(older: context.newer, newer: token)
            row += headCount
        }
        return context
    }

    /// The row ids of `tokens`, which follow `context`, position-major.
    func rowIDs(of tokens: some Collection<Int32>, after context: NgramContext) -> [Int32] {
        [Int32](unsafeUninitializedCapacity: tokens.count * headCount) { buffer, count in
            if let base = buffer.baseAddress { writeRowIDs(of: tokens, after: context, into: base) }
            count = tokens.count * headCount
        }
    }

    /// Row ids of one position: `t0` the token, `t1` and `t2` the one and two before it.
    private func writeRow(t0: Int32, t1: Int32, t2: Int32, into out: UnsafeMutablePointer<Int32>) {
        // The trigram's oldest token is masked when the token between is an EOS.
        let t2 = t1 == config.eosTokenId ? config.eosTokenId : t2
        let m = config.multipliers
        let p0 = Self.product(t0, m[0])
        let p1 = Self.product(t1, m[1])
        let p2 = Self.product(t2, m[2])
        let bigram = (high: p0.high ^ p1.high, low: p0.low ^ p1.low)
        let trigram = (high: bigram.high ^ p2.high, low: bigram.low ^ p2.low)
        let h = config.headsPerNgram
        for head in 0..<headCount {
            let value = head < h ? bigram : trigram
            let p = primes[head]
            // value = high * 2^64 + low; every intermediate stays below p^2 < 2^64.
            let r = ((value.high % p) * wordModPrimes[head] % p + value.low % p) % p
            out[head] = Int32(truncatingIfNeeded: r)
        }
    }

    /// `token * multiplier` as exact 128-bit halves; token ids are non-negative.
    private static func product(_ token: Int32, _ multiplier: UInt64) -> (high: UInt64, low: UInt64) {
        let (high, low) = UInt64(UInt32(bitPattern: token)).multipliedFullWidth(by: multiplier)
        return (high, low)
    }
}

// MARK: - Graph input resolution

extension NgramHasher {
    /// The hasher and input descriptor for `descriptor`'s `ngram_ids` input, or nil for a graph
    /// without one. Throws when the graph takes the input but the bundle has no `ngram_hash`, when the
    /// bundle has one but the graph doesn't take the input, or when the input's type or head count
    /// doesn't match the constants.
    static func resolve(
        descriptor: InferenceFunctionDescriptor, config: NgramHashConfig?
    ) throws -> (hasher: NgramHasher, descriptor: NDArrayDescriptor)? {
        guard descriptor.inputNames.contains(inputName) else {
            if config != nil {
                throw InferenceRuntimeError.invalidArgument(
                    "metadata.json declares language.ngram_hash, but the graph has no '\(inputName)' input")
            }
            return nil
        }
        guard let config else {
            throw InferenceRuntimeError.invalidArgument(
                "The graph takes '\(inputName)', but metadata.json has no language.ngram_hash to compute it from. "
                    + "Re-export the bundle.")
        }
        let hasher = try NgramHasher(config)
        guard case .ndArray(let inputDescriptor) = descriptor.inputDescriptor(of: inputName) else {
            throw InferenceRuntimeError.invalidInputType("Cannot get descriptor for '\(inputName)'")
        }
        guard inputDescriptor.scalarType == .int32, inputDescriptor.shape.count == 3,
            inputDescriptor.shape[2] == hasher.headCount
        else {
            throw InferenceRuntimeError.invalidInputType(
                "'\(inputName)' must be int32 [1, S, \(hasher.headCount)], got \(inputDescriptor.scalarType) "
                    + "\(inputDescriptor.shape)")
        }
        return (hasher, inputDescriptor)
    }
}

// MARK: - Token record

/// The tokens a session has run, for the context of each new call's n-gram ids.
///
/// A call at position `p` first drops everything recorded from `p` on, so a reset, a rewind, or a
/// failed call (whose tokens were recorded but never counted as processed) all leave the record
/// matching the engine's processed-token cursor.
struct NgramTokenRecord: Sendable {
    let hasher: NgramHasher
    private(set) var tokens: [Int32] = []

    init(hasher: NgramHasher) {
        self.hasher = hasher
    }

    /// The row ids of `newTokens`, run at `position`, position-major; records them.
    ///
    /// Throws when `position` is past the recorded tokens: the engine's cursor moved without them.
    mutating func rowIDs(for newTokens: some Collection<Int32>, at position: Int) throws -> [Int32] {
        guard position >= 0, position <= tokens.count else {
            throw InferenceRuntimeError.invalidState(
                "n-gram ids at position \(position), but only \(tokens.count) earlier token(s) are known")
        }
        tokens.removeSubrange(position...)
        let ids = hasher.rowIDs(of: newTokens, after: hasher.context(after: tokens))
        tokens.append(contentsOf: newTokens)
        return ids
    }
}
