// Hashed n-gram row ids input (Qwen4) for the dynamic-shape sequential engine.
//
// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared

/// Adds the `ngram_ids` input, `[1, S, headCount]` int32, to a base handler's inputs.
///
/// The ids of a position depend on the two tokens before it, which may belong to an earlier call,
/// so the handler records the tokens it has prepared (``NgramTokenRecord``). It is per session,
/// like every input handler of the sequential engine, and keys the record on the context's
/// `processedTokenCount`: a reset or a rewind of the session needs nothing else.
struct NgramIdsInputHandler<Base: SyncInputHandler>: SyncInputHandler {
    var inputNames: [String] { base.inputNames + [NgramHasher.inputName] }

    private var base: Base
    private var record: NgramTokenRecord
    /// A new int32 array of the given shape: the graph input descriptor, resolved.
    private let makeArray: @Sendable ([Int]) -> NDArray

    init(base: Base, hasher: NgramHasher, descriptor: NDArrayDescriptor) {
        self.init(base: base, hasher: hasher) { NDArray(descriptor: descriptor.resolvingDynamicDimensions($0)) }
    }

    /// `makeArray` stands in for the graph's input descriptor, which tests can't build.
    init(base: Base, hasher: NgramHasher, makeArray: @escaping @Sendable ([Int]) -> NDArray) {
        self.base = base
        self.record = NgramTokenRecord(hasher: hasher)
        self.makeArray = makeArray
    }

    mutating func prepare(_ context: InputContext) async throws -> [String: NDArray] {
        var inputs = try await base.prepare(context)
        let ids = try record.rowIDs(for: context.tokens, at: context.processedTokenCount)
        let headCount = record.hasher.headCount
        var array = makeArray([1, context.tokens.count, headCount])
        // Stride-aware: a padded layout still gets each id in its slot.
        fillNDArray(&array, as: Int32.self, count: ids.count) { ids[$0] }
        inputs[NgramHasher.inputName] = array
        return inputs
    }
}
