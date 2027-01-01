// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Accelerate
import Foundation

/// Mixture-of-experts routing on the CPU in float32, with the same rule as the exporter's
/// `coreai_models.primitives.moe_routing.route`: experts ranked by score in descending order, equal
/// scores broken by the lower expert index.
enum ExpertRouting {
    /// How scores become weights.
    enum Scoring: Sendable {
        /// Softmax over the logits (Qwen3-MoE, Mixtral, gpt-oss).
        case softmax
        /// Sigmoid of each logit (DeepSeek-V3 style).
        case sigmoid
    }

    /// The indices of the `k` largest values of `scores`, largest first, lower index first among
    /// equal values.
    static func topK(_ scores: UnsafeBufferPointer<Float>, k: Int) -> [Int] {
        precondition(k > 0 && k <= scores.count, "k must be in 1...\(scores.count)")
        var selected: [Int] = []
        selected.reserveCapacity(k + 1)
        for index in scores.indices {
            let value = scores[index]
            // Insert after every selected value that is greater or equal: an earlier index wins a tie.
            var position = selected.count
            while position > 0 && scores[selected[position - 1]] < value { position -= 1 }
            if position < k {
                selected.insert(index, at: position)
                if selected.count > k { selected.removeLast() }
            }
        }
        return selected
    }

    /// Selects `k` experts from one token's router logits and returns their weights.
    ///
    /// - Parameters:
    ///   - logits: One logit per expert.
    ///   - selectionBias: Added to the scores for ranking only, one per expert.
    ///   - normalize: Divide the selected weights by their sum (for softmax, the softmax over the
    ///     selected logits).
    ///   - routeScale: Multiplier applied to the final weights.
    static func route(
        logits: [Float], k: Int, scoring: Scoring = .softmax, selectionBias: [Float]? = nil,
        normalize: Bool = true, routeScale: Float = 1
    ) -> (experts: [Int], weights: [Float]) {
        precondition(selectionBias == nil || selectionBias!.count == logits.count, "one bias per expert")
        let scores = scores(logits: logits, scoring: scoring, normalize: normalize)
        let ranking = selectionBias.map { bias in zip(scores, bias).map { $0 + $1 } } ?? scores
        let experts = ranking.withUnsafeBufferPointer { topK($0, k: k) }
        var weights = experts.map { scores[$0] }
        if normalize {
            if case .softmax = scoring {
                weights = softmax(weights)
            } else {
                let total = weights.reduce(0, +)
                weights = weights.map { $0 / total }
            }
        }
        if routeScale != 1 { weights = weights.map { $0 * routeScale } }
        return (experts, weights)
    }

    /// The per-expert scores that ``route(logits:k:scoring:selectionBias:normalize:routeScale:)``
    /// adds the selection bias to and ranks.
    ///
    /// The same steps as the exporter's rule, so that both select and weigh alike in float32: a
    /// normalized softmax ranks by the logits themselves and weighs with a softmax over the selected
    /// logits, which also keeps two logits that round to the same softmax score apart.
    static func scores(logits: [Float], scoring: Scoring, normalize: Bool) -> [Float] {
        switch scoring {
        case .softmax: return normalize ? logits : softmax(logits)
        case .sigmoid: return logits.map { 1 / (1 + expf(-$0)) }
        }
    }
}

extension ExpertRouting {
    /// One token's router logits, `router x hidden`, as a single-precision BLAS matrix-vector product
    /// (`sgemv`).
    ///
    /// - Parameters:
    ///   - router: Row-major `[numExperts, hiddenSize]` float32 weights.
    ///   - hidden: `hiddenSize` float32 values.
    ///   - logits: Receives `numExperts` values.
    static func routerLogits(
        router: UnsafePointer<Float>, hidden: UnsafePointer<Float>, numExperts: Int, hiddenSize: Int,
        into logits: UnsafeMutablePointer<Float>
    ) {
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans, Int32(numExperts), Int32(hiddenSize), 1, router, Int32(hiddenSize), hidden, 1,
            0, logits, 1)
    }

    /// `exp(x - max) / sum(exp(x - max))` in float32.
    static func softmax(_ values: [Float]) -> [Float] {
        let maxValue = values.max() ?? 0
        let exps = values.map { expf($0 - maxValue) }
        let total = exps.reduce(0, +)
        return exps.map { $0 / total }
    }
}

/// Predicts the experts a layer will select before it runs, from an earlier hidden state.
///
/// The residual stream changes little from one layer to the next, so applying layer `L + 1`'s router
/// to the hidden state entering layer `L` usually selects most of the experts layer `L + 1` will
/// select. A runtime calls ``predict(layer:hidden:)`` while layer `L` computes and prefetches the
/// result, so that misses in layer `L + 1` are read from storage in the background.
struct ExpertRouterPredictor: Sendable {
    let numExperts: Int
    let hiddenSize: Int
    /// Experts predicted per layer; often the model's top-k or a few more.
    let count: Int
    /// Router weights per layer, row-major `[numExperts, hiddenSize]`, float32.
    private let routers: [[Float]]
    /// How the model scores logits; matters only with a selection bias.
    let scoring: ExpertRouting.Scoring
    /// Whether the model renormalizes the selected weights (`norm_topk_prob`); with softmax scoring
    /// and a selection bias it decides whether the bias is added to the logits or to their softmax.
    let normalize: Bool
    /// Per layer, the bias added to the scores to rank the experts (nil for none).
    let selectionBias: [[Float]]?

    init(
        routers: [[Float]], numExperts: Int, hiddenSize: Int, count: Int, scoring: ExpertRouting.Scoring = .softmax,
        normalize: Bool = true, selectionBias: [[Float]]? = nil
    ) {
        precondition(count > 0 && count <= numExperts, "count must be in 1...numExperts")
        precondition(routers.allSatisfy { $0.count == numExperts * hiddenSize }, "router shape mismatch")
        precondition(
            selectionBias.map { $0.count == routers.count && $0.allSatisfy { $0.count == numExperts } } ?? true,
            "one selection bias per expert and layer")
        self.routers = routers
        self.numExperts = numExperts
        self.hiddenSize = hiddenSize
        self.count = count
        self.scoring = scoring
        self.normalize = normalize
        self.selectionBias = selectionBias
    }

    /// The router logits of `layer` for `hidden` (`hiddenSize` values).
    func logits(layer: Int, hidden: [Float]) -> [Float] {
        precondition(hidden.count == hiddenSize, "expected \(hiddenSize) hidden values, got \(hidden.count)")
        var out = [Float](repeating: 0, count: numExperts)
        routers[layer].withUnsafeBufferPointer { w in
            hidden.withUnsafeBufferPointer { x in
                out.withUnsafeMutableBufferPointer { y in
                    // [numExperts, hiddenSize] x [hiddenSize, 1] -> [numExperts, 1]
                    vDSP_mmul(
                        w.baseAddress!, 1, x.baseAddress!, 1, y.baseAddress!, 1, vDSP_Length(numExperts), 1,
                        vDSP_Length(hiddenSize))
                }
            }
        }
        return out
    }

    /// The ``count`` experts `layer`'s router ranks highest for `hidden`. Without a selection bias,
    /// ranking by logit matches ranking by softmax or sigmoid score, both of which are monotonic; with
    /// one, the scores plus the bias are ranked, as ``ExpertRouting/route(logits:k:scoring:selectionBias:normalize:routeScale:)``
    /// ranks them.
    func predict(layer: Int, hidden: [Float]) -> [Int] {
        let logits = logits(layer: layer, hidden: hidden)
        guard let bias = selectionBias?[layer] else {
            return logits.withUnsafeBufferPointer { ExpertRouting.topK($0, k: count) }
        }
        let scores = ExpertRouting.scores(logits: logits, scoring: scoring, normalize: normalize)
        return zip(scores, bias).map { $0 + $1 }.withUnsafeBufferPointer { ExpertRouting.topK($0, k: count) }
    }
}
