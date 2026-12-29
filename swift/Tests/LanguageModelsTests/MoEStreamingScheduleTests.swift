// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

@Suite("Streaming MoE schedule")
struct MoEStreamingScheduleTests {
    @Test("Block L takes layer L - 1's experts, and the head takes the last layer's")
    func defaultSchedule() throws {
        let sidecar = ExpertSidecarConfig(
            numLayers: 2, numExperts: 8, topK: 2, normTopKProb: true, hidden: 64, expertIntermediate: 64, group: 64,
            quant: "int4g64_affine", moeLayers: [1, 2])
        let names: Set<String> = ["moe_block_0", "moe_block_1", "moe_block_2", "moe_head", "load_embeddings"]
        let schedule = try MoEStreamingEngine.defaultSchedule(functionNames: names, sidecar: sidecar)
        #expect(schedule.map(\.function) == ["moe_block_0", "moe_block_1", "moe_block_2", "moe_head"])
        // Layer 0 is dense (no experts in the sidecar); the head takes the last layer's.
        #expect(schedule.map(\.expertLayer) == [nil, nil, 1, 2])
        #expect(throws: InferenceRuntimeError.self) {
            try MoEStreamingEngine.defaultSchedule(functionNames: ["moe_head"], sidecar: sidecar)
        }
    }

    @Test("experts.json that lists a layer the program has no block for, or no layer, is refused")
    func defaultScheduleRefusesMissingLayers() throws {
        let names: Set<String> = ["moe_block_0", "moe_block_1", "moe_block_2", "moe_head"]
        // Model layer 3 would need moe_block_3 (or the head after it): the program has three blocks.
        let beyond = ExpertSidecarConfig(
            numLayers: 2, numExperts: 8, topK: 2, normTopKProb: true, hidden: 64, expertIntermediate: 64, group: 64,
            quant: "int4g64_affine", moeLayers: [1, 3])
        #expect(throws: InferenceRuntimeError.self) {
            try MoEStreamingEngine.defaultSchedule(functionNames: names, sidecar: beyond)
        }
        var within = beyond
        within.moeLayers = [1, 2]
        #expect(try MoEStreamingEngine.defaultSchedule(functionNames: names, sidecar: within).count == 4)
        var none = beyond
        none.numLayers = 0
        none.moeLayers = []
        #expect(throws: InferenceRuntimeError.self) {
            try MoEStreamingEngine.defaultSchedule(functionNames: names, sidecar: none)
        }
    }

    @Test("experts.json names sigmoid scoring, a route scale and a selection-bias part")
    func routingRule() throws {
        let json = """
            {"num_layers": 1, "num_experts": 4, "top_k": 2, "norm_topk_prob": true, "hidden": 2,
             "expert_intermediate": 64, "group": 64, "quant": "int4g64_affine", "scoring": "sigmoid",
             "route_scale": 8.0, "selection_bias": "router_bias"}
            """
        let config = try JSONDecoder().decode(ExpertSidecarConfig.self, from: Data(json.utf8))
        try config.validate()
        #expect(try config.resolvedScoring == .sigmoid)
        #expect(config.routeScale == 8 && config.selectionBias == "router_bias")
        var other = config
        other.scoring = "relu"
        #expect(throws: ExpertStore.StoreError.self) { try other.validate() }
        other.scoring = nil
        #expect(try other.resolvedScoring == .softmax)
    }

    @Test("The predictor ranks sigmoid scores plus the selection bias, as the router does")
    func predictorWithBias() {
        // One layer, 4 experts, hidden 2: logits are the first hidden value times [4, 3, 2, 1].
        let router: [Float] = [4, 0, 3, 0, 2, 0, 1, 0]
        let bias: [Float] = [0, 0, 0.9, 0]
        let plain = ExpertRouterPredictor(routers: [router], numExperts: 4, hiddenSize: 2, count: 2)
        let biased = ExpertRouterPredictor(
            routers: [router], numExperts: 4, hiddenSize: 2, count: 2, scoring: .sigmoid, selectionBias: [bias])
        #expect(plain.predict(layer: 0, hidden: [1, 0]) == [0, 1])
        #expect(biased.predict(layer: 0, hidden: [1, 0]) == [2, 0])
        let routed = ExpertRouting.route(
            logits: plain.logits(layer: 0, hidden: [1, 0]), k: 2, scoring: .sigmoid, selectionBias: bias,
            normalize: true, routeScale: 8)
        #expect(routed.experts == [2, 0])
        #expect(abs(routed.weights.reduce(0, +) - 8) < 1e-5)
    }
}
