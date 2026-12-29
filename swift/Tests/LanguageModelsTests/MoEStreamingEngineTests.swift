// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

@Suite("Streaming MoE engine setup")
struct MoEStreamingSetupTests {
    @Test("The sidecar is the experts.json tensor data names, else the one next to the program")
    func sidecarDiscovery() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("moe-\(UUID().uuidString)")
        let other = root.appendingPathComponent("other")
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("model.aimodel")
        let beside = root.appendingPathComponent(ExpertSidecarNames.weightsFile)
        let elsewhere = other.appendingPathComponent(ExpertSidecarNames.weightsFile)

        #expect(MoEStreamingEngine.expertSidecarURL(modelURL: model, tensorData: [:]) == nil)
        try Data().write(to: beside)
        // Weights without experts.json are not a sidecar.
        #expect(MoEStreamingEngine.expertSidecarURL(modelURL: model, tensorData: [:]) == nil)
        let besideConfig = root.appendingPathComponent(ExpertSidecarNames.configFile)
        try Data().write(to: besideConfig)
        #expect(MoEStreamingEngine.expertSidecarURL(modelURL: model, tensorData: [:]) == besideConfig)

        // Tensor data may name the weights or experts.json itself.
        let otherConfig = other.appendingPathComponent(ExpertSidecarNames.configFile)
        try Data().write(to: otherConfig)
        for named in [elsewhere, otherConfig] {
            let tensorData = [EngineOptions.TensorDataKey.experts: named]
            #expect(MoEStreamingEngine.expertSidecarURL(modelURL: model, tensorData: tensorData) == otherConfig)
        }
    }

    @Test("programs.json names the expert format; centered codes decode as offset-8 nibbles")
    func manifestExpertFormat() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("manifest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = directory.appendingPathComponent("model_0.aimodel")
        let manifest = directory.appendingPathComponent("programs.json")
        #expect(try MoEStreamingEngine.manifest(besides: model) == nil)

        try Data(#"{"programs": [{"asset": "model_0.aimodel"}], "expert_format": "int4_affine_centered"}"#.utf8)
            .write(to: manifest)
        let centered = try #require(try MoEStreamingEngine.manifest(besides: model))
        #expect(centered.expertFormat == .int4AffineCentered)
        #expect(centered.expertFormat?.int4Encoding == .offset8)
        #expect(centered.schedule == nil)

        try Data(#"{"programs": [{"asset": "model_0.aimodel"}]}"#.utf8).write(to: manifest)
        #expect(try MoEStreamingEngine.manifest(besides: model)?.expertFormat == nil)
        #expect(MoEStreamingEngine.ExpertFormat.int4Affine.int4Encoding == nil)

        try Data(#"{"programs": [{"asset": "model_0.aimodel"}], "expert_format": "int3"}"#.utf8).write(to: manifest)
        #expect(throws: DecodingError.self) { try MoEStreamingEngine.manifest(besides: model) }
    }

    @Test("Options parse from their command-line spellings")
    func optionsFromArguments() throws {
        let options = try #require(
            ExpertStreamingOptions(
                computeUnit: "gpu", cacheMegabytes: 2048, policy: "lfu", prefetch: false, slotOrder: "stable",
                bypassPageCache: true))
        #expect(
            options
                == ExpertStreamingOptions(
                    computeUnit: .gpu, cacheBytes: 2048 << 20, policy: .lfu, prefetch: false, slotOrder: .stable))
        #expect(
            ExpertStreamingOptions(
                computeUnit: "ane", cacheMegabytes: 0, policy: "lru", prefetch: true, slotOrder: "routed",
                bypassPageCache: true) == nil)
        #expect(options.inputSets == 2)
        #expect(options.fillAhead)
        #expect(
            ExpertStreamingOptions(
                computeUnit: "gpu", cacheMegabytes: 0, policy: "lru", prefetch: true, slotOrder: "routed",
                bypassPageCache: true, fillAhead: false)?.fillAhead == false)
        #expect(
            ExpertStreamingOptions(
                computeUnit: "gpu", cacheMegabytes: 0, policy: "lru", prefetch: true, slotOrder: "routed",
                bypassPageCache: true, inputSets: 0)?.inputSets == 0)
        #expect(
            ExpertStreamingOptions(
                computeUnit: "gpu", cacheMegabytes: 0, policy: "lru", prefetch: true, slotOrder: "routed",
                bypassPageCache: true, inputSets: -1) == nil)
    }

    @Test("Statistics add up and report per-token reads")
    func statistics() {
        var a = ExpertStreamingStatistics()
        a.tokens = 2
        a.inputHits = 3
        a.cacheHits = 5
        a.misses = 8
        a.bytesRead = 4_000_000
        let sum = a + a
        #expect(sum.tokens == 4)
        #expect(sum.hits == 16)
        #expect(sum.hitRate == 0.5)
        #expect(sum.megabytesReadPerToken == 2)
        #expect(sum.summary(label: "Decode").hasPrefix("Decode: 4 tokens, hit rate 50.0%"))
    }
}
