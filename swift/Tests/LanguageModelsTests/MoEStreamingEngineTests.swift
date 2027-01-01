// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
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

        try Data(#"{"programs": [{"asset": "model_0.aimodel"}]}"#.utf8).write(to: manifest)
        #expect(try MoEStreamingEngine.manifest(besides: model)?.expertFormat == nil)
        #expect(MoEStreamingEngine.ExpertFormat.int4Affine.int4Encoding == nil)

        try Data(#"{"programs": [{"asset": "model_0.aimodel"}], "expert_format": "int3"}"#.utf8).write(to: manifest)
        #expect(throws: DecodingError.self) { try MoEStreamingEngine.manifest(besides: model) }
    }

    @Test("The default options keep a host cache, so their prefetch and fill-ahead take effect")
    func defaultOptionsAreCoherent() throws {
        let options = ExpertStreamingOptions()
        #expect(options.cacheBytes > 0)
        #expect(options.prefetch && options.fillAhead && options.inputSets >= 2)
        try options.validate()
    }

    @Test("Options that no engine can use are rejected, whichever initializer or field set them")
    func optionsValidate() throws {
        try ExpertStreamingOptions(cacheBytes: 0, inputSets: 0).validate()
        #expect(throws: InferenceRuntimeError.self) { try ExpertStreamingOptions(cacheBytes: -1).validate() }
        var options = ExpertStreamingOptions()
        options.inputSets = -1
        #expect(throws: InferenceRuntimeError.self) { try options.validate() }
    }

    @Test("Logits shorter than the vocabulary throw instead of trapping")
    func shortLogitsThrow() throws {
        var logits = [LogitsScalarType](repeating: 0, count: 4)
        var array = NDArray(shape: [1, 4], scalarType: .float16)
        fillNDArray(&array, as: LogitsScalarType.self, count: 4) { LogitsScalarType(Float($0)) }
        try MoEStreamingEngine.copyLogits(array, into: &logits)
        #expect(logits == [0, 1, 2, 3])
        var wide = [LogitsScalarType](repeating: 0, count: 5)
        #expect(throws: InferenceRuntimeError.self) { try MoEStreamingEngine.copyLogits(array, into: &wide) }
    }

    @Test("The expert memory line shows small sizes as they are, not rounded to 0 MB")
    func memorySummary() {
        let line = MoEStreamingEngine.expertMemorySummary(inputBytes: 300_000, cacheBytes: 0, slotsPerLayer: 0)
        #expect(line.contains("300"))
        #expect(!line.contains("0 MB"))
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
