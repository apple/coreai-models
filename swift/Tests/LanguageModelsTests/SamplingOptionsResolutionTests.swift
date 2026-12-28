// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import FoundationModels
import Testing

@testable import CoreAILanguageModels

@Suite("SamplingConfiguration.resolving")
struct SamplingOptionsResolutionTests {
    private let vlmBase = CoreAIVLMExecutor.defaultSampling

    private func resolve(
        _ options: GenerationOptions, base: SamplingConfiguration = .greedy, overrides: SamplingOverrides? = nil
    ) throws -> SamplingConfiguration {
        try SamplingConfiguration.resolving(options, base: base, overrides: overrides)
    }

    private func message(_ body: () throws -> SamplingConfiguration) -> String? {
        do {
            _ = try body()
            return nil
        } catch InferenceRuntimeError.invalidArgument(let message) {
            return message
        } catch {
            return "unexpected \(error)"
        }
    }

    @Test("Empty options keep the base")
    func emptyOptionsKeepBase() throws {
        #expect(try resolve(GenerationOptions()) == .greedy)
        #expect(try resolve(GenerationOptions(), base: vlmBase) == vlmBase)
    }

    @Test("Greedy ignores the temperature")
    func greedy() throws {
        let config = try resolve(GenerationOptions(samplingMode: .greedy, temperature: 0.7), base: vlmBase)
        #expect(config.temperature == 0)
        #expect(config.topK == nil)
        #expect(config.seed == nil)
    }

    @Test("Top-k with a seed")
    func randomTopK() throws {
        let config = try resolve(GenerationOptions(samplingMode: .random(top: 20, seed: 7)))
        #expect(config.temperature == 1)
        #expect(config.topK == 20)
        #expect(config.topP == nil)
        #expect(config.seed == 7)

        let warm = try resolve(GenerationOptions(samplingMode: .random(top: 20, seed: 7), temperature: 0.6))
        #expect(warm.temperature == 0.6)
        #expect(warm.topK == 20)
        #expect(warm.seed == 7)
    }

    @Test("Probability threshold becomes top-p")
    func randomProbabilityThreshold() throws {
        let config = try resolve(
            GenerationOptions(samplingMode: .random(probabilityThreshold: 0.95)), base: vlmBase)
        #expect(config.temperature == 1)
        #expect(config.topP == 0.95)
        #expect(config.topK == nil)
        #expect(config.seed == nil)
    }

    @Test("Temperature only")
    func temperatureOnly() throws {
        let config = try resolve(GenerationOptions(temperature: 0.8), base: vlmBase)
        #expect(config.temperature == 0.8)
        #expect(config.topK == nil)
        #expect(try resolve(GenerationOptions(temperature: 0)) == .greedy)
    }

    @Test("Overrides")
    func overridesApply() throws {
        let overrides = SamplingOverrides()
        #expect(try resolve(GenerationOptions(), overrides: overrides) == .greedy)

        overrides.presencePenalty = 0.5
        let greedy = try resolve(GenerationOptions(), overrides: overrides)
        #expect(greedy.temperature == 0)
        #expect(greedy.presencePenalty == 0.5)
        #expect(greedy.repetitionPenalty == nil)

        overrides.repetitionPenalty = 1.1
        overrides.repetitionPenaltyWindow = 64
        overrides.frequencyPenalty = 0.2
        let sampled = try resolve(
            GenerationOptions(samplingMode: .random(top: 20, seed: 1)), overrides: overrides)
        #expect(sampled.topK == 20)
        #expect(sampled.repetitionPenalty == 1.1)
        #expect(sampled.repetitionPenaltyWindow == 64)
        #expect(sampled.frequencyPenalty == 0.2)
        #expect(sampled.presencePenalty == 0.5)

        overrides.reset()
        #expect(try resolve(GenerationOptions(), overrides: overrides) == .greedy)
    }

    @Test("A repetition penalty changes what the VLM default picks")
    func vlmDefaultWithRepetitionPenalty() throws {
        let overrides = SamplingOverrides()
        overrides.repetitionPenalty = 1.3
        let config = try resolve(GenerationOptions(), base: vlmBase, overrides: overrides)
        // The engine normalizes the configuration before it samples.
        var logits: [Float16] = [2.0, 1.9, 0]
        #expect(config.normalized().cpuSampler(from: &logits, tokenHistory: [0]) == 1)
    }

    @Test("Out-of-range values throw")
    func outOfRangeThrows() {
        #expect(message { try resolve(GenerationOptions(samplingMode: .random(top: 0))) } == "topK must be > 0, got 0")
        #expect(
            message { try resolve(GenerationOptions(samplingMode: .random(probabilityThreshold: 1.5))) }
                == "topP must be in (0, 1], got 1.5")
        #expect(message { try resolve(GenerationOptions(temperature: -1)) } == "temperature must be >= 0, got -1.0")

        let overrides = SamplingOverrides()
        overrides.presencePenalty = 3
        #expect(
            message { try resolve(GenerationOptions(), overrides: overrides) }
                == "presencePenalty must be in [-2, 2], got 3.0")
        overrides.presencePenalty = nil
        overrides.repetitionPenalty = 0.5
        #expect(
            message { try resolve(GenerationOptions(), overrides: overrides) }
                == "repetitionPenalty must be >= 1, got 0.5")
    }

    @Test("Overrides are shared and thread-safe")
    func sharedAndConsistent() async {
        let overrides = SamplingOverrides()
        let alias = overrides
        alias.presencePenalty = 0.4
        #expect(overrides.presencePenalty == 0.4)

        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                for i in 0..<2_000 {
                    overrides.presencePenalty = Double(i % 2)
                }
            }
            group.addTask {
                for _ in 0..<2_000 {
                    let value = overrides.snapshot().presencePenalty
                    #expect(value == 0 || value == 1 || value == 0.4)
                }
            }
        }
    }
}
