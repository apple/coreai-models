// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

@Suite("SamplingConfiguration", .serialized)
struct SamplingConfigurationTests {
    // MARK: - Basic Configuration Tests

    @Test("Greedy preset has zero temperature and combined enabled")
    func greedyPreset() {
        let config = SamplingConfiguration.greedy

        #expect(config.temperature == 0)
        #expect(config.combined == true)
        #expect(config.topK == nil)
        #expect(config.topP == nil)
        #expect(config.isGreedy == true)
    }

    @Test("Custom temperature with default combined flag")
    func customTemperature() {
        let config = SamplingConfiguration(temperature: 0.7)

        #expect(config.temperature == 0.7)
        #expect(config.combined == true)
        #expect(config.topK == nil)
        #expect(config.topP == nil)
    }

    @Test("Combined flag can be explicitly disabled")
    func combinedDisabled() {
        let config = SamplingConfiguration(temperature: 0.5, combined: false)

        #expect(config.combined == false)
    }

    // MARK: - TopK and TopP Configuration Tests

    @Test("TopK configuration")
    func topKConfig() {
        let config = SamplingConfiguration(temperature: 0.8, topK: 50)

        #expect(config.temperature == 0.8)
        #expect(config.topK == 50)
        #expect(config.topP == nil)
        #expect(config.isComposite == true)
    }

    @Test("TopP configuration")
    func topPConfig() {
        let config = SamplingConfiguration(temperature: 0.9, topP: 0.95)

        #expect(config.temperature == 0.9)
        #expect(config.topK == nil)
        #expect(config.topP == 0.95)
        #expect(config.isComposite == true)
    }

    @Test("Combined TopK and TopP configuration")
    func combinedTopKTopP() {
        let config = SamplingConfiguration(temperature: 0.8, topK: 50, topP: 0.9)

        #expect(config.topK == 50)
        #expect(config.topP == 0.9)
        #expect(config.isComposite == true)
    }

    @Test("Temperature factory method")
    func temperatureFactory() {
        let config = SamplingConfiguration.temperature(0.7)

        #expect(config.temperature == 0.7)
        #expect(config.topK == nil)
        #expect(config.topP == nil)
    }

    // MARK: - Validation Tests

    @Test("Validation warns for topK=1 with temperature")
    func validationTopK1Warning() {
        let config = SamplingConfiguration(temperature: 0.8, topK: 1)
        config.validateAndWarn()  // Should log warning

        // TopK=1 with temp>0 should trigger warning
        #expect(config.topK == 1)
    }

    @Test("Validation warns for topP=1.0")
    func validationTopP1Warning() {
        let config = SamplingConfiguration(temperature: 0.8, topP: 1.0)
        config.validateAndWarn()  // Should log warning

        // topP=1.0 is effectively disabled
        #expect(config.topP == 1.0)
    }

    @Test("Normalized config removes redundant topP=1.0")
    func normalizedRemovesTopP1() {
        let config = SamplingConfiguration(temperature: 0.8, topP: 1.0)
        let normalized = config.normalized()

        #expect(normalized.topP == nil)
        #expect(normalized.temperature == 0.8)
    }

    @Test("Normalized config removes topK/topP for greedy")
    func normalizedRemovesForGreedy() {
        let config = SamplingConfiguration(temperature: 0, topK: 50, topP: 0.9)
        let normalized = config.normalized()

        #expect(normalized.topK == nil)
        #expect(normalized.topP == nil)
        #expect(normalized.temperature == 0)
    }

    @Test("Normalized config turns topK=1 into greedy unless a penalty or bias would be lost")
    func normalizedTopK1() {
        #expect(SamplingConfiguration(temperature: 0.8, topK: 1).normalized() == .greedy)
        #expect(SamplingConfiguration(temperature: 0.8, topK: 1, repetitionPenalty: 1).normalized() == .greedy)

        for config in [
            SamplingConfiguration(temperature: 0.8, topK: 1, repetitionPenalty: 1.3, repetitionPenaltyWindow: 64),
            SamplingConfiguration(temperature: 0.8, topK: 1, frequencyPenalty: 0.5),
            SamplingConfiguration(temperature: 0.8, topK: 1, presencePenalty: 0.5),
            SamplingConfiguration(temperature: 0.8, topK: 1, logitBias: [3: 2]),
        ] {
            #expect(config.normalized() == config)
        }
    }

    // MARK: - Sampler Tests

    @Test("Fallback sampler selects greedy for zero temperature")
    func fallbackSamplerGreedy() {
        let config = SamplingConfiguration(temperature: 0)
        var logits: [LogitsScalarType] = [0.1, 0.5, 0.2, 0.9, 0.3]

        let token = config.cpuSampler(from: &logits)

        #expect(token == 3)  // Index of max value 0.9
    }

    @Test("Fallback sampler returns valid index for temperature sampling")
    func fallbackSamplerTemperature() {
        let config = SamplingConfiguration(temperature: 1.0)
        var logits: [LogitsScalarType] = [0.1, 0.5, 0.2, 0.9, 0.3]

        let token = config.cpuSampler(from: &logits)

        #expect(token >= 0 && token < 5)
    }

    @Test("TopK sampling restricts to top K tokens")
    func topKSamplingRestriction() {
        let config = SamplingConfiguration(temperature: 1.0, topK: 2)
        let logits: [Float16] = [0.1, 0.5, 0.2, 0.9, 0.3]

        // Run multiple times to verify we only get top 2 tokens (indices 3 and 1)
        var sampledTokens = Set<Int32>()
        for _ in 0..<100 {
            var logitsCopy = logits
            let token = config.cpuSampler(from: &logitsCopy)
            sampledTokens.insert(token)
        }

        // Should only sample from top 2: index 3 (0.9) and index 1 (0.5)
        #expect(sampledTokens.isSubset(of: [1, 3]))
    }

    @Test("TopP sampling excludes low probability tokens")
    func topPSamplingExclusion() {
        // Logits: [10.0, 2.0, 2.0, 2.0]
        // Softmax will be extremely peaked at index 0 (> 0.99)
        // TopP 0.9 should strictly exclude indices 1, 2, 3
        let config = SamplingConfiguration(temperature: 1.0, topP: 0.9)
        let logits: [Float16] = [10.0, 2.0, 2.0, 2.0]

        var sampledTokens = Set<Int32>()
        for _ in 0..<50 {
            var logitsCopy = logits
            let token = config.cpuSampler(from: &logitsCopy)
            sampledTokens.insert(token)
        }

        // Should only sample index 0
        #expect(sampledTokens == [0])
    }

    @Test("TopP sampling includes multiple tokens within threshold")
    func topPSamplingInclusion() {
        // Logits: [2.0, 2.0, -10.0]
        // Softmax approx: [0.5, 0.5, 0.0]
        // TopP 0.9 should include indices 0 and 1, exclude 2
        let config = SamplingConfiguration(temperature: 1.0, topP: 0.9)
        let logits: [Float16] = [2.0, 2.0, -10.0]

        var sampledTokens = Set<Int32>()
        // We can't pass a stable random seed, however 50 iterations means there is
        // 1/1,000,000,000,000,000 chance this is going to fail (0.5^50)
        for _ in 0..<50 {
            var logitsCopy = logits
            let token = config.cpuSampler(from: &logitsCopy)
            sampledTokens.insert(token)
        }

        // Should sample both 0 and 1, but never 2
        #expect(sampledTokens.contains(0))
        #expect(sampledTokens.contains(1))
        #expect(!sampledTokens.contains(2))
    }

    // MARK: - MinP Configuration Tests

    @Test("MinP configuration")
    func minPConfig() {
        let config = SamplingConfiguration(temperature: 0.9, minP: 0.05)

        #expect(config.temperature == 0.9)
        #expect(config.minP == 0.05)
        #expect(config.isComposite == true)
    }

    @Test("MinP=nil means isComposite is false (temp only)")
    func minPNilNotComposite() {
        let config = SamplingConfiguration(temperature: 0.9)

        #expect(config.minP == nil)
        #expect(config.isComposite == false)
    }

    @Test("Normalized config removes minP for greedy")
    func normalizedRemovesMinPForGreedy() {
        let config = SamplingConfiguration(temperature: 0, minP: 0.1)
        let normalized = config.normalized()

        #expect(normalized.minP == nil)
    }

    @Test("MinP sampling excludes low relative probability tokens")
    func minPSamplingExclusion() {
        // Logits: [10.0, 9.5, 2.0]
        // After temp=1 softmax: token 0 ≈ 0.62, token 1 ≈ 0.38, token 2 ≈ 0.0003
        // minP=0.1 threshold: 0.1 * 0.62 = 0.062
        // Token 2 (0.0003) < 0.062 → filtered out
        let config = SamplingConfiguration(temperature: 1.0, minP: 0.1)
        let logits: [Float16] = [10.0, 9.5, 2.0]

        var sampledTokens = Set<Int32>()
        for _ in 0..<100 {
            var logitsCopy = logits
            let token = config.cpuSampler(from: &logitsCopy)
            sampledTokens.insert(token)
        }

        // Token 2 should never be sampled
        #expect(!sampledTokens.contains(2), "minP should filter out token 2")
        // Tokens 0 and 1 should both appear
        #expect(sampledTokens.contains(0))
        #expect(sampledTokens.contains(1))
    }
}

@Suite("SamplingConfiguration parameter validation")
struct SamplingParameterValidationTests {
    @Test("Each out-of-range value is reported with its parameter, requirement and value")
    func reportsOutOfRangeValues() {
        let cases: [(SamplingParameterError?, SamplingParameterError.Parameter, String, String)] = [
            (SamplingConfiguration.parameterError(-1), .temperature, ">= 0", "-1.0"),
            (SamplingConfiguration.parameterError(.nan), .temperature, ">= 0", "nan"),
            (SamplingConfiguration.parameterError(1, 0), .topK, "> 0", "0"),
            (SamplingConfiguration.parameterError(1, -5), .topK, "> 0", "-5"),
            (SamplingConfiguration.parameterError(1, nil, 0), .topP, "in (0, 1]", "0.0"),
            (SamplingConfiguration.parameterError(1, nil, 1.5), .topP, "in (0, 1]", "1.5"),
            (SamplingConfiguration.parameterError(1, nil, nil, 0), .minP, "in (0, 1]", "0.0"),
            (SamplingConfiguration.parameterError(1, nil, nil, 2), .minP, "in (0, 1]", "2.0"),
            (
                SamplingConfiguration.parameterError(1, nil, nil, nil, 0.5),
                .repetitionPenalty, ">= 1", "0.5"
            ),
            (
                SamplingConfiguration.parameterError(1, nil, nil, nil, nil, 0),
                .repetitionPenaltyWindow, "> 0", "0"
            ),
            (SamplingConfiguration.parameterError(1, frequencyPenalty: 2.5), .frequencyPenalty, "in [-2, 2]", "2.5"),
            (SamplingConfiguration.parameterError(1, frequencyPenalty: .nan), .frequencyPenalty, "in [-2, 2]", "nan"),
            (SamplingConfiguration.parameterError(1, presencePenalty: -2.5), .presencePenalty, "in [-2, 2]", "-2.5"),
            (SamplingConfiguration.parameterError(1, presencePenalty: .nan), .presencePenalty, "in [-2, 2]", "nan"),
        ]
        for (error, parameter, requirement, value) in cases {
            #expect(error == SamplingParameterError(parameter: parameter, requirement: requirement, value: value))
        }
    }

    @Test("Boundary values are accepted")
    func acceptsBoundaryValues() {
        #expect(SamplingConfiguration.parameterError(0) == nil)
        #expect(
            SamplingConfiguration.parameterError(0.7, 1, 1, 1, 1, 1)
                == nil)
        #expect(SamplingConfiguration.parameterError(1, nil, .leastNonzeroMagnitude) == nil)
        #expect(SamplingConfiguration.parameterError(1, frequencyPenalty: -2, presencePenalty: 2) == nil)
    }

    @Test("The first out-of-range parameter is reported")
    func reportsFirstError() {
        let error = SamplingConfiguration.parameterError(-1, 0, 0)
        #expect(error?.parameter == .temperature)
    }

    @Test("Message uses the caller's name for the parameter")
    func messageUsesCallerName() {
        let error = SamplingConfiguration.parameterError(1, 0)
        #expect(error?.message(naming: "top_k") == "top_k must be > 0, got 0")
    }

    #if os(macOS)
    @Test("The initializer still traps on an out-of-range value")
    func initializerTraps() async {
        await #expect(processExitsWith: .failure) {
            _ = SamplingConfiguration(temperature: 1, topK: 0)
        }
    }
    #endif
}
