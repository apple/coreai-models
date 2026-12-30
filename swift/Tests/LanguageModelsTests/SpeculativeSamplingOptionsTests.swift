// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

/// A sampling configuration handed to the speculative decoder is applied or refused, never dropped.
@Suite("Speculative decoding sampling options")
struct SpeculativeSamplingOptionsTests {
    private let target = HashEngine(model: HashModel(vocab: 40, levels: 4, salt: 5))

    private var decoder: SpeculativeDecoder {
        SpeculativeDecoder(
            draft: HashEngine(model: HashModel(vocab: 40, levels: 4, salt: 6)), target: target,
            numDraftTokens: 4)
    }

    private func generate(_ sampling: SamplingConfiguration) async throws -> [Int32] {
        var got: [Int32] = []
        _ = try await decoder.generate(
            promptTokens: [1, 2, 3], maxNewTokens: 60, stopTokenIds: [], sampling: sampling,
            onToken: { got.append($0) })
        return got
    }

    @Test(
        "An option that would be dropped is refused by name, before anything is prefilled",
        arguments: [
            (SamplingConfiguration(temperature: 0.7, topK: 40), "topK"),
            (SamplingConfiguration(temperature: 0.7, topP: 0.9), "topP"),
            (SamplingConfiguration(temperature: 0.7, minP: 0.05), "minP"),
            (SamplingConfiguration(temperature: 0.7, repetitionPenalty: 1.3), "repetitionPenalty"),
            (SamplingConfiguration(temperature: 0, repetitionPenalty: 1.3), "repetitionPenalty"),
            (SamplingConfiguration(temperature: 0, frequencyPenalty: 0.5), "frequencyPenalty"),
            (SamplingConfiguration(temperature: 0, presencePenalty: -0.5), "presencePenalty"),
            (SamplingConfiguration(temperature: 0, logitBias: [3: 5]), "logitBias"),
            (SamplingConfiguration(temperature: 0.7, backend: .bnns), "the 'bnns' sampler backend"),
            (SamplingConfiguration(temperature: 0.7, topK: 40, minP: 0.05), "topK, minP"),
        ])
    func droppedOptionsAreRefused(sampling: SamplingConfiguration, name: String) async throws {
        do {
            _ = try await generate(sampling)
            Issue.record("\(name) should be refused")
        } catch InferenceRuntimeError.requestRefused(let message) {
            #expect(message.contains("does not support \(name) "), "\(message)")
        }
        #expect(target.processedTokenCount == 0)
    }

    @Test("Greedy output is the target's own, also with options that have no effect on it")
    func greedy() async throws {
        let plain = plainGreedy(model: target.model, prompt: [1, 2, 3], maxNew: 60, stops: [])
        #expect(try await generate(.greedy) == plain)
        #expect(
            try await generate(
                SamplingConfiguration(
                    temperature: 0, topK: 40, topP: 0.9, minP: 0.05, repetitionPenalty: 1, seed: 7,
                    frequencyPenalty: 0, presencePenalty: 0, logitBias: [:], backend: .reference)) == plain)
    }

    @Test("Sampling uses the configuration's temperature and seed")
    func sampling() async throws {
        let sampled = try await generate(SamplingConfiguration(temperature: 0.7, topP: 1, seed: 7))
        var expected: [Int32] = []
        _ = try await decoder.generateSampling(
            promptTokens: [1, 2, 3], maxNewTokens: 60, stopTokenIds: [], temperature: 0.7, seed: 7,
            onToken: { expected.append($0) })
        #expect(sampled == expected)
        #expect(try await generate(SamplingConfiguration(temperature: 0.7, seed: 8)) != sampled)
        #expect(try await generate(SamplingConfiguration(temperature: 2, seed: 7)) != sampled)
    }
}
