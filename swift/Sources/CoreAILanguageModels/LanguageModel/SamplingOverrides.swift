// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import FoundationModels
import Synchronization

/// A set of optional overrides for sampling options that `GenerationOptions` does not have.
///
/// Shared by every copy of a model. A `nil` value keeps the model's default.
///
/// ```swift
/// model.samplingOverrides.presencePenalty = 0.5
/// ```
public final class SamplingOverrides: Sendable {
    struct Values: Sendable, Equatable {
        var repetitionPenalty: Double?
        var repetitionPenaltyWindow: Int?
        var frequencyPenalty: Double?
        var presencePenalty: Double?
    }

    private let values = Mutex(Values())

    public init() {}

    /// See ``SamplingConfiguration/repetitionPenalty``.
    public var repetitionPenalty: Double? {
        get { values.withLock { $0.repetitionPenalty } }
        set { values.withLock { $0.repetitionPenalty = newValue } }
    }

    /// See ``SamplingConfiguration/repetitionPenaltyWindow``.
    public var repetitionPenaltyWindow: Int? {
        get { values.withLock { $0.repetitionPenaltyWindow } }
        set { values.withLock { $0.repetitionPenaltyWindow = newValue } }
    }

    /// See ``SamplingConfiguration/frequencyPenalty``.
    public var frequencyPenalty: Double? {
        get { values.withLock { $0.frequencyPenalty } }
        set { values.withLock { $0.frequencyPenalty = newValue } }
    }

    /// See ``SamplingConfiguration/presencePenalty``.
    public var presencePenalty: Double? {
        get { values.withLock { $0.presencePenalty } }
        set { values.withLock { $0.presencePenalty = newValue } }
    }

    /// Clears all overrides.
    public func reset() {
        values.withLock { $0 = Values() }
    }

    /// All overrides, read under one lock.
    func snapshot() -> Values {
        values.withLock { $0 }
    }
}

extension SamplingConfiguration {
    /// The sampling configuration for a FoundationModels request: `base` with the request's sampling
    /// mode and temperature, then `overrides`, applied.
    ///
    /// - Throws: ``InferenceRuntimeError/invalidArgument(_:)`` for an out-of-range value or an
    ///   unknown sampling mode.
    static func resolving(
        _ options: GenerationOptions,
        base: SamplingConfiguration,
        overrides: SamplingOverrides? = nil
    ) throws -> SamplingConfiguration {
        var temperature = options.temperature ?? base.temperature
        var topK = base.topK
        var topP = base.topP
        var minP = base.minP
        var seed = base.seed

        if let mode = options.samplingMode {
            switch mode.kind {
            case .greedy:
                temperature = 0
                (topK, topP, minP, seed) = (nil, nil, nil, nil)
            case .randomTopK(let k, let modeSeed):
                temperature = options.temperature ?? (base.temperature > 0 ? base.temperature : 1)
                (topK, topP, minP, seed) = (k, nil, nil, modeSeed)
            case .randomProbabilityThreshold(let threshold, let modeSeed):
                temperature = options.temperature ?? (base.temperature > 0 ? base.temperature : 1)
                (topK, topP, minP, seed) = (nil, threshold, nil, modeSeed)
            @unknown default:
                throw InferenceRuntimeError.invalidArgument("unsupported sampling mode \(mode.kind)")
            }
        } else if options.temperature != nil {
            (topK, topP, minP) = (nil, nil, nil)
        }

        let set = overrides?.snapshot() ?? SamplingOverrides.Values()
        let repetitionPenalty = set.repetitionPenalty ?? base.repetitionPenalty
        let repetitionPenaltyWindow = set.repetitionPenaltyWindow ?? base.repetitionPenaltyWindow
        let frequencyPenalty = set.frequencyPenalty ?? base.frequencyPenalty
        let presencePenalty = set.presencePenalty ?? base.presencePenalty
        // The initializer traps on invalid values, so check first.
        if let error = parameterError(
            temperature, topK, topP, minP, repetitionPenalty, repetitionPenaltyWindow,
            frequencyPenalty: frequencyPenalty, presencePenalty: presencePenalty, seed: seed,
            backend: base.backend)
        {
            throw InferenceRuntimeError.invalidArgument(error.message(naming: error.parameter.rawValue))
        }
        return SamplingConfiguration(
            temperature: temperature,
            topK: topK,
            topP: topP,
            minP: minP,
            repetitionPenalty: repetitionPenalty,
            repetitionPenaltyWindow: repetitionPenaltyWindow,
            combined: base.combined,
            seed: seed,
            frequencyPenalty: frequencyPenalty,
            presencePenalty: presencePenalty,
            logitBias: base.logitBias,
            backend: base.backend
        )
    }
}
