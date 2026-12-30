// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared

/// A sampling configuration for controlling the randomness and diversity of token generation in language models.
///
/// Sampling parameters allow fine-tuning of the generation process to achieve different behaviors:
/// - **Temperature**: Controls overall randomness
/// - **TopK**: Limits vocabulary to K most likely tokens
/// - **TopP (nucleus)**: Limits vocabulary by cumulative probability threshold
/// - **MinP**: Limits vocabulary by minimum probability relative to the most likely token
///
/// ## Sampling Algorithm Order
/// When multiple parameters are set, they are applied in this order:
/// 1. Repetition penalty (logits modified based on token history)
/// 2. Temperature scaling (logits / temperature)
/// 3. MinP filtering (relative probability threshold)
/// 4. TopP filtering (cumulative probability cutoff)
/// 5. TopK filtering (hard limit on vocabulary)
/// 6. Softmax and multinomial sampling
///
/// ## Usage Example
/// ```swift
/// // Creative writing with high temperature
/// let creative = SamplingConfiguration(temperature: 0.8)
///
/// // Deterministic output
/// let deterministic = SamplingConfiguration.greedy
///
/// // TopK sampling for focused but varied output
/// let topK = SamplingConfiguration(temperature: 0.8, topK: 50)
///
/// // Nucleus (TopP) sampling
/// let nucleus = SamplingConfiguration(temperature: 0.9, topP: 0.95)
///
/// // MinP sampling (cheaper alternative to TopP)
/// let minP = SamplingConfiguration(temperature: 0.9, minP: 0.05)
///
/// // Combined TopK + TopP (recommended for best quality)
/// let combined = SamplingConfiguration(temperature: 0.8, topK: 50, topP: 0.9)
/// ```
public struct SamplingConfiguration: Sendable, Equatable, Hashable {
    /// Controls the randomness of token generation.
    ///
    /// - **0.0**: Deterministic output (always picks the most likely token)
    /// - **0.1-0.3**: Focused, coherent output with minimal creativity
    /// - **0.4-0.7**: Balanced creativity and coherence
    /// - **0.8-1.0**: High creativity, potentially less coherent
    /// - **>1.0**: Very random, often incoherent output
    ///
    /// Higher values make the output more random by flattening the probability distribution,
    /// while lower values make it more deterministic by sharpening the distribution.
    public let temperature: Double

    /// Top-K sampling: only consider the K most likely tokens.
    ///
    /// - **nil**: Consider all tokens (full vocabulary)
    /// - **1**: Effectively greedy (use temperature=0 instead for efficiency)
    /// - **40-50**: Common default for creative generation
    /// - **100+**: Minimal filtering, allows rare tokens
    ///
    /// TopK provides a hard limit on vocabulary size, preventing
    /// sampling of very unlikely tokens that could be nonsense.
    public let topK: Int?

    /// Top-P (nucleus) sampling: only consider tokens comprising the top P probability mass.
    ///
    /// - **nil**: No nucleus filtering
    /// - **0.9**: Common default (consider tokens in top 90% probability)
    /// - **0.95**: More permissive (top 95%)
    /// - **1.0**: Consider all tokens (equivalent to nil, no filtering)
    ///
    /// TopP provides adaptive vocabulary size based on the distribution.
    /// When the model is confident (one token dominates), vocabulary shrinks.
    /// When uncertain (flat distribution), vocabulary expands.
    public let topP: Double?

    /// Min-P sampling: only consider tokens whose probability is at least minP times
    /// the most likely token's probability.
    ///
    /// - **nil**: No min-P filtering
    /// - **0.05**: Common default (keep tokens with >= 5% of top token's probability)
    /// - **0.1**: More aggressive filtering
    /// - **0.01**: Very permissive
    ///
    /// MinP is a simpler, cheaper alternative to TopP that adapts to the distribution shape.
    /// When the model is confident, fewer tokens pass. When uncertain, more tokens pass.
    /// Unlike TopP, it does not require sorting — it operates as a simple threshold in logit space.
    public let minP: Double?

    // MARK: Penalties and logit bias

    /// Repetition penalty factor applied to tokens that appear in the generation history.
    ///
    /// - **nil** or **1.0**: No penalty (disabled)
    /// - **1.1–1.3**: Common range for reducing repetition
    /// - **>1.5**: Aggressive penalty, may hurt coherence
    ///
    /// For each token in recent history:
    /// - If logit > 0: divide by penalty
    /// - If logit < 0: multiply by penalty
    ///
    /// Applied before all other sampling steps (temperature, topK, topP, minP).
    public let repetitionPenalty: Double?

    /// How many recent tokens to consider for repetition penalty.
    ///
    /// - **nil**: All tokens in generation history
    /// - **64**: Only penalize tokens from the last 64 steps
    /// - **256**: Moderate window
    public let repetitionPenaltyWindow: Int?

    /// Additive penalty scaled by how many times a token has appeared in the recent history.
    ///
    /// - **nil** or **0**: No penalty (disabled)
    /// - **positive**: Discourages repetition; applied as `logit -= frequencyPenalty * count`
    /// - **negative**: Encourages repetition
    ///
    /// Valid range is [-2, 2]. Unlike `repetitionPenalty` (multiplicative, count-agnostic),
    /// this is additive and scales with occurrence count.
    public let frequencyPenalty: Double?

    /// Additive penalty applied once to any token that has appeared in the recent history.
    ///
    /// - **nil** or **0**: No penalty (disabled)
    /// - **positive**: Discourages reusing tokens already seen; applied as `logit -= presencePenalty`
    /// - **negative**: Encourages reuse
    ///
    /// Valid range is [-2, 2]. Independent of how many times the token appeared.
    public let presencePenalty: Double?

    /// Fixed additive bias per token id, applied to the logits before sampling.
    ///
    /// - **nil**: No bias
    /// - Keyed by token id; each entry adds `bias` to that token's logit (`logit += bias`)
    ///
    /// Typical values are in [-100, 100]; large magnitudes effectively force or ban a token.
    /// This is a static, request-level vector — it does not depend on generation history.
    public let logitBias: [Int32: Float]?

    // MARK: Execution options

    /// A boolean flag that requests the sampling operation be combined
    /// with logit inference.
    ///
    /// This is true by default, as the performance will be impacted by
    /// the additional synchronization point.
    ///
    /// Disabling the combined operation will allow more fine-grained
    /// instrumentation of discrete steps.
    public let combined: Bool

    /// Seed for reproducible sampling.
    ///
    /// - **nil**: The engine samples with the system generator; output is not reproducible.
    /// - **set**: Sampling uses a seeded, deterministic generator, so the same seed, prompt, and
    ///   logits reproduce the same tokens on repeated runs. This does not guarantee determinism
    ///   across machines or runtime environments.
    ///
    /// Each generation step derives its own generator from `(seed, step)`, so reproducibility
    /// does not depend on a running generator's stream position. It therefore survives prefix
    /// reuse, reset, and cancellation. Greedy sampling (temperature 0) is already deterministic
    /// and ignores this field.
    ///
    /// The GPU pipelined engine (`CoreAIPipelinedEngine`) does not support seeded sampling and
    /// throws if a request sets `seed`.
    public let seed: UInt64?

    /// The sampler implementation that serves this configuration.
    ///
    /// ``Backend/default`` uses the best known sampler for the engine (for the configuration and
    /// the model's vocabulary size), and ``Backend/reference`` for seeded generation, so seeded
    /// results are reproducible. Today the best known sampler happens to be ``ReferenceSampler``.
    ///
    /// - ``Backend/reference``: ``ReferenceSampler``, which defines the output distribution.
    /// - ``Backend/bnns``: ``BNNSGraphSampler``, the same distribution on BNNSGraph. It walks the
    ///   kept tokens in token-id order, so for the same random number it can pick a different token
    ///   than ``ReferenceSampler``; it can't be combined with `seed`. Rows it can't decide the way
    ///   ``ReferenceSampler`` does fall back to ``ReferenceSampler``.
    ///
    /// The backends are CPU samplers, for the sequential and static-shape engines. The GPU pipelined
    /// engine samples on the GPU and throws when a request names one.
    public let backend: Backend

    /// Sampler implementations. See ``SamplingConfiguration/backend``.
    public enum Backend: String, Sendable, Hashable, CaseIterable {
        /// The best known sampler for the engine; ``reference`` for seeded generation.
        case `default`
        /// ``ReferenceSampler``.
        case reference
        /// ``BNNSGraphSampler``. Unseeded requests only.
        case bnns
    }

    /// Creates a new sampling configuration with validation.
    ///
    /// - Parameters:
    ///   - temperature: The randomness factor for token generation. Must be >= 0.0.
    ///   - topK: Optional top-K limit. Must be > 0 if set.
    ///   - topP: Optional top-P threshold. Must be in (0, 1] if set.
    ///   - minP: Optional min-P threshold. Must be in (0, 1] if set.
    ///   - repetitionPenalty: Optional repetition penalty factor. Must be >= 1.0 if set.
    ///   - repetitionPenaltyWindow: Optional window size. Must be > 0 if set.
    ///   - combined: Whether to combine sampling with logit inference. Defaults to true.
    ///   - seed: Optional seed for reproducible sampling. Defaults to nil (system generator).
    ///   - frequencyPenalty: Optional additive count-scaled penalty. Must be in [-2, 2] if set.
    ///   - presencePenalty: Optional additive presence penalty. Must be in [-2, 2] if set.
    ///   - logitBias: Optional per-token-id additive bias applied before sampling.
    ///   - backend: The sampler implementation. Defaults to `.default`. `.bnns` can't be combined
    ///     with `seed`.
    public init(
        temperature: Double,
        topK: Int? = nil,
        topP: Double? = nil,
        minP: Double? = nil,
        repetitionPenalty: Double? = nil,
        repetitionPenaltyWindow: Int? = nil,
        combined: Bool = true,
        seed: UInt64? = nil,
        frequencyPenalty: Double? = nil,
        presencePenalty: Double? = nil,
        logitBias: [Int32: Float]? = nil,
        backend: Backend = .default
    ) {
        if let error = Self.parameterError(
            temperature, topK, topP, minP, repetitionPenalty, repetitionPenaltyWindow,
            frequencyPenalty: frequencyPenalty, presencePenalty: presencePenalty, seed: seed,
            backend: backend)
        {
            preconditionFailure(error.message(naming: error.parameter.rawValue))
        }

        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.repetitionPenaltyWindow = repetitionPenaltyWindow
        self.combined = combined
        self.seed = seed
        self.frequencyPenalty = frequencyPenalty
        self.presencePenalty = presencePenalty
        self.logitBias = logitBias
        self.backend = backend
    }

    /// The first out-of-range parameter, or nil. The initializer traps on the same checks.
    package static func parameterError(
        _ temperature: Double,
        _ topK: Int? = nil,
        _ topP: Double? = nil,
        _ minP: Double? = nil,
        _ repetitionPenalty: Double? = nil,
        _ repetitionPenaltyWindow: Int? = nil,
        frequencyPenalty: Double? = nil,
        presencePenalty: Double? = nil,
        seed: UInt64? = nil,
        backend: Backend = .default
    ) -> SamplingParameterError? {
        // Each check is written so NaN fails it.
        if !(temperature >= 0) {
            return SamplingParameterError(parameter: .temperature, requirement: ">= 0", value: "\(temperature)")
        }
        if let topK, !(topK > 0) {
            return SamplingParameterError(parameter: .topK, requirement: "> 0", value: "\(topK)")
        }
        if let topP, !(topP > 0 && topP <= 1) {
            return SamplingParameterError(parameter: .topP, requirement: "in (0, 1]", value: "\(topP)")
        }
        if let minP, !(minP > 0 && minP <= 1) {
            return SamplingParameterError(parameter: .minP, requirement: "in (0, 1]", value: "\(minP)")
        }
        if let repetitionPenalty, !(repetitionPenalty >= 1) {
            return SamplingParameterError(
                parameter: .repetitionPenalty, requirement: ">= 1", value: "\(repetitionPenalty)")
        }
        if let repetitionPenaltyWindow, !(repetitionPenaltyWindow > 0) {
            return SamplingParameterError(
                parameter: .repetitionPenaltyWindow, requirement: "> 0", value: "\(repetitionPenaltyWindow)")
        }
        if let frequencyPenalty, !(frequencyPenalty >= -2 && frequencyPenalty <= 2) {
            return SamplingParameterError(
                parameter: .frequencyPenalty, requirement: "in [-2, 2]", value: "\(frequencyPenalty)")
        }
        if let presencePenalty, !(presencePenalty >= -2 && presencePenalty <= 2) {
            return SamplingParameterError(
                parameter: .presencePenalty, requirement: "in [-2, 2]", value: "\(presencePenalty)")
        }
        // BNNSGraphSampler walks tokens in token-id order, so it can't reproduce seeded output.
        if seed != nil, backend == .bnns {
            return SamplingParameterError(
                parameter: .backend, requirement: "reference or default for seeded sampling", value: "bnns")
        }
        return nil
    }

    /// A predefined configuration for deterministic, greedy token generation.
    ///
    /// This configuration always selects the most likely token at each step,
    /// resulting in deterministic and reproducible output.
    ///
    /// Equivalent to `SamplingConfiguration(temperature: 0)`.
    public static let greedy = SamplingConfiguration(temperature: 0)

    /// Creates a temperature-only sampling configuration.
    ///
    /// - Parameter t: Temperature value (0 = greedy, higher = more random)
    /// - Returns: A sampling configuration with only temperature set
    public static func temperature(_ t: Double) -> SamplingConfiguration {
        SamplingConfiguration(temperature: t)
    }

    /// Whether this configuration uses greedy (argmax) sampling.
    ///
    /// True when temperature is 0, regardless of topK/topP settings.
    public var isGreedy: Bool {
        temperature == 0
    }

    /// Whether this configuration requires composite sampling (topK, topP, and/or minP).
    ///
    /// True when temperature > 0 and any of topK, topP, or minP is set.
    public var isComposite: Bool {
        temperature > 0 && (topK != nil || topP != nil || minP != nil)
    }

    /// Whether repetition penalty is active.
    public var needsRepetitionPenalty: Bool {
        guard let penalty = repetitionPenalty else { return false }
        return penalty > 1.0
    }

    /// Whether an additive frequency or presence penalty is active.
    public var needsAdditivePenalty: Bool {
        (frequencyPenalty ?? 0) != 0 || (presencePenalty ?? 0) != 0
    }

    /// Whether a per-token logit bias is active.
    public var needsLogitBias: Bool {
        guard let bias = logitBias else { return false }
        return !bias.isEmpty
    }

    /// Whether any logit modification beyond the multiplicative repetition penalty is active.
    public var needsAdditiveLogitProcessing: Bool {
        needsAdditivePenalty || needsLogitBias
    }

    /// Validates the configuration and returns warnings for potentially suboptimal settings.
    ///
    /// This method checks for:
    /// - topK=1 with temperature>0 (should use greedy instead)
    /// - topP=1.0 (effectively disabled, same as nil)
    /// - minP=1.0 (effectively greedy, should use temperature=0)
    /// - topK/topP/minP set with temperature=0 (ignored for greedy)
    ///
    /// - Returns: Array of warning messages, empty if configuration is optimal.
    private func validate() -> [String] {
        var warnings: [String] = []

        // Check for topK=1 with temperature > 0 (wasteful, should use greedy)
        if let k = topK, k == 1 && temperature > 0 {
            warnings.append(
                "topK=1 with temperature>0 is equivalent to greedy sampling but less efficient. "
                    + "Use temperature=0 for deterministic output."
            )
        }

        // Check for topP=1.0 (effectively disabled)
        if let p = topP, p == 1.0 {
            warnings.append(
                "topP=1.0 has no effect (considers all tokens). "
                    + "Remove topP or use a value < 1.0 for nucleus sampling."
            )
        }

        // Check for minP=1.0 (effectively greedy)
        if let m = minP, m == 1.0 {
            warnings.append(
                "minP=1.0 keeps only the single most-probable token. "
                    + "Use temperature=0 for deterministic output, or a smaller minP value."
            )
        }

        // Check for minP + topP together (unusual, may indicate confusion)
        if minP != nil && topP != nil {
            warnings.append(
                "Both minP and topP are set. They serve similar purposes (adaptive filtering). "
                    + "Both will apply (minP first, then topP), but typically only one is needed."
            )
        }

        // Check for topK/topP/minP with temperature=0 (ignored)
        if temperature == 0 && (topK != nil || topP != nil || minP != nil) {
            warnings.append(
                "topK/topP/minP are ignored when temperature=0 (greedy sampling). "
                    + "Set temperature>0 to enable filtering, or remove topK/topP/minP."
            )
        }

        return warnings
    }

    /// Validates the configuration and logs warnings to the console.
    ///
    /// Call this at configuration time to catch potentially suboptimal settings.
    public func validateAndWarn() {
        let warnings = validate()
        for warning in warnings {
            CLILogger.log("⚠️ SamplingConfiguration: \(warning)", component: "Sampling")
        }
    }

    /// Returns a normalized configuration with redundant settings removed.
    ///
    /// - topP=1.0 is replaced with nil (no effect)
    /// - topK/topP/minP are removed if temperature=0 (greedy ignores them)
    ///
    /// - Returns: A new configuration with redundant settings removed.
    public func normalized() -> SamplingConfiguration {
        // topK=1 with temperature>0 is equivalent to greedy — promote it, unless a repetition
        // penalty or additive logit processing (frequency/presence penalty or logit bias) is
        // configured, since the bare .greedy configuration would drop those fields.
        if let k = topK, k == 1, temperature > 0, !needsRepetitionPenalty, !needsAdditiveLogitProcessing {
            CLILogger.log(
                "⚠️ SamplingConfiguration: topK=1 normalized to greedy (temperature=0)",
                component: "Sampling")
            return SamplingConfiguration(temperature: 0, backend: backend)
        }

        let effectiveTopK: Int?
        let effectiveTopP: Double?
        let effectiveMinP: Double?

        if temperature == 0 {
            // Greedy ignores topK/topP/minP
            effectiveTopK = nil
            effectiveTopP = nil
            effectiveMinP = nil
        } else {
            effectiveTopK = topK
            // topP=1.0 is equivalent to nil
            effectiveTopP = (topP == 1.0) ? nil : topP
            effectiveMinP = minP
        }

        return SamplingConfiguration(
            temperature: temperature,
            topK: effectiveTopK,
            topP: effectiveTopP,
            minP: effectiveMinP,
            repetitionPenalty: repetitionPenalty,
            repetitionPenaltyWindow: repetitionPenaltyWindow,
            combined: combined,
            seed: seed,
            frequencyPenalty: frequencyPenalty,
            presencePenalty: presencePenalty,
            logitBias: logitBias,
            backend: backend
        )
    }
}

/// An out-of-range `SamplingConfiguration` parameter, from `SamplingConfiguration.parameterError`.
package struct SamplingParameterError: Error, Equatable, Sendable {
    package enum Parameter: String, Sendable {
        case temperature, topK, topP, minP, repetitionPenalty, repetitionPenaltyWindow
        case frequencyPenalty, presencePenalty, backend
    }

    package let parameter: Parameter
    /// The accepted values, such as `>= 0` or `in (0, 1]`.
    package let requirement: String
    /// The rejected value.
    package let value: String

    /// `<name> must be <requirement>, got <value>`, with the caller's name for the parameter.
    package func message(naming name: String) -> String {
        "\(name) must be \(requirement), got \(value)"
    }
}

extension SamplingConfiguration {
    /// Samples the next token on the CPU.
    ///
    /// Routes to the appropriate sampler based on configuration:
    /// - Temperature == 0: Greedy (argmax)
    /// - Otherwise: Composite sampler with Float32 internal math
    ///
    /// - Parameters:
    ///   - logits: Mutable array of Float16 logits. May be modified during sampling.
    ///   - step: Generation step index. Required when `seed` is set (each step derives its own
    ///     generator from `(seed, step)`); ignored otherwise.
    /// - Returns: The sampled token ID.
    public func cpuSampler(from logits: inout [LogitsScalarType], step: Int? = nil) -> Int32 {
        precondition(
            !needsRepetitionPenalty,
            "Use cpuSampler(from:tokenHistory:) when repetition penalty is configured"
        )
        // Frequency/presence penalties require token history; the logit bias does not, so it is
        // still honored on this history-free path.
        if needsLogitBias {
            AdditivePenaltyProcessor.applyLogitBias(to: &logits, logitBias: logitBias!)
        }
        return sampleToken(from: &logits, step: step)
    }

    /// Samples the next token with the logits processors applied first.
    ///
    /// Applies the model's final-logit soft cap (if given), then repetition penalty (if
    /// configured) based on token history, then delegates to the standard sampler pipeline.
    ///
    /// - Parameters:
    ///   - logits: Mutable array of Float16 logits. May be modified during sampling.
    ///   - tokenHistory: Recent token IDs for repetition penalty.
    ///   - step: Generation step index. Required when `seed` is set (each step derives its own
    ///     generator from `(seed, step)`); ignored otherwise.
    ///   - logitSoftcap: The model's final-logit soft cap, for models whose graph leaves it
    ///     out; see ``LogitSoftcapProcessor``.
    /// - Returns: The sampled token ID.
    public func cpuSampler(
        from logits: inout [LogitsScalarType],
        tokenHistory: some Collection<Int32>,
        step: Int? = nil,
        logitSoftcap: Double? = nil
    ) -> Int32 {
        if let logitSoftcap {
            LogitSoftcapProcessor.apply(to: &logits, cap: Float(logitSoftcap))
        }
        if needsRepetitionPenalty {
            let window = repetitionPenaltyWindow.map { min($0, tokenHistory.count) } ?? tokenHistory.count
            let recentTokens = tokenHistory.suffix(window)
            RepetitionPenaltyProcessor.apply(
                to: &logits,
                recentTokenIds: recentTokens,
                penalty: Float(repetitionPenalty!)
            )
        }
        if needsAdditiveLogitProcessing {
            let window = repetitionPenaltyWindow.map { min($0, tokenHistory.count) } ?? tokenHistory.count
            let recentTokens = tokenHistory.suffix(window)
            AdditivePenaltyProcessor.apply(
                to: &logits,
                recentTokenIds: recentTokens,
                frequencyPenalty: frequencyPenalty ?? 0,
                presencePenalty: presencePenalty ?? 0,
                logitBias: logitBias
            )
        }
        return sampleToken(from: &logits, step: step)
    }

    /// Samples a token from already-prepared logits (repetition penalty / masking, if any,
    /// applied by the caller), routing through the seed.
    ///
    /// With `seed` set, each step derives its own `SeededRandomNumberGenerator` from
    /// `(seed, step)`, so the sampled token is reproducible and independent of any running
    /// generator's stream position. With `seed` nil, the system generator is used. Greedy
    /// (temperature 0) is argmax and ignores the generator. Used by both `cpuSampler` and
    /// the constrained-decoding path so seeded sampling is reproducible everywhere.
    ///
    /// - Parameters:
    ///   - logits: Mutable array of Float16 logits. May be modified during sampling.
    ///   - step: Generation step index. Required when `seed` is set (each step derives its own
    ///     generator from `(seed, step)`); ignored otherwise.
    /// - Returns: The sampled token ID.
    public func sampleToken(from logits: inout [LogitsScalarType], step: Int?) -> Int32 {
        guard let seed else {
            switch resolvedBackend {
            case .bnns:
                return BNNSGraphSampler.sample(from: &logits, config: self)
            case .default, .reference:
                SamplerUsage.recordReference()
                return ReferenceSampler.sample(from: &logits, config: self)
            }
        }
        guard let step else {
            preconditionFailure("A generation step index is required when a sampling seed is set.")
        }
        var rng = CoreAIShared.SeededRandomNumberGenerator(seed: seed &+ UInt64(bitPattern: Int64(step)))
        SamplerUsage.recordReference()
        return ReferenceSampler.sample(from: &logits, config: self, using: &rng)
    }

    /// The backend selected for this configuration: `.default` resolved, and `.reference` for
    /// seeded requests. ``BNNSGraphSampler`` can still give individual rows to
    /// ``ReferenceSampler``; ``SamplerUsage`` counts which implementation sampled each token.
    public var resolvedBackend: Backend {
        if seed != nil {
            return .reference
        }
        switch backend {
        case .default, .reference:
            return .reference
        case .bnns:
            return .bnns
        }
    }

    /// The former name of ``cpuSampler(from:step:)``.
    @available(*, deprecated, renamed: "cpuSampler(from:step:)")
    public func fallbackSampler(from logits: inout [LogitsScalarType], step: Int? = nil) -> Int32 {
        cpuSampler(from: &logits, step: step)
    }

    /// The former name of ``cpuSampler(from:tokenHistory:step:logitSoftcap:)``.
    @available(*, deprecated, renamed: "cpuSampler(from:tokenHistory:step:logitSoftcap:)")
    public func fallbackSampler(
        from logits: inout [LogitsScalarType],
        tokenHistory: some Collection<Int32>,
        step: Int? = nil,
        logitSoftcap: Double? = nil
    ) -> Int32 {
        cpuSampler(from: &logits, tokenHistory: tokenHistory, step: step, logitSoftcap: logitSoftcap)
    }
}
