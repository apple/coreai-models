// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

/// `language.latent_reasoning` block of `metadata.json`: the special tokens and generation settings
/// of a bundle whose decoder alternates text mode with latent mode (its `latent_next` output fed back
/// as the next input embedding) and calls tools.
///
/// Defaults follow `hybrid_inference/run_batch.py` of the reference implementation (see
/// ``LatentReasoningDecoder``) where the bundle omits a field.
public struct LatentReasoningConfig: Codable, Sendable, Equatable {
    /// The only supported `decoder_inputs`: `main(input_ids, position_ids, latent_in, use_latent)`
    /// with `h0 = use_latent ? latent_in : embed(input_ids)`, and an id-only `prefill` graph.
    public static let idsOrLatentDecoderInputs = "ids_or_latent"

    /// How the decoder takes its step input (`decoder_inputs`); nil when the metadata omits it (an
    /// export that predates the field, which no engine runs).
    public var decoderInputs: String?
    public var latentOpenTokenId: Int32
    public var latentCloseTokenId: Int32
    public var thinkOpenTokenId: Int32
    public var thinkCloseTokenId: Int32
    public var eosTokenIds: [Int32]
    public var minLatentSteps: Int
    public var maxLatentSteps: Int
    /// Text tokens plus latent steps per trajectory.
    public var maxResponseTokens: Int
    /// Shared cap over python and search calls; nil for no cap.
    public var maxToolCalls: Int?
    public var maxPythonCalls: Int?
    public var maxSearchCalls: Int?
    /// End the trajectory with `tool_cap` once a cap is hit (reference `terminate_on_tool_cap`,
    /// which `run_batch.py` enables unless `--continue_on_tool_cap`).
    public var terminateOnToolCap: Bool
    public var maxTurns: Int
    public var toolStopTags: [String]
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var repetitionPenalty: Double
    /// Block `<think>` inside a think block and `</think>` outside one.
    public var thinkGuards: Bool
    /// End the trajectory as `invalid:fabricated_result` when the model writes `<result>` itself.
    public var rejectFabricatedResult: Bool
    public var systemPrompt: String

    public init(
        decoderInputs: String? = LatentReasoningConfig.idsOrLatentDecoderInputs,
        latentOpenTokenId: Int32,
        latentCloseTokenId: Int32,
        thinkOpenTokenId: Int32,
        thinkCloseTokenId: Int32,
        eosTokenIds: [Int32],
        minLatentSteps: Int = 4,
        maxLatentSteps: Int = 200,
        maxResponseTokens: Int = 4096,
        maxToolCalls: Int? = 5,
        maxPythonCalls: Int? = 5,
        maxSearchCalls: Int? = 5,
        terminateOnToolCap: Bool = true,
        maxTurns: Int = 30,
        toolStopTags: [String] = ["</python>", "</search>"],
        temperature: Double = 0.6,
        topP: Double = 0.95,
        topK: Int = 20,
        repetitionPenalty: Double = 1.1,
        thinkGuards: Bool = true,
        rejectFabricatedResult: Bool = true,
        systemPrompt: String = ""
    ) {
        self.decoderInputs = decoderInputs
        self.latentOpenTokenId = latentOpenTokenId
        self.latentCloseTokenId = latentCloseTokenId
        self.thinkOpenTokenId = thinkOpenTokenId
        self.thinkCloseTokenId = thinkCloseTokenId
        self.eosTokenIds = eosTokenIds
        self.minLatentSteps = minLatentSteps
        self.maxLatentSteps = maxLatentSteps
        self.maxResponseTokens = maxResponseTokens
        self.maxToolCalls = maxToolCalls
        self.maxPythonCalls = maxPythonCalls
        self.maxSearchCalls = maxSearchCalls
        self.terminateOnToolCap = terminateOnToolCap
        self.maxTurns = maxTurns
        self.toolStopTags = toolStopTags
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.thinkGuards = thinkGuards
        self.rejectFabricatedResult = rejectFabricatedResult
        self.systemPrompt = systemPrompt
    }

    enum CodingKeys: String, CodingKey, CaseIterable {
        case decoderInputs = "decoder_inputs"
        case latentOpenTokenId = "latent_open_token_id"
        case latentCloseTokenId = "latent_close_token_id"
        case thinkOpenTokenId = "think_open_token_id"
        case thinkCloseTokenId = "think_close_token_id"
        case eosTokenIds = "eos_token_ids"
        case minLatentSteps = "min_latent_steps"
        case maxLatentSteps = "max_latent_steps"
        case maxResponseTokens = "max_response_tokens"
        case maxToolCalls = "max_tool_calls"
        case maxPythonCalls = "max_python_calls"
        case maxSearchCalls = "max_search_calls"
        case terminateOnToolCap = "terminate_on_tool_cap"
        case maxTurns = "max_turns"
        case toolStopTags = "tool_stop_tags"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repetitionPenalty = "repetition_penalty"
        case thinkGuards = "think_guards"
        case rejectFabricatedResult = "reject_fabricated_result"
        case systemPrompt = "system_prompt"
    }

    public init(from decoder: Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            decoderInputs: try c.decodeIfPresent(String.self, forKey: .decoderInputs),
            latentOpenTokenId: try c.decode(Int32.self, forKey: .latentOpenTokenId),
            latentCloseTokenId: try c.decode(Int32.self, forKey: .latentCloseTokenId),
            thinkOpenTokenId: try c.decode(Int32.self, forKey: .thinkOpenTokenId),
            thinkCloseTokenId: try c.decode(Int32.self, forKey: .thinkCloseTokenId),
            eosTokenIds: try c.decode([Int32].self, forKey: .eosTokenIds),
            minLatentSteps: try c.decodeIfPresent(Int.self, forKey: .minLatentSteps) ?? 4,
            maxLatentSteps: try c.decodeIfPresent(Int.self, forKey: .maxLatentSteps) ?? 200,
            maxResponseTokens: try c.decodeIfPresent(Int.self, forKey: .maxResponseTokens) ?? 4096,
            maxToolCalls: try c.decodeIfPresent(Int.self, forKey: .maxToolCalls) ?? 5,
            maxPythonCalls: try c.decodeIfPresent(Int.self, forKey: .maxPythonCalls) ?? 5,
            maxSearchCalls: try c.decodeIfPresent(Int.self, forKey: .maxSearchCalls) ?? 5,
            terminateOnToolCap: try c.decodeIfPresent(Bool.self, forKey: .terminateOnToolCap) ?? true,
            maxTurns: try c.decodeIfPresent(Int.self, forKey: .maxTurns) ?? 30,
            toolStopTags: try c.decodeIfPresent([String].self, forKey: .toolStopTags) ?? ["</python>", "</search>"],
            temperature: try c.decodeIfPresent(Double.self, forKey: .temperature) ?? 0.6,
            topP: try c.decodeIfPresent(Double.self, forKey: .topP) ?? 0.95,
            topK: try c.decodeIfPresent(Int.self, forKey: .topK) ?? 20,
            repetitionPenalty: try c.decodeIfPresent(Double.self, forKey: .repetitionPenalty) ?? 1.1,
            thinkGuards: try c.decodeIfPresent(Bool.self, forKey: .thinkGuards) ?? true,
            rejectFabricatedResult: try c.decodeIfPresent(Bool.self, forKey: .rejectFabricatedResult) ?? true,
            systemPrompt: try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        )
    }

    /// Throws unless the decoder takes `ids_or_latent` inputs.
    public func requireSupportedDecoderInputs() throws {
        guard decoderInputs == Self.idsOrLatentDecoderInputs else {
            throw InferenceRuntimeError.invalidArgument(
                "language.latent_reasoning.decoder_inputs is \(decoderInputs.map { "'\($0)'" } ?? "missing"); "
                    + "only '\(Self.idsOrLatentDecoderInputs)' (main(input_ids, position_ids, latent_in, use_latent)) "
                    + "is supported. Re-export the bundle with `uv run coreai.llm.export hybridagent-8b-agentic`.")
        }
    }

    /// Throws `InferenceRuntimeError.invalidArgument`, naming the metadata key, for a value no
    /// trajectory can decode with: a special or EOS token id outside `0..<vocabSize`, negative latent
    /// bounds, a budget below 1, or sampling settings out of range (temperature < 0, top_k < 0,
    /// top_p ≤ 0, repetition_penalty ≤ 0).
    public func validate(vocabSize: Int) throws {
        func fail(_ key: String, _ message: String) -> InferenceRuntimeError {
            InferenceRuntimeError.invalidArgument("language.latent_reasoning.\(key) \(message)")
        }
        let ids: [(String, Int32)] = [
            ("latent_open_token_id", latentOpenTokenId), ("latent_close_token_id", latentCloseTokenId),
            ("think_open_token_id", thinkOpenTokenId), ("think_close_token_id", thinkCloseTokenId),
        ]
        for (key, id) in ids + eosTokenIds.map({ ("eos_token_ids", $0) }) where id < 0 || Int(id) >= vocabSize {
            throw fail(key, "has id \(id), outside the vocabulary of \(vocabSize)")
        }
        let int32Max = Int(Int32.max)
        guard (0...int32Max).contains(minLatentSteps) else {
            throw fail("min_latent_steps", "must be in 0...\(int32Max), got \(minLatentSteps)")
        }
        guard (0...int32Max).contains(maxLatentSteps) else {
            throw fail("max_latent_steps", "must be in 0...\(int32Max) (0 for no cap), got \(maxLatentSteps)")
        }
        guard (1...int32Max).contains(maxResponseTokens) else {
            throw fail("max_response_tokens", "must be in 1...\(int32Max), got \(maxResponseTokens)")
        }
        guard temperature.isFinite, temperature >= 0 else {
            throw fail("temperature", "must be >= 0, got \(temperature)")
        }
        guard topK >= 0 else { throw fail("top_k", "must be >= 0 (0 for no top-k), got \(topK)") }
        guard topP > 0 else { throw fail("top_p", "must be > 0, got \(topP)") }
        guard repetitionPenalty > 0 else {
            throw fail("repetition_penalty", "must be > 0, got \(repetitionPenalty)")
        }
    }
}
