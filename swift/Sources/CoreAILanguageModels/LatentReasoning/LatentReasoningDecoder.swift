// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import FoundationModels
import Metal

/// Tokenizer operations the latent-reasoning state machine needs.
package protocol LatentReasoningTextCodec: Sendable {
    /// Decodes with special tokens kept (`skip_special_tokens=False`).
    func decode(_ tokens: [Int32]) -> String
    /// Encodes without special tokens (`add_special_tokens=False`).
    func encode(_ text: String) -> [Int32]
}

/// Streamed progress of a trajectory.
package enum LatentReasoningEvent: Sendable, Equatable {
    /// Newly decoded model text.
    case text(String)
    /// A latent span closed after `steps` latent steps; `forced` when `max_latent_steps` ended it.
    case latentSpan(steps: Int, forced: Bool)
    /// A tool observation fed back to the model, `<result>…</result>`.
    case observation(String)
}

/// Debug-only teacher forcing (`llm-runner --replay-trajectory`): at each decision the decoder
/// reports what it would do and applies the hook's answer (a reference trajectory's) instead.
/// Unset in normal decoding.
package protocol LatentReasoningReplay: AnyObject {
    /// Text step: `ours` is the sampler's pick from `logits` (repetition penalty and mask applied),
    /// `rawLogits` the model's. Returns the token to feed, or nil to end the trajectory
    /// (`replay_end`).
    func textToken(ours: Int32, logits: [LogitsScalarType], rawLogits: [LogitsScalarType]) -> Int32?
    /// Latent step with `stepsInSpan` vectors injected: `ours` is our exit decision (nil stay,
    /// `true` forced, `false` anchor) from `readout`, the argmax of `logits`. Returns the decision to apply.
    func latentExit(ours: Bool?, stepsInSpan: Int, readout: Int32, logits: [LogitsScalarType]) -> Bool?
    /// After a text token that may close a tool call: `ours` is the stop tag our detector found.
    /// Returns the stop tag to act on.
    func toolStopTag(ours: String?) -> String?
    /// Observation `resultText` and our tokenization of it. Returns the tokens to feed.
    func observationTokens(resultText: String, ours: [Int32]) -> [Int32]
}

/// Outcome of one trajectory; the JSON shape of `llm-runner --trace-json-output`.
public struct LatentReasoningResult: Codable, Sendable, Equatable {
    /// The trajectory with tool results inlined and each latent span rendered as
    /// `<latent>[N latent steps]</latent>`.
    public var output: String
    /// `eos`, `budget`, `tool_cap`, `max_turns`, or `invalid:<reason>`.
    public var endReason: String
    /// Sampled text tokens.
    public var textTokens: Int
    public var latentSteps: Int
    public var latentSpans: Int
    public var anchorExits: Int
    public var forcedExits: Int
    public var pythonCalls: Int
    public var searchCalls: Int
    public var toolRequests: Int
    /// Text tokens plus latent-mode steps (the budget counter of the reference).
    public var generationSteps: Int
    public var turns: Int
    public var wallTimeS: Double
    /// Single-position forwards (text, latent, and anchor-exit steps) per second. Synchronous
    /// backend: each timed from its encode to the end of its GPU sampling / exit readout. Pipelined
    /// backend: the steps of each run over the time between the completions of its first and last
    /// step.
    public var decodeStepsPerS: Double
    public var seed: UInt64
    /// Latent vectors injected per span, in order; sums to `latentSteps`. A span still open when
    /// the trajectory ends is included.
    public var latentSpanSteps: [Int]
    /// How each span of `latentSpanSteps` ended: `anchor`, `max_steps`, or, for a span still open
    /// at the end, the trajectory's `end_reason`.
    public var latentSpanExits: [String]
    /// Path of the raw float16 dump of the injected latent vectors (`--dump-latents`), or nil.
    public var latentDump: String?

    enum CodingKeys: String, CodingKey {
        case output
        case endReason = "end_reason"
        case textTokens = "text_tokens"
        case latentSteps = "latent_steps"
        case latentSpans = "latent_spans"
        case anchorExits = "anchor_exits"
        case forcedExits = "forced_exits"
        case pythonCalls = "python_calls"
        case searchCalls = "search_calls"
        case toolRequests = "tool_requests"
        case generationSteps = "generation_steps"
        case turns
        case wallTimeS = "wall_time_s"
        case decodeStepsPerS = "decode_steps_per_s"
        case seed
        case latentSpanSteps = "latent_span_steps"
        case latentSpanExits = "latent_span_exits"
        case latentDump = "latent_dump"
    }

    /// Writes every key, `latent_dump` as null when there is no dump.
    public func encode(to encoder: Swift.Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(output, forKey: .output)
        try c.encode(endReason, forKey: .endReason)
        try c.encode(textTokens, forKey: .textTokens)
        try c.encode(latentSteps, forKey: .latentSteps)
        try c.encode(latentSpans, forKey: .latentSpans)
        try c.encode(anchorExits, forKey: .anchorExits)
        try c.encode(forcedExits, forKey: .forcedExits)
        try c.encode(pythonCalls, forKey: .pythonCalls)
        try c.encode(searchCalls, forKey: .searchCalls)
        try c.encode(toolRequests, forKey: .toolRequests)
        try c.encode(generationSteps, forKey: .generationSteps)
        try c.encode(turns, forKey: .turns)
        try c.encode(wallTimeS, forKey: .wallTimeS)
        try c.encode(decodeStepsPerS, forKey: .decodeStepsPerS)
        try c.encode(seed, forKey: .seed)
        try c.encode(latentSpanSteps, forKey: .latentSpanSteps)
        try c.encode(latentSpanExits, forKey: .latentSpanExits)
        try c.encode(latentDump, forKey: .latentDump)
    }
}

/// One latent-reasoning trajectory over a persistent KV cache: the single-row port of the reference
/// implementation's `HybridGenerationEngine` (togethercomputer/HybridAgent, `hybrid_agent/engine.py`).
///
/// Text mode (DECODE) samples tokens under mode-dependent masks until `<latent>`; latent mode feeds
/// the decoder's `latent_next` back as the next input embedding until the exit readout (argmax of
/// the current logits) is `</latent>` after `min_latent_steps`, or `max_latent_steps` forces the
/// exit; a closing tool tag pauses the row (IDLE) for the tool, whose `<result>` observation is fed
/// back (FEED) to start the next turn.
///
/// Tools are FoundationModels `Tool`s (`LatentReasoningTool`), called by tag: `<python>code</python>`
/// calls the tool named `python` with `{"code": code}` and `<search>query</search>` the tool named
/// `search` with `{"query": query}` (``toolArgumentNames``). The tool's output is the observation
/// body; a thrown error becomes `Tool execution failed: <error>` and a tag with no registered tool
/// `Tool execution failed: Tool '<tag>' is not registered`, the reference executor's texts. Tool
/// policy (call caps, repeated-search notices) stays in the decoder.
///
/// Each step's sampling and exit readout run on the GPU in the reference's order: repetition penalty
/// over every token id in the context (`LatentPresenceBuffer`), the mode's blocked tokens masked,
/// then temperature, top-k, and top-p with one uniform draw per text step from a
/// `SeededRandomNumberGenerator`; the exit readout is the argmax of the raw logits. Two backends:
///
/// - **Synchronous** (`LatentReasoningStepper`): `LatentControlGraph` reads each step's logits and
///   the decoder waits for its readout before it encodes the next step.
/// - **Pipelined** (`LatentReasoningPipeline`): the state machine of a step also runs on the GPU
///   (`LatentPipelineControlGraph`), which writes the next step's inputs itself; the decoder replays
///   each step from its readout (and checks the GPU's state against its own), and stops the pipeline
///   at EOS, a tool call, a fabricated result, or the budget. The i-th text step takes the i-th draw
///   either way, so a seed gives the same trajectory on both.
package final class LatentReasoningDecoder {
    package enum Mode: Equatable { case decode, latent, feed, idle, done }

    private enum Backend {
        case synchronous(any LatentReasoningStepper, LatentControlGraph)
        case pipelined(any LatentReasoningPipeline)
    }

    private let config: LatentReasoningConfig
    private let backend: Backend
    private let codec: any LatentReasoningTextCodec
    private let tools: [String: LatentReasoningTool]
    private let sampling: LatentControlGraph.Configuration
    private let presence: LatentPresenceBuffer
    private let seed: UInt64
    private let eosIds: Set<Int32>
    /// Tool stop tags (and `<result>` when fabricated results are rejected) as UTF-8, and the
    /// longest one's length minus one: the bytes a match can straddle between tokens.
    private let markers: [[UInt8]]
    private let markerCarry: Int

    // Row state
    package private(set) var mode: Mode = .decode
    private var inThink = false
    private var latentStepsInSpan = 0
    private var generatedIds: [Int32] = []
    private var textIdsSinceResume: [Int32] = []
    /// Last `markerCarry` bytes of the text since resume, and the markers completed in it with the
    /// `textIdsSinceResume` count at completion (the reference's 50-token tail, incrementally).
    private var markerTail: [UInt8] = []
    private var markersSinceResume: [(marker: String, at: Int)] = []
    private var generationSteps = 0
    private var textTokens = 0
    private var latentStepsTotal = 0
    private var latentSpansOpened = 0
    private var anchorExits = 0
    private var forcedExits = 0
    private var turnCount = 1
    private var pythonCalls = 0
    private var searchCalls = 0
    private var toolRequests = 0
    private var searchQueryHistory: Set<String> = []
    private var pendingTool: (tag: String, content: String)?
    private var endReason = ""

    // Output rendering
    private var output = ""
    private var pendingTextIds: [Int32] = []
    private var onEvent: (LatentReasoningEvent) -> Void = { _ in }
    private var spanSteps: [Int] = []
    private var spanExits: [String] = []

    /// Called with each `latent_next` vector fed back as the next input in latent mode, in order
    /// across spans (not the `</latent>` exit step).
    package var onLatentInjected: (([Float16]) -> Void)?
    /// Debug-only teacher forcing; nil in normal decoding.
    package var replay: (any LatentReasoningReplay)?

    // Timing
    private var singleStepCount = 0
    private var singleStepSeconds = 0.0
    /// Start of the last timed step; it ends when its control readout returns.
    private var pendingStepStart: ContinuousClock.Instant?

    /// A decoder on the synchronous backend.
    package convenience init(
        config: LatentReasoningConfig,
        stepper: any LatentReasoningStepper,
        codec: any LatentReasoningTextCodec,
        tools: [LatentReasoningTool],
        seed: UInt64
    ) throws {
        try config.validate(vocabSize: stepper.vocabSize)
        let control = try LatentControlGraph(
            device: stepper.commandQueue.device,
            configuration: LatentControlGraph.Configuration(config, vocabSize: stepper.vocabSize))
        try self.init(
            config: config, backend: .synchronous(stepper, control), queue: stepper.commandQueue,
            vocabSize: stepper.vocabSize, codec: codec, tools: tools, seed: seed)
    }

    /// A decoder on the pipelined backend; `pipeline`'s control graph must be built from `config`.
    /// Teacher forcing (`replay`) and `onLatentInjected` need the synchronous backend.
    package convenience init(
        config: LatentReasoningConfig,
        pipeline: any LatentReasoningPipeline,
        codec: any LatentReasoningTextCodec,
        tools: [LatentReasoningTool],
        seed: UInt64
    ) throws {
        try config.validate(vocabSize: pipeline.vocabSize)
        try self.init(
            config: config, backend: .pipelined(pipeline), queue: pipeline.commandQueue, vocabSize: pipeline.vocabSize,
            codec: codec, tools: tools, seed: seed)
    }

    private init(
        config: LatentReasoningConfig, backend: Backend, queue: MTLCommandQueue, vocabSize: Int,
        codec: any LatentReasoningTextCodec, tools: [LatentReasoningTool], seed: UInt64
    ) throws {
        self.config = config
        self.backend = backend
        self.codec = codec
        self.tools = Dictionary(tools.map { ($0.name, $0) }, uniquingKeysWith: { _, last in last })
        self.seed = seed
        self.eosIds = Set(config.eosTokenIds)
        self.sampling = LatentControlGraph.Configuration(config, vocabSize: vocabSize)
        self.presence = try LatentPresenceBuffer(
            device: queue.device, vocabSize: vocabSize, penalty: Float(config.repetitionPenalty))
        let markers = (config.rejectFabricatedResult ? ["<result>"] : []) + config.toolStopTags
        self.markers = markers.map { Array($0.utf8) }
        self.markerCarry = max(0, (self.markers.map(\.count).max() ?? 1) - 1)
    }

    /// Both backends fail on an observation that encodes to no tokens: nothing would be fed, and
    /// the next text step would sample from the tool-closing token's logits again.
    static let emptyObservation = InferenceRuntimeError.invalidState(
        "the observation encoded to no tokens; nothing to feed")

    /// Token IDs that text mode never samples, inside or outside a think block.
    package func blockedTokens(inThink: Bool) -> Set<Int32> {
        inThink ? sampling.blockedInThink : sampling.blockedOutOfThink
    }

    /// Runs one trajectory from the chat-formatted prompt tokens. `promptEndsInThink` is whether
    /// the prompt text (trailing newlines stripped) ends with `<think>`.
    package func run(
        promptTokens: [Int32], promptEndsInThink: Bool,
        onEvent: @escaping (LatentReasoningEvent) -> Void = { _ in }
    ) async throws -> LatentReasoningResult {
        let start = ContinuousClock.now
        self.onEvent = onEvent
        presence.reset(to: promptTokens)
        resetMarkers()
        inThink = promptEndsInThink
        switch backend {
        case .synchronous(let stepper, let control):
            try await runSynchronous(stepper, control, promptTokens: promptTokens)
        case .pipelined(let pipeline):
            try await runPipelined(pipeline, promptTokens: promptTokens)
        }
        flushText(force: true)
        if mode == .done && latentSpansOpened > spanSteps.count {
            // A span still open at the end (budget): count its injected vectors too.
            spanSteps.append(latentStepsInSpan)
            spanExits.append(endReason.isEmpty ? "budget" : endReason)
        }

        let wall = (ContinuousClock.now - start).inSeconds
        return LatentReasoningResult(
            output: output, endReason: endReason, textTokens: textTokens, latentSteps: latentStepsTotal,
            latentSpans: latentSpansOpened, anchorExits: anchorExits, forcedExits: forcedExits,
            pythonCalls: pythonCalls, searchCalls: searchCalls, toolRequests: toolRequests,
            generationSteps: generationSteps, turns: turnCount, wallTimeS: wall,
            decodeStepsPerS: singleStepSeconds > 0 ? Double(singleStepCount) / singleStepSeconds : 0,
            seed: seed, latentSpanSteps: spanSteps, latentSpanExits: spanExits, latentDump: nil)
    }

    // MARK: - Synchronous backend

    private func runSynchronous(
        _ stepper: any LatentReasoningStepper, _ control: LatentControlGraph, promptTokens: [Int32]
    ) async throws {
        var rng = SeededRandomNumberGenerator(seed: seed)
        try await stepper.resetTrajectory()
        var current = try await stepper.step(.tokens(promptTokens))
        mode = .decode
        if config.maxTurns <= 0 {
            endReason = "max_turns"
            mode = .done
        }

        while mode != .done {
            switch mode {
            case .idle:
                guard let tokens = await observePendingTool() else { break }
                guard !tokens.isEmpty else { throw Self.emptyObservation }
                mode = .feed
                current = try await stepper.step(.tokens(tokens))
                resumeAfterObservation()
            case .feed:
                preconditionFailure("FEED is entered and left with the observation")
            case .latent:
                if budgetExhausted() { break }
                generationSteps += 1
                let readout = controlReadout(control, stepper, current, mode: .latent, random: 0).rawArgmax
                var exit = latentExit(readout: readout)
                if let replay {
                    exit = replay.latentExit(
                        ours: exit, stepsInSpan: latentStepsInSpan, readout: readout,
                        logits: current.copy(count: stepper.vocabSize))
                }
                if let forced = exit {
                    closeLatentSpan(forced: forced)
                    current = try await timedStep(stepper, .tokens([config.latentCloseTokenId]))
                } else {
                    if let onLatentInjected { onLatentInjected(await stepper.latentNext()) }
                    current = try await timedStep(stepper, .latent)
                    latentStepsInSpan += 1
                    latentStepsTotal += 1
                }
            case .decode:
                if budgetExhausted() { break }
                generationSteps += 1
                textTokens += 1
                // One draw per text step keeps seeded runs reproducible.
                let random = Float.random(in: 0..<1, using: &rng)
                let sampled = controlReadout(
                    control, stepper, current, mode: inThink ? .textInsideThink : .textOutsideThink, random: random)
                guard var token = sampled.token else {
                    throw InferenceRuntimeError.invalidState("control graph returned no token in text mode")
                }
                if let replay {
                    let raw = current.copy(count: stepper.vocabSize)
                    guard let forced = replay.textToken(ours: token, logits: textLogits(raw), rawLogits: raw) else {
                        endReason = "replay_end"
                        mode = .done
                        break
                    }
                    token = forced
                }
                guard acceptTextToken(token) else { break }
                current = try await timedStep(stepper, .tokens([token]))
                handleSampledToken(token)
                flushText(force: false)
            case .done:
                break
            }
        }
    }

    /// Runs the control graph on `logits` (waiting for the step that writes them); ends the timing
    /// of the step that produced them.
    private func controlReadout(
        _ control: LatentControlGraph, _ stepper: any LatentReasoningStepper, _ logits: LatentReasoningLogits,
        mode: LatentControlGraph.Mode, random: Float
    ) -> LatentControlGraph.Result {
        let result = control.run(
            on: stepper.commandQueue, logits: logits.buffer, logitsOffset: logits.offset, presence: presence.buffer,
            mode: mode, random: random)
        if let t0 = pendingStepStart {
            singleStepSeconds += (ContinuousClock.now - t0).inSeconds
            singleStepCount += 1
            pendingStepStart = nil
        }
        return result
    }

    /// Debug replay only: the CPU equivalent of the logits text mode samples from (repetition
    /// penalty over the context, then the mode's mask).
    private func textLogits(_ logits: [LogitsScalarType]) -> [LogitsScalarType] {
        var logits = logits
        RepetitionPenaltyProcessor.apply(
            to: &logits, recentTokenIds: presence.ids, penalty: Float(config.repetitionPenalty))
        for id in blockedTokens(inThink: inThink) where Int(id) < logits.count {
            logits[Int(id)] = -.infinity
        }
        return logits
    }

    /// A single-position forward, timed until its control readout.
    private func timedStep(
        _ stepper: any LatentReasoningStepper, _ input: LatentReasoningStepInput
    ) async throws -> LatentReasoningLogits {
        pendingStepStart = ContinuousClock.now
        return try await stepper.step(input)
    }

    // MARK: - Pipelined backend

    private func runPipelined(_ pipeline: any LatentReasoningPipeline, promptTokens: [Int32]) async throws {
        guard replay == nil, onLatentInjected == nil else {
            throw InferenceRuntimeError.invalidArgument(
                "trajectory replay and latent dumps need the synchronous latent-reasoning backend")
        }
        // The i-th text step's draw, as the synchronous loop draws them.
        var rng = SeededRandomNumberGenerator(seed: seed)
        let randoms = (0..<max(0, config.maxResponseTokens)).map { _ in Float.random(in: 0..<1, using: &rng) }
        try await pipeline.resetTrajectory(randoms: randoms)
        mode = .decode
        if config.maxTurns <= 0 {
            endReason = "max_turns"
            mode = .done
        }

        var feed = promptTokens
        while mode != .done {
            switch mode {
            case .idle:
                guard let tokens = await observePendingTool() else { break }
                guard !tokens.isEmpty else { throw Self.emptyObservation }
                feed = tokens
                resumeAfterObservation()
            case .decode:
                // A run starts in text mode: from the prompt or after an observation.
                if budgetExhausted() { break }
                let state = LatentStepState(latent: false, inThink: inThink, latentSteps: 0, textSteps: textTokens)
                let timing = try await pipeline.run(
                    feeding: feed, from: state, presence: presence,
                    maxSteps: config.maxResponseTokens - generationSteps
                ) { report in try self.apply(report) }
                singleStepCount += timing.steps
                singleStepSeconds += timing.seconds
            case .latent:
                // A run ends in latent mode only at the budget.
                guard budgetExhausted() else {
                    throw InferenceRuntimeError.invalidState("pipelined run stopped in latent mode within the budget")
                }
            case .feed, .done:
                break
            }
        }
    }

    /// Replays one pipelined step from its readout, checking the GPU's decision and state against
    /// the decoder's. Returns false once the trajectory needs the CPU (EOS, a tool call, a fabricated
    /// result) and the pipeline must stop.
    private func apply(_ report: LatentStepReport) throws -> Bool {
        generationSteps += 1
        switch mode {
        case .latent:
            let expected: LatentStepReport.Event =
                switch latentExit(readout: report.readout) {
                case nil: .latent
                case true?: .forcedExit
                case false?: .anchorExit
                }
            guard report.event == expected else { throw diverged(report) }
            if expected == .latent {
                latentStepsInSpan += 1
                latentStepsTotal += 1
            } else {
                closeLatentSpan(forced: expected == .forcedExit)
            }
        case .decode:
            guard report.event == .text else { throw diverged(report) }
            textTokens += 1
            guard acceptTextToken(report.token) else { return false }
            handleSampledToken(report.token)
            flushText(force: false)
        case .feed, .idle, .done:
            throw InferenceRuntimeError.invalidState("pipelined step reported in mode \(mode)")
        }
        guard mode == .decode || mode == .latent else { return false }
        let state = LatentStepState(
            latent: mode == .latent, inThink: inThink, latentSteps: latentStepsInSpan, textSteps: textTokens)
        guard report.state == state else { throw diverged(report) }
        return true
    }

    private func diverged(_ report: LatentStepReport) -> InferenceRuntimeError {
        InferenceRuntimeError.invalidState(
            "GPU latent control diverged from the decoder at step \(generationSteps): \(report); decoder mode \(mode), "
                + "in think \(inThink), span \(latentStepsInSpan), text steps \(textTokens)")
    }

    // MARK: - Step bookkeeping

    /// Closes the open latent span (`forced` at `max_latent_steps`); `</latent>` is the next input.
    private func closeLatentSpan(forced: Bool) {
        flushText(force: true)
        output += "[\(latentStepsInSpan) latent steps]"
        onEvent(.latentSpan(steps: latentStepsInSpan, forced: forced))
        generatedIds.append(config.latentCloseTokenId)
        pendingTextIds.append(config.latentCloseTokenId)
        presence.add([config.latentCloseTokenId])
        if forced { forcedExits += 1 } else { anchorExits += 1 }
        spanSteps.append(latentStepsInSpan)
        spanExits.append(forced ? "max_steps" : "anchor")
        mode = .decode
        latentStepsInSpan = 0
    }

    /// Records a sampled text token; false for EOS, which ends the trajectory (the reference still
    /// forwards it, but its logits are never used).
    private func acceptTextToken(_ token: Int32) -> Bool {
        generatedIds.append(token)
        textIdsSinceResume.append(token)
        scanMarkers(token)
        pendingTextIds.append(token)
        presence.add([token])
        guard !eosIds.contains(token) else {
            endReason = "eos"
            mode = .done
            return false
        }
        return true
    }

    // MARK: - Tool-tag detection

    /// Feeds the text of a token appended to `textIdsSinceResume` to the marker scan. Matches on
    /// UTF-8 bytes (the markers are ASCII, so equal to the reference's code-point `in`); a marker
    /// stays in the tail for 50 tokens after it completes.
    private func scanMarkers(_ token: Int32) {
        guard !markers.isEmpty else { return }
        let window = markerTail + Array(codec.decode([token]).utf8)
        let count = textIdsSinceResume.count
        for marker in markers where Self.contains(window, marker) {
            markersSinceResume.append((String(decoding: marker, as: UTF8.self), count))
        }
        markerTail = Array(window.suffix(markerCarry))
        markersSinceResume.removeAll { count - $0.at >= 50 }
    }

    private func resetMarkers() {
        markerTail = []
        markersSinceResume = []
    }

    private func tailContains(_ marker: String) -> Bool {
        markersSinceResume.contains { $0.marker == marker }
    }

    private static func contains(_ haystack: [UInt8], _ needle: [UInt8]) -> Bool {
        guard !needle.isEmpty, haystack.count >= needle.count else { return needle.isEmpty }
        return (0...(haystack.count - needle.count)).contains { start in
            haystack[start..<(start + needle.count)].elementsEqual(needle)
        }
    }

    /// Budget gate of a generating row: text tokens plus latent-mode steps.
    private func budgetExhausted() -> Bool {
        guard config.maxResponseTokens - generationSteps <= 0 else { return false }
        if endReason.isEmpty { endReason = "budget" }
        mode = .done
        return true
    }

    /// Exit decision for the open latent span from the readout of the current state: `true` for a
    /// forced exit at `max_latent_steps`, `false` for an anchor exit, nil to stay latent.
    private func latentExit(readout: Int32) -> Bool? {
        if config.maxLatentSteps > 0 && latentStepsInSpan >= config.maxLatentSteps { return true }
        if latentStepsInSpan >= config.minLatentSteps && readout == config.latentCloseTokenId { return false }
        return nil
    }

    /// Events after a sampled (non-EOS) text token was forwarded.
    private func handleSampledToken(_ token: Int32) {
        if token == config.thinkOpenTokenId {
            inThink = true
        } else if token == config.thinkCloseTokenId {
            inThink = false
        } else if token == config.latentOpenTokenId {
            mode = .latent
            latentStepsInSpan = 0
            latentSpansOpened += 1
            return
        }

        // The reference's tail is empty below two tokens since the resume.
        guard textIdsSinceResume.count >= 2 else {
            if let replay, let forced = replay.toolStopTag(ours: nil) { requestTool(stop: forced) }
            return
        }
        if config.rejectFabricatedResult && tailContains("<result>") {
            if endReason.isEmpty { endReason = "invalid:fabricated_result" }
            mode = .done
            return
        }
        var stop = config.toolStopTags.first(where: tailContains)
        if let replay { stop = replay.toolStopTag(ours: stop) }
        guard let stop else { return }
        requestTool(stop: stop)
    }

    private func requestTool(stop: String) {
        let tag = String(stop.dropFirst(2).dropLast())
        let content = Self.extractContent(codec.decode(generatedIds), tag: tag)
        onToolRequest(tag: tag, content: content)
    }

    // MARK: - Tools

    /// Text between the last `<tag>…</tag>` pair, whitespace-trimmed (`ToolExecutor.extract_content`).
    package static func extractContent(_ text: String, tag: String) -> String {
        guard let end = text.range(of: "</\(tag)>", options: .backwards),
            let open = text.range(of: "<\(tag)>", options: .backwards, range: text.startIndex..<end.lowerBound)
        else { return "" }
        return String(text[open.upperBound..<end.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func onToolRequest(tag: String, content: String) {
        if config.terminateOnToolCap {
            let capped =
                (config.maxToolCalls.map { toolRequests >= $0 } ?? false)
                || (tag == "python" && (config.maxPythonCalls.map { pythonCalls >= $0 } ?? false))
                || (tag == "search" && (config.maxSearchCalls.map { searchCalls >= $0 } ?? false))
            if capped {
                endReason = "tool_cap"
                mode = .done
                return
            }
            toolRequests += 1
        }
        pendingTool = (tag, content)
        mode = .idle
    }

    /// The argument a tool tag's content is passed as, by tag (= tool name).
    package static let toolArgumentNames = ["python": "code", "search": "query"]

    /// Calls the tool registered for `tag` with its content; failures come back as observation text.
    private func callTool(tag: String, content: String) async -> String {
        guard let tool = tools[tag], let argument = Self.toolArgumentNames[tag] else {
            return "Tool execution failed: Tool '\(tag)' is not registered"
        }
        do {
            return try await tool.call(GeneratedContent(properties: [argument: content]))
        } catch {
            return "Tool execution failed: \(error)"
        }
    }

    /// The pending tool call's observation; cap notices are returned as observations.
    private func executeTool(tag: String, content: String) async -> String {
        if let cap = config.maxToolCalls, pythonCalls + searchCalls >= cap {
            return "<result>The maximum tool call limit is exceeded. "
                + "You are not allowed to call any more tools.</result>"
        }
        let result: String
        switch tag {
        case "python":
            if config.maxPythonCalls.map({ pythonCalls < $0 }) ?? true {
                pythonCalls += 1
                result = await callTool(tag: "python", content: content)
            } else {
                result = "The maximum python call limit is exceeded. You are not allowed to use python."
            }
        case "search":
            if config.maxSearchCalls.map({ searchCalls < $0 }) ?? true {
                if !searchQueryHistory.contains(content) {
                    searchQueryHistory.insert(content)
                    searchCalls += 1
                    result = await callTool(tag: "search", content: content)
                } else {
                    result = "You have searched this query. Please refer to previous results."
                }
            } else {
                result = "The maximum search limit is exceeded. You are not allowed to search."
            }
        default:
            result = ""
        }
        return result.isEmpty ? "<result></result>" : "<result>\(result)</result>"
    }

    /// Tool barrier for the single row: runs the pending call and appends its observation, whose
    /// tokens it returns to feed (marked in the presence table). Without a pending call the
    /// trajectory ends (nil).
    private func observePendingTool() async -> [Int32]? {
        guard let pending = pendingTool else {
            mode = .done
            return nil
        }
        let resultText = await executeTool(tag: pending.tag, content: pending.content)
        pendingTool = nil
        flushText(force: true)
        output += resultText
        onEvent(.observation(resultText))
        var tokens = codec.encode(resultText)
        if let replay { tokens = replay.observationTokens(resultText: resultText, ours: tokens) }
        turnCount += 1
        presence.add(tokens)
        return tokens
    }

    /// Observation fed: the next turn starts with the model's own <think>.
    private func resumeAfterObservation() {
        inThink = false
        textIdsSinceResume = []
        resetMarkers()
        if turnCount > config.maxTurns {
            endReason = "max_turns"
            mode = .done
        } else {
            mode = .decode
        }
    }

    // MARK: - Output

    /// Appends the decoded text of the tokens since the last flush; unless `force`, holds back a
    /// tail that ends inside a multi-byte character.
    private func flushText(force: Bool) {
        guard !pendingTextIds.isEmpty else { return }
        let text = codec.decode(pendingTextIds)
        if !force && text.hasSuffix("\u{FFFD}") { return }
        pendingTextIds.removeAll(keepingCapacity: true)
        output += text
        onEvent(.text(text))
    }
}
