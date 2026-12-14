// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels
import Metal
import Testing

@testable import CoreAILanguageModels

// Token ids of the mock vocabulary.
private enum T {
    static let eos: Int32 = 0
    static let a: Int32 = 1
    static let pythonOpen: Int32 = 2
    static let code: Int32 = 3
    static let pythonClose: Int32 = 4
    static let resultOpen: Int32 = 5
    static let boxed: Int32 = 6
    static let closeHead: Int32 = 7
    static let closeTail: Int32 = 8
    static let searchOpen: Int32 = 14
    static let query: Int32 = 15
    static let searchClose: Int32 = 16
    static let latentOpen: Int32 = 10
    static let latentClose: Int32 = 11
    static let thinkOpen: Int32 = 12
    static let thinkClose: Int32 = 13
    static let obs1: Int32 = 20
    static let obs2: Int32 = 21
    static let vocab = 32
}

private struct MockCodec: LatentReasoningTextCodec {
    static let table: [Int32: String] = [
        T.eos: "<|im_end|>", T.a: "a", T.pythonOpen: "<python>", T.code: "print(1)", T.pythonClose: "</python>",
        T.resultOpen: "<result>", T.boxed: "\\boxed{4}", T.latentOpen: "<latent>", T.latentClose: "</latent>",
        T.thinkOpen: "<think>", T.thinkClose: "</think>", T.obs1: "<obs", T.obs2: ">", T.closeHead: "</py",
        T.closeTail: "thon>", T.searchOpen: "<search>", T.query: "capital", T.searchClose: "</search>",
    ]
    func decode(_ tokens: [Int32]) -> String { tokens.map { Self.table[$0] ?? "?" }.joined() }
    func encode(_ text: String) -> [Int32] { [T.obs1, T.obs2] }
}

/// `MockCodec` whose observations encode to no tokens.
private struct EmptyObservationCodec: LatentReasoningTextCodec {
    func decode(_ tokens: [Int32]) -> String { MockCodec().decode(tokens) }
    func encode(_ text: String) -> [Int32] { [] }
}

/// A replay that agrees with every decision.
private final class AgreeingReplay: LatentReasoningReplay {
    func textToken(ours: Int32, logits: [LogitsScalarType], rawLogits: [LogitsScalarType]) -> Int32? { ours }
    func latentExit(ours: Bool?, stepsInSpan: Int, readout: Int32, logits: [LogitsScalarType]) -> Bool? { ours }
    func toolStopTag(ours: String?) -> String? { ours }
    func observationTokens(resultText: String, ours: [Int32]) -> [Int32] { ours }
}

/// Records the calls of tools registered under `names`, each returning `output` (or throwing
/// `MockToolError` when `output` is nil). A call is recorded with the content under the decoder's
/// argument name for the tool (`code`, `query`), so a call with any other arguments fails.
private final class MockTools: @unchecked Sendable {
    var calls: [(String, String)] = []
    let names: [String]
    let output: String?

    init(_ names: [String] = ["python", "search"], output: String? = "1") {
        self.names = names
        self.output = output
    }

    var tools: [LatentReasoningTool] { names.map { LatentReasoningTool(Recorder(name: $0, mock: self)) } }

    struct Recorder: Tool {
        let name: String
        let mock: MockTools
        var description: String { "mock \(name)" }

        func call(arguments: GeneratedContent) async throws -> String {
            let key = name == "python" ? "code" : "query"
            mock.calls.append((name, try arguments.value(String.self, forProperty: key)))
            guard let output = mock.output else { throw MockToolError() }
            return output
        }
    }
}

private struct MockToolError: Error, CustomStringConvertible {
    var description: String { "mock failure" }
}

/// Each step's output peaks at the next scripted token (`second` scores below it), and
/// `latentNext` carries the step index. Logits go to a shared Metal buffer per step, so the
/// decoder's GPU control graph reads them as it does the engine's.
private final class ScriptedStepper: LatentReasoningStepper {
    var script: [(top: Int32, second: Int32?)]
    var inputs: [LatentReasoningStepInput] = []
    /// Full logit rows per step, used instead of `script` when set.
    var rows: [[LogitsScalarType]]?
    var resets = 0
    let hidden: Int
    let commandQueue: MTLCommandQueue
    let vocabSize = T.vocab
    private var buffers: [MTLBuffer] = []

    convenience init(_ script: [Int32], hidden: Int = 1) {
        self.init(script: script.map { ($0, nil) }, hidden: hidden)
    }
    convenience init(pairs: [(Int32, Int32?)]) {
        self.init(script: pairs.map { ($0.0, $0.1) }, hidden: 1)
    }
    private init(script: [(top: Int32, second: Int32?)], hidden: Int) {
        self.script = script
        self.hidden = hidden
        self.commandQueue = MTLCreateSystemDefaultDevice()!.makeCommandQueue()!
    }

    func resetTrajectory() async throws { resets += 1 }

    func step(_ input: LatentReasoningStepInput) async throws -> LatentReasoningLogits {
        let k = inputs.count
        inputs.append(input)
        let entry = k < script.count ? script[k] : (top: T.eos, second: nil)
        var logits = [LogitsScalarType](repeating: 0, count: T.vocab)
        logits[Int(entry.top)] = 100
        if let second = entry.second { logits[Int(second)] = 50 }
        if let rows, k < rows.count { logits = rows[k] }
        let buffer = logits.withUnsafeBytes {
            commandQueue.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        buffers.append(buffer)
        return LatentReasoningLogits(buffer: buffer, offset: 0)
    }

    func latentNext() async -> [Float16] {
        [Float16](repeating: Float16(Float(inputs.count - 1)), count: hidden)
    }

    var latentFeeds: Int { inputs.filter { $0 == .latent }.count }
}

/// The pipelined backend over a `ScriptedStepper`'s forwards: each step runs the real
/// `LatentPipelineControlGraph` on the logits of the forward before it, then forwards the step's
/// input before the decoder sees the step, as `LatentReasoningPipelinedEngine` does (without the
/// steps it runs past a stop).
private final class ScriptedPipeline: LatentReasoningPipeline {
    let stepper: ScriptedStepper
    let control: LatentPipelineControlGraph
    var commandQueue: MTLCommandQueue { stepper.commandQueue }
    var vocabSize: Int { stepper.vocabSize }
    /// The `state` of each run, in order.
    var runStates: [LatentStepState] = []
    private let records: [MTLBuffer]
    private let presence: [MTLBuffer]
    private let randoms: MTLBuffer

    init(_ stepper: ScriptedStepper, config: LatentReasoningConfig) throws {
        self.stepper = stepper
        let device = stepper.commandQueue.device
        control = try LatentPipelineControlGraph(
            device: device, configuration: LatentPipelineControlGraph.Configuration(config, vocabSize: T.vocab))
        records = (0..<2).map { _ in device.makeBuffer(length: 64, options: .storageModeShared)! }
        presence = (0..<2).map { _ in device.makeBuffer(length: T.vocab * 2, options: .storageModeShared)! }
        randoms = device.makeBuffer(length: control.configuration.randomCount * 4, options: .storageModeShared)!
    }

    func resetTrajectory(randoms values: [Float]) async throws {
        try await stepper.resetTrajectory()
        let p = randoms.contents().assumingMemoryBound(to: Float.self)
        for (i, r) in values.enumerated() { p[i] = r }
    }

    func run(
        feeding tokens: [Int32], from state: LatentStepState, presence marks: LatentPresenceBuffer, maxSteps: Int,
        onStep: (LatentStepReport) throws -> Bool
    ) async throws -> LatentPipelineTiming {
        runStates.append(state)
        var logits = try await stepper.step(.tokens(tokens))
        LatentPipelineControlGraph.Record(state: state, nextInput: tokens.last!).write(to: records[0])
        presence[0].contents().copyMemory(from: marks.buffer.contents(), byteCount: T.vocab * 2)
        var slot = 0
        for _ in 0..<maxSteps {
            control.run(
                on: commandQueue, logits: control.logitsData(logits.buffer, offset: logits.offset),
                presence: control.presenceData(presence[slot]), record: control.recordData(records[slot]),
                randoms: control.randomsData(randoms), recordOut: control.recordData(records[1 - slot]),
                presenceOut: control.presenceData(presence[1 - slot]))
            slot = 1 - slot
            let report = try LatentPipelineControlGraph.Record(buffer: records[slot]).report()
            logits = try await stepper.step(report.event == .latent ? .latent : .tokens([report.token]))
            if try !onStep(report) { break }
        }
        return LatentPipelineTiming(steps: 0, seconds: 0)
    }
}

private func makeConfig(
    min: Int = 2, max: Int = 5, budget: Int = 100, maxToolCalls: Int? = 10, terminate: Bool = true,
    maxTurns: Int = 30
) -> LatentReasoningConfig {
    LatentReasoningConfig(
        latentOpenTokenId: T.latentOpen, latentCloseTokenId: T.latentClose, thinkOpenTokenId: T.thinkOpen,
        thinkCloseTokenId: T.thinkClose, eosTokenIds: [T.eos], minLatentSteps: min, maxLatentSteps: max,
        maxResponseTokens: budget, maxToolCalls: maxToolCalls, terminateOnToolCap: terminate, maxTurns: maxTurns,
        systemPrompt: "sys")
}

private func run(
    _ stepper: ScriptedStepper, config: LatentReasoningConfig = makeConfig(), tools: MockTools = MockTools(),
    inThink: Bool = false
) async throws -> (LatentReasoningResult, [LatentReasoningEvent]) {
    let decoder = try LatentReasoningDecoder(
        config: config, stepper: stepper, codec: MockCodec(), tools: tools.tools, seed: 0)
    var events: [LatentReasoningEvent] = []
    let result = try await decoder.run(promptTokens: [T.a], promptEndsInThink: inThink) { events.append($0) }
    return (result, events)
}

/// The same trajectory on the pipelined backend.
private func runPipelined(
    _ stepper: ScriptedStepper, config: LatentReasoningConfig = makeConfig(), tools: MockTools = MockTools(),
    inThink: Bool = false, seed: UInt64 = 0
) async throws -> (LatentReasoningResult, [LatentReasoningEvent], ScriptedPipeline) {
    let pipeline = try ScriptedPipeline(stepper, config: config)
    let decoder = try LatentReasoningDecoder(
        config: config, pipeline: pipeline, codec: MockCodec(), tools: tools.tools, seed: seed)
    var events: [LatentReasoningEvent] = []
    let result = try await decoder.run(promptTokens: [T.a], promptEndsInThink: inThink) { events.append($0) }
    return (result, events, pipeline)
}

/// `result` without its timing.
private func untimed(_ result: LatentReasoningResult) -> LatentReasoningResult {
    var result = result
    result.wallTimeS = 0
    result.decodeStepsPerS = 0
    return result
}

@Suite("Latent reasoning decoder state machine")
struct LatentReasoningDecoderTests {
    @Test("text-only trajectory ends at EOS without forwarding it")
    func textToEOS() async throws {
        let stepper = ScriptedStepper([T.thinkOpen, T.a, T.thinkClose, T.boxed, T.eos])
        let (result, _) = try await run(stepper)
        #expect(result.endReason == "eos")
        #expect(result.output == "<think>a</think>\\boxed{4}<|im_end|>")
        #expect(result.textTokens == 5)
        #expect(result.generationSteps == 5)
        #expect(stepper.resets == 1)
        #expect(stepper.inputs.first == .tokens([T.a]))
        #expect(stepper.inputs.count == 5)  // prompt + 4 sampled tokens; EOS is not forwarded
    }

    @Test("latent span exits on the anchor readout only after min_latent_steps")
    func anchorExit() async throws {
        // s0 prompt -> <think>; s1 -> <latent>; s2..s4 read out </latent>; s5 (</latent> fed) -> </think>
        let stepper = ScriptedStepper([
            T.thinkOpen, T.latentOpen, T.latentClose, T.latentClose, T.latentClose, T.thinkClose, T.eos,
        ])
        let (result, events) = try await run(stepper, config: makeConfig(min: 2, max: 5))
        #expect(result.endReason == "eos")
        #expect(result.latentSteps == 2)
        #expect(result.latentSpans == 1)
        #expect(result.anchorExits == 1)
        #expect(result.forcedExits == 0)
        #expect(result.textTokens == 4)
        #expect(result.generationSteps == 7)  // 4 text + 3 latent-mode steps (2 feeds + the exit)
        #expect(result.output == "<think><latent>[2 latent steps]</latent></think><|im_end|>")
        #expect(stepper.latentFeeds == 2)
        // Latent feeds carry the previous step's latent_next (on the stepper); the exit feeds the
        // </latent> token.
        #expect(stepper.inputs[3] == .latent)
        #expect(stepper.inputs[4] == .latent)
        #expect(stepper.inputs[5] == .tokens([T.latentClose]))
        #expect(events.contains(.latentSpan(steps: 2, forced: false)))
    }

    @Test("latent span is forced closed at max_latent_steps")
    func forcedExit() async throws {
        let stepper = ScriptedStepper([T.thinkOpen, T.latentOpen, T.a, T.a, T.a, T.a, T.thinkClose, T.eos])
        let (result, _) = try await run(stepper, config: makeConfig(min: 2, max: 3))
        #expect(result.endReason == "eos")
        #expect(result.latentSteps == 3)
        #expect(result.forcedExits == 1)
        #expect(result.anchorExits == 0)
        #expect(result.output == "<think><latent>[3 latent steps]</latent></think><|im_end|>")
    }

    @Test("blocked-token sets follow the think state and the think guards")
    func blockedSets() throws {
        let decoder = try LatentReasoningDecoder(
            config: makeConfig(), stepper: ScriptedStepper([]), codec: MockCodec(), tools: [], seed: 0)
        #expect(decoder.blockedTokens(inThink: true) == [T.latentClose, T.thinkOpen])
        #expect(decoder.blockedTokens(inThink: false) == [T.latentClose, T.latentOpen, T.thinkClose])
        var noGuards = makeConfig()
        noGuards.thinkGuards = false
        let unguarded = try LatentReasoningDecoder(
            config: noGuards, stepper: ScriptedStepper([]), codec: MockCodec(), tools: [], seed: 0)
        #expect(unguarded.blockedTokens(inThink: true) == [T.latentClose])
        #expect(unguarded.blockedTokens(inThink: false) == [T.latentClose, T.latentOpen])
    }

    @Test("text mode never samples a blocked token")
    func maskedSampling() async throws {
        // Out of think, <latent> and </think> are blocked; inside, <think> is.
        let stepper = ScriptedStepper(pairs: [
            (T.latentOpen, T.thinkOpen), (T.thinkOpen, T.a), (T.thinkClose, nil), (T.eos, nil),
        ])
        let (result, _) = try await run(stepper)
        #expect(result.output == "<think>a</think><|im_end|>")
        #expect(result.latentSpans == 0)
    }

    @Test("budget counts text tokens and latent steps")
    func budget() async throws {
        let textOnly = try await run(ScriptedStepper([T.a, T.a, T.a, T.a, T.a]), config: makeConfig(budget: 3)).0
        #expect(textOnly.endReason == "budget")
        #expect(textOnly.textTokens == 3)
        #expect(textOnly.generationSteps == 3)

        let latent = try await run(
            ScriptedStepper([T.thinkOpen, T.latentOpen, T.a, T.a, T.a, T.a]),
            config: makeConfig(min: 1, max: 10, budget: 4)
        ).0
        #expect(latent.endReason == "budget")
        #expect(latent.textTokens == 2)
        #expect(latent.latentSteps == 2)
        #expect(latent.generationSteps == 4)
    }

    @Test("a closing tool tag runs the tool and feeds its observation")
    func toolCall() async throws {
        let tools = MockTools()
        // s0..s2 sample <python> print(1) </python>; s3 forwards </python> (its logits go unused);
        // s4 is the observation forward.
        let stepper = ScriptedStepper([T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos])
        let (result, events) = try await run(stepper, tools: tools)
        #expect(tools.calls.count == 1)
        #expect(tools.calls.first?.0 == "python")
        #expect(tools.calls.first?.1 == "print(1)")
        #expect(stepper.inputs[3] == .tokens([T.pythonClose]))
        #expect(stepper.inputs[4] == .tokens([T.obs1, T.obs2]))
        #expect(result.output == "<python>print(1)</python><result>1</result>\\boxed{4}<|im_end|>")
        #expect(result.pythonCalls == 1)
        #expect(result.toolRequests == 1)
        #expect(result.turns == 2)
        #expect(result.endReason == "eos")
        #expect(events.contains(.observation("<result>1</result>")))
    }

    @Test("<search> calls the tool named search with {query}, and its output is the observation")
    func searchCall() async throws {
        let tools = MockTools(output: "Page 1: Paris")
        let stepper = ScriptedStepper([T.searchOpen, T.query, T.searchClose, T.a, T.boxed, T.eos])
        let (result, _) = try await run(stepper, tools: tools)
        #expect(tools.calls.map(\.0) == ["search"])
        #expect(tools.calls.map(\.1) == ["capital"])
        #expect(result.output == "<search>capital</search><result>Page 1: Paris</result>\\boxed{4}<|im_end|>")
        #expect(result.searchCalls == 1)
    }

    @Test("an unregistered tool and a thrown error come back as the reference's failure observations")
    func toolFailures() async throws {
        let call: [Int32] = [T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos]
        let unregistered = MockTools(["search"])
        let (missing, _) = try await run(ScriptedStepper(call), tools: unregistered)
        #expect(unregistered.calls.isEmpty)
        #expect(missing.output.contains("<result>Tool execution failed: Tool 'python' is not registered</result>"))
        #expect(missing.pythonCalls == 1)

        let (failed, _) = try await run(ScriptedStepper(call), tools: MockTools(output: nil))
        #expect(failed.output.contains("<result>Tool execution failed: mock failure</result>"))
    }

    @Test("a stop tag split across tokens is detected when its last piece is sampled")
    func splitToolTag() async throws {
        let tools = MockTools()
        let stepper = ScriptedStepper([T.pythonOpen, T.code, T.closeHead, T.closeTail, T.a, T.boxed, T.eos])
        let (result, _) = try await run(stepper, tools: tools)
        #expect(tools.calls.map(\.1) == ["print(1)"])
        #expect(stepper.inputs[5] == .tokens([T.obs1, T.obs2]))
        #expect(result.endReason == "eos")
    }

    @Test("a tag in the first token after a resume is acted on at the second (the reference's tail)")
    func tagNeedsTwoTokens() async throws {
        let tools = MockTools()
        // s0 samples </python> (one token since resume: empty tail); s1 samples `a`, and the tail
        // `</python>a` now holds the tag; s2 forwards `a` (logits unused); s3 is the observation.
        let stepper = ScriptedStepper([T.pythonClose, T.a, T.a, T.boxed, T.eos])
        let (result, _) = try await run(stepper, tools: tools)
        #expect(tools.calls.count == 1)
        #expect(stepper.inputs[3] == .tokens([T.obs1, T.obs2]))
        #expect(result.output == "</python>a<result>1</result>\\boxed{4}<|im_end|>")
    }

    @Test("writing <result> ends the trajectory as fabricated")
    func fabricatedResult() async throws {
        let (result, _) = try await run(ScriptedStepper([T.a, T.resultOpen, T.a, T.a]))
        #expect(result.endReason == "invalid:fabricated_result")
        #expect(result.textTokens == 2)
    }

    @Test("tool caps end the trajectory or return a cap notice")
    func toolCap() async throws {
        let twoCalls: [Int32] = [
            T.pythonOpen, T.code, T.pythonClose, T.a, T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos,
        ]
        let tools = MockTools()
        let terminated = try await run(
            ScriptedStepper(twoCalls), config: makeConfig(maxToolCalls: 1, terminate: true), tools: tools
        ).0
        #expect(terminated.endReason == "tool_cap")
        #expect(terminated.pythonCalls == 1)
        #expect(tools.calls.count == 1)

        let noticeTools = MockTools()
        let continued = try await run(
            ScriptedStepper(twoCalls), config: makeConfig(maxToolCalls: 1, terminate: false), tools: noticeTools
        ).0
        #expect(continued.endReason == "eos")
        #expect(noticeTools.calls.count == 1)
        #expect(continued.toolRequests == 0)  // the reference only counts requests when terminating
        #expect(
            continued.output.contains(
                "<result>The maximum tool call limit is exceeded. You are not allowed to call any more tools.</result>")
        )
    }

    @Test("max_turns ends the trajectory after an observation")
    func maxTurns() async throws {
        let (result, _) = try await run(
            ScriptedStepper([T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed]), config: makeConfig(maxTurns: 1))
        #expect(result.endReason == "max_turns")
        #expect(result.turns == 2)
    }

    @Test("injected latent vectors are dumped in order and counted per span")
    func latentDump() async throws {
        // Span 1: s2..s4 read out </latent>; anchor exit after 2 feeds (min 2); s5 forwards </latent>
        // and samples <latent>. Span 2: s6..s9 never read out </latent>; forced at 3 feeds (max 3).
        let stepper = ScriptedStepper(
            [
                T.thinkOpen, T.latentOpen, T.latentClose, T.latentClose, T.latentClose, T.latentOpen,
                T.a, T.a, T.a, T.a, T.thinkClose, T.eos,
            ], hidden: 4096)
        let decoder = try LatentReasoningDecoder(
            config: makeConfig(min: 2, max: 3), stepper: stepper, codec: MockCodec(), tools: [], seed: 0)
        var dump = Data()
        decoder.onLatentInjected = { vector in vector.withUnsafeBytes { dump.append(contentsOf: $0) } }
        let result = try await decoder.run(promptTokens: [T.a], promptEndsInThink: false)

        #expect(result.latentSpanSteps == [2, 3])
        #expect(result.latentSpanExits == ["anchor", "max_steps"])
        #expect(result.latentSpanSteps.reduce(0, +) == result.latentSteps)
        #expect(dump.count == 2 * 4096 * result.latentSpanSteps.reduce(0, +))
        #expect(
            result.output
                == "<think><latent>[2 latent steps]</latent><latent>[3 latent steps]</latent></think><|im_end|>")
        // Vector i is the latent_next of the forward before it: steps 2, 3, then 6, 7, 8.
        let values = dump.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        #expect(stride(from: 0, to: values.count, by: 4096).map { values[$0] } == [2, 3, 6, 7, 8])

        let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as? [String: Any]
        #expect(json?["latent_span_steps"] as? [Int] == [2, 3])
        #expect(json?["latent_span_exits"] as? [String] == ["anchor", "max_steps"])
        #expect(json?.keys.contains("latent_dump") == true)
        #expect(json?["latent_dump"] is NSNull)
    }

    @Test("a span still open at the end counts its injected vectors")
    func openSpanAtBudget() async throws {
        let stepper = ScriptedStepper([T.thinkOpen, T.latentOpen, T.a, T.a, T.a, T.a])
        let decoder = try LatentReasoningDecoder(
            config: makeConfig(min: 1, max: 10, budget: 4), stepper: stepper, codec: MockCodec(),
            tools: [], seed: 0)
        var injected = 0
        decoder.onLatentInjected = { _ in injected += 1 }
        let result = try await decoder.run(promptTokens: [T.a], promptEndsInThink: false)
        #expect(result.latentSpanSteps == [2])
        #expect(result.latentSpanExits == ["budget"])
        #expect(injected == 2)
    }

    @Test("extract_content takes the last tag pair")
    func extractContent() {
        let text = "<python>a</python> x <python>\n b \n</python>"
        #expect(LatentReasoningDecoder.extractContent(text, tag: "python") == "b")
        #expect(LatentReasoningDecoder.extractContent("no tags", tag: "python") == "")
    }

    @Test("repetition penalty covers the prompt before the greedy pick")
    func repetitionPenalty() async throws {
        // `a` is in the prompt: 10 / 1.1 < 9.5, so greedy decoding picks \boxed{4}, then EOS.
        var first = [LogitsScalarType](repeating: 0, count: T.vocab)
        first[Int(T.a)] = 10
        first[Int(T.boxed)] = 9.5
        var second = [LogitsScalarType](repeating: 0, count: T.vocab)
        second[Int(T.eos)] = 10
        let stepper = ScriptedStepper([])
        stepper.rows = [first, second]
        var config = makeConfig()
        config.temperature = 0
        let (result, _) = try await run(stepper, config: config)
        #expect(result.output == "\\boxed{4}<|im_end|>")

        config.repetitionPenalty = 1
        let unpenalized = ScriptedStepper([])
        unpenalized.rows = [first, second]
        #expect(try await run(unpenalized, config: config).0.output == "a<|im_end|>")
    }

    @Test("metadata block decodes; absent fields fall back to run_batch.py's defaults")
    func decodesConfig() throws {
        let json = """
            {"latent_open_token_id":151669,"latent_close_token_id":151670,"think_open_token_id":151667,
             "think_close_token_id":151668,"eos_token_ids":[151643],"min_latent_steps":16,"max_latent_steps":256,
             "max_response_tokens":4096,"max_tool_calls":10,"max_turns":30,"tool_stop_tags":["</python>","</search>"],
             "temperature":0.6,"top_p":0.95,"top_k":20,"repetition_penalty":1.1,"system_prompt":"S",
             "decoder_inputs":"ids_or_latent"}
            """
        let config = try JSONDecoder().decode(LatentReasoningConfig.self, from: Data(json.utf8))
        #expect(config.latentOpenTokenId == 151669)
        #expect(config.maxToolCalls == 10)
        #expect(config.maxPythonCalls == 5)
        #expect(config.maxSearchCalls == 5)
        #expect(config.terminateOnToolCap)
        #expect(config.thinkGuards)
        #expect(config.systemPrompt == "S")
        #expect(config.decoderInputs == "ids_or_latent")
        try config.requireSupportedDecoderInputs()
    }

    @Test("a latent-reasoning bundle needs ids_or_latent decoder inputs before any asset loads")
    func requiresIdsOrLatentDecoder() throws {
        func bundle(decoderInputs: String?) throws -> LanguageModelBundle {
            let field = decoderInputs.map { #","decoder_inputs":"\#($0)""# } ?? ""
            let dir = FileManager.default.temporaryDirectory.appending(
                path: "LatentReasoningBundle-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try """
            {"metadata_version":"0.2","kind":"llm","name":"ha","assets":{"main":"main.aimodel","embedding":"embed.aimodel"},
             "language":{"tokenizer":"t","vocab_size":32,"max_context_length":64,
              "latent_reasoning":{"latent_open_token_id":10,"latent_close_token_id":11,"think_open_token_id":12,
               "think_close_token_id":13,"eos_token_ids":[0]\(field)}}}
            """.write(to: dir.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
            return try LanguageModelBundle(at: dir)
        }
        for decoderInputs in [nil, "embeddings"] as [String?] {
            let b = try bundle(decoderInputs: decoderInputs)
            #expect(b.language.latentReasoning?.decoderInputs == decoderInputs)
            let error = #expect(throws: InferenceRuntimeError.self) {
                _ = try EngineFactory.latentReasoningModelConfig(bundle: b, options: EngineOptions())
            }
            #expect(error?.localizedDescription.contains("ids_or_latent") == true)
        }
        // ids_or_latent passes the check and fails only on the (absent) asset.
        let v2 = try bundle(decoderInputs: "ids_or_latent")
        #expect(throws: (any Error).self) {
            _ = try EngineFactory.latentReasoningModelConfig(bundle: v2, options: EngineOptions())
        }
        #expect(throws: Never.self) { try v2.language.latentReasoning?.requireSupportedDecoderInputs() }
        // The latent engines are not variants: an explicit one is refused, auto/default pass.
        for variant in ["coreai-pipelined", "static-shape", "coreai-sequential"] {
            let error = #expect(throws: InferenceRuntimeError.self) {
                _ = try EngineFactory.latentReasoningModelConfig(bundle: v2, options: EngineOptions(variant: variant))
            }
            #expect(error?.localizedDescription.contains("latent-reasoning") == true)
        }
        for variant in ["auto", "default"] {
            let error = #expect(throws: (any Error).self) {
                _ = try EngineFactory.latentReasoningModelConfig(bundle: v2, options: EngineOptions(variant: variant))
            }
            #expect(error?.localizedDescription.contains("Variant") == false)
        }
    }

    @Test("a prompt ends in think only with <think> last, trailing newlines aside")
    func promptEndsInThink() {
        #expect(LatentReasoningConfig.endsInThink("<|im_start|>assistant\n<think>"))
        #expect(LatentReasoningConfig.endsInThink("<|im_start|>assistant\n<think>\n"))
        #expect(LatentReasoningConfig.endsInThink("<|im_start|>assistant\n<think>\n\n"))
        // Qwen3 with thinking turned off closes an empty block.
        #expect(!LatentReasoningConfig.endsInThink("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        #expect(!LatentReasoningConfig.endsInThink("<|im_start|>assistant\n"))
        #expect(!LatentReasoningConfig.endsInThink(""))
    }

    @Test("Python's latent_reasoning block decodes with every key read and every value kept")
    func decodesExportFixture() throws {
        // Written by python/tests/.../test_hybridagent_latent_reasoning_fixture.py's builder.
        let url = try #require(Bundle.module.url(forResource: "hybridagent_latent_reasoning", withExtension: "json"))
        let data = try Data(contentsOf: url)
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(Set(json.keys) == Set(LatentReasoningConfig.CodingKeys.allCases.map(\.rawValue)))
        let config = try JSONDecoder().decode(LatentReasoningConfig.self, from: data)
        let systemPrompt = try #require(json["system_prompt"] as? String)
        #expect(systemPrompt.hasPrefix("You are a helpful assistant"))
        let expected = LatentReasoningConfig(
            decoderInputs: "ids_or_latent", latentOpenTokenId: 151_669, latentCloseTokenId: 151_670,
            thinkOpenTokenId: 151_667, thinkCloseTokenId: 151_668, eosTokenIds: [151_643, 151_645],
            minLatentSteps: 4, maxLatentSteps: 200, maxResponseTokens: 4096, maxToolCalls: 5, maxPythonCalls: 5,
            maxSearchCalls: 5, terminateOnToolCap: true, maxTurns: 30, toolStopTags: ["</python>", "</search>"],
            temperature: 0.6, topP: 0.95, topK: 20, repetitionPenalty: 1.1, thinkGuards: true,
            rejectFabricatedResult: true, systemPrompt: systemPrompt)
        #expect(config == expected)
        try config.validate(vocabSize: 151_671)
    }

    @Test("metadata values no trajectory can decode with throw, naming the key")
    func validatesConfig() throws {
        try makeConfig().validate(vocabSize: T.vocab)
        var cases: [(LatentReasoningConfig, String)] = []
        func bad(_ key: String, _ change: (inout LatentReasoningConfig) -> Void) {
            var config = makeConfig()
            change(&config)
            cases.append((config, key))
        }
        bad("latent_open_token_id") { $0.latentOpenTokenId = Int32(T.vocab) }
        bad("think_close_token_id") { $0.thinkCloseTokenId = -1 }
        bad("eos_token_ids") { $0.eosTokenIds = [T.eos, 999] }
        bad("min_latent_steps") { $0.minLatentSteps = -1 }
        bad("max_latent_steps") { $0.maxLatentSteps = -1 }
        bad("max_response_tokens") { $0.maxResponseTokens = 0 }
        bad("temperature") { $0.temperature = -0.5 }
        bad("top_k") { $0.topK = -1 }
        bad("top_p") { $0.topP = 0 }
        bad("repetition_penalty") { $0.repetitionPenalty = 0 }
        for (config, key) in cases {
            let error = #expect(throws: InferenceRuntimeError.self) { try config.validate(vocabSize: T.vocab) }
            #expect(error?.localizedDescription.contains("language.latent_reasoning.\(key)") == true, "\(key)")
            // The decoder refuses it on either backend instead of trapping in the control graph.
            #expect(throws: InferenceRuntimeError.self) {
                _ = try LatentReasoningDecoder(
                    config: config, stepper: ScriptedStepper([]), codec: MockCodec(), tools: [], seed: 0)
            }
        }
    }

    /// Scripts and configs of the state-machine tests above.
    static let scenarios: [(script: [Int32], config: LatentReasoningConfig)] = [
        ([T.thinkOpen, T.a, T.thinkClose, T.boxed, T.eos], makeConfig()),
        ([T.thinkOpen, T.latentOpen, T.latentClose, T.latentClose, T.latentClose, T.thinkClose, T.eos], makeConfig()),
        ([T.thinkOpen, T.latentOpen, T.a, T.a, T.a, T.a, T.thinkClose, T.eos], makeConfig(min: 2, max: 3)),
        ([T.a, T.a, T.a, T.a, T.a], makeConfig(budget: 3)),
        ([T.thinkOpen, T.latentOpen, T.a, T.a, T.a, T.a], makeConfig(min: 1, max: 10, budget: 4)),
        ([T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos], makeConfig()),
        ([T.pythonOpen, T.code, T.closeHead, T.closeTail, T.a, T.boxed, T.eos], makeConfig()),
        ([T.pythonClose, T.a, T.a, T.boxed, T.eos], makeConfig()),
        ([T.a, T.resultOpen, T.a, T.a], makeConfig()),
        (
            [T.pythonOpen, T.code, T.pythonClose, T.a, T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos],
            makeConfig(maxToolCalls: 1, terminate: true)
        ),
        (
            [T.pythonOpen, T.code, T.pythonClose, T.a, T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos],
            makeConfig(maxToolCalls: 1, terminate: false)
        ),
        ([T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed], makeConfig(maxTurns: 1)),
        (
            // An anchor exit, a forced exit, a tool call (the </python> forward's logits unused), then
            // a second span after the observation.
            [
                T.thinkOpen, T.latentOpen, T.latentClose, T.latentClose, T.latentClose, T.latentOpen, T.a, T.a, T.a,
                T.a, T.pythonOpen, T.code, T.pythonClose, T.a, T.thinkOpen, T.latentOpen, T.a, T.latentClose,
                T.latentClose, T.thinkClose, T.eos,
            ], makeConfig(min: 2, max: 3)
        ),
    ]

    @Test(
        "the pipelined backend replays the synchronous trajectory: result, events, tools, forwards",
        arguments: 0..<LatentReasoningDecoderTests.scenarios.count)
    func pipelinedMatchesSynchronous(scenario: Int) async throws {
        let (script, config) = Self.scenarios[scenario]
        let syncTools = MockTools()
        let syncStepper = ScriptedStepper(script)
        let (sync, syncEvents) = try await run(syncStepper, config: config, tools: syncTools)
        let pipedTools = MockTools()
        let pipedStepper = ScriptedStepper(script)
        let (piped, pipedEvents, _) = try await runPipelined(pipedStepper, config: config, tools: pipedTools)
        #expect(untimed(piped) == untimed(sync))
        #expect(pipedEvents == syncEvents)
        #expect(pipedTools.calls.map { "\($0.0):\($0.1)" } == syncTools.calls.map { "\($0.0):\($0.1)" })
        // The same forwards, except at the end: the pipeline forwards each step's input before the
        // decoder reads the step, so also an EOS the synchronous loop does not; it feeds an
        // observation only to decode from it, so not the one after the last turn.
        let forwards = min(syncStepper.inputs.count, pipedStepper.inputs.count)
        #expect(pipedStepper.inputs.prefix(forwards) == syncStepper.inputs.prefix(forwards))
        let extra = pipedStepper.inputs.count - syncStepper.inputs.count
        if extra > 0 { #expect(extra == 1 && pipedStepper.inputs.last == .tokens([T.eos])) }
        if extra < 0 { #expect(extra == -1 && syncStepper.inputs.last == .tokens([T.obs1, T.obs2])) }
    }

    @Test("a run after an observation starts in text mode outside think, at the text steps so far")
    func pipelinedRunStates() async throws {
        let (result, _, pipeline) = try await runPipelined(
            ScriptedStepper([T.thinkOpen, T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos]), inThink: true)
        #expect(result.endReason == "eos")
        #expect(
            pipeline.runStates == [
                LatentStepState(latent: false, inThink: true, latentSteps: 0, textSteps: 0),
                LatentStepState(latent: false, inThink: false, latentSteps: 0, textSteps: 4),
            ])
    }

    @Test("sampled: the i-th text step takes the i-th draw on both backends, latent steps draw nothing")
    func pipelinedSampledMatchesSynchronous() async throws {
        // Text steps split between `a` and `code` (p ≈ 0.75 / 0.25 at temperature 0.6), so the draws
        // decide the tokens; a latent span in the middle must not consume a draw.
        var rows: [[LogitsScalarType]] = []
        for k in 0..<40 {
            var row = [LogitsScalarType](repeating: 0, count: T.vocab)
            switch k {
            case 0: row[Int(T.thinkOpen)] = 100
            case 6: row[Int(T.latentOpen)] = 100
            case 36...: row[Int(T.eos)] = 100
            default:
                row[Int(T.a)] = 10
                row[Int(T.code)] = 9.34
            }
            rows.append(row)
        }
        var outputs: Set<String> = []
        for seed: UInt64 in [0, 1, 2, 3] {
            let syncStepper = ScriptedStepper([])
            syncStepper.rows = rows
            let decoder = try LatentReasoningDecoder(
                config: makeConfig(min: 2, max: 3), stepper: syncStepper, codec: MockCodec(), tools: [], seed: seed)
            let sync = try await decoder.run(promptTokens: [T.a], promptEndsInThink: false)
            let pipedStepper = ScriptedStepper([])
            pipedStepper.rows = rows
            let piped = try await runPipelined(pipedStepper, config: makeConfig(min: 2, max: 3), seed: seed).0
            #expect(untimed(piped) == untimed(sync))
            #expect(sync.latentSteps == 3)
            outputs.insert(sync.output)
        }
        #expect(outputs.count > 1)  // the seed matters
    }

    @Test("teacher forcing and latent dumps are refused on the pipelined backend")
    func pipelinedRefusesDebugHooks() async throws {
        for hook in ["dump", "replay"] {
            let pipeline = try ScriptedPipeline(ScriptedStepper([T.eos]), config: makeConfig())
            let decoder = try LatentReasoningDecoder(
                config: makeConfig(), pipeline: pipeline, codec: MockCodec(), tools: [], seed: 0)
            if hook == "dump" { decoder.onLatentInjected = { _ in } } else { decoder.replay = AgreeingReplay() }
            let error = await #expect(throws: InferenceRuntimeError.self) {
                _ = try await decoder.run(promptTokens: [T.a], promptEndsInThink: false)
            }
            #expect(error?.localizedDescription.contains("synchronous") == true, "\(hook)")
        }
    }

    @Test("an observation that encodes to no tokens fails the same way on both backends")
    func emptyObservationFails() async throws {
        let script = [T.pythonOpen, T.code, T.pythonClose, T.a, T.boxed, T.eos]
        let sync = try LatentReasoningDecoder(
            config: makeConfig(), stepper: ScriptedStepper(script), codec: EmptyObservationCodec(),
            tools: MockTools().tools, seed: 0)
        let syncError = await #expect(throws: InferenceRuntimeError.self) {
            _ = try await sync.run(promptTokens: [T.a], promptEndsInThink: false)
        }
        let pipeline = try ScriptedPipeline(ScriptedStepper(script), config: makeConfig())
        let piped = try LatentReasoningDecoder(
            config: makeConfig(), pipeline: pipeline, codec: EmptyObservationCodec(), tools: MockTools().tools,
            seed: 0)
        let pipedError = await #expect(throws: InferenceRuntimeError.self) {
            _ = try await piped.run(promptTokens: [T.a], promptEndsInThink: false)
        }
        #expect(syncError?.localizedDescription.contains("no tokens") == true)
        #expect(pipedError?.localizedDescription == syncError?.localizedDescription)
    }

    @Test("the pipelined window never encodes ahead past the context; only a step that goes on past it fails")
    func pipelineWindowStopsAtContext() throws {
        // Room for 3 forwards (units 10, 11, 12) of a 10-step run, 3 in flight.
        var window = LatentPipelineWindow(first: 10, firstPosition: 61, maxSteps: 10, maxContextLength: 64)
        #expect(window.lastUnit == 20 && window.encodeLimit == 12)
        var started: [Int] = [window.advance()]
        while window.encodesAhead(depth: 3) { started.append(window.advance()) }
        #expect(started == [10, 11, 12])
        // Steps 11 and 12 go on: their inputs' forwards (units 11, 12) are encoded; nothing more is.
        for step in [11, 12] {
            #expect(!window.canEncode)
            try window.requireForward(ofStep: step)
        }
        // Step 13 can stop (EOS) cleanly, keeping every position; going on would need position 64.
        #expect(window.keptPosition(stop: 13) == 64)
        #expect(throws: InferenceRuntimeError.self) { try window.requireForward(ofStep: 13) }

        // With room to spare, the window runs `depth` ahead and keeps through the stop step's forward.
        var roomy = LatentPipelineWindow(first: 0, firstPosition: 5, maxSteps: 4, maxContextLength: 64)
        _ = roomy.advance()
        while roomy.encodesAhead(depth: 3) { _ = roomy.advance() }
        #expect(roomy.encoded == 2 && roomy.canEncode && roomy.encodeLimit == 4)
        #expect(roomy.keptPosition(stop: 2) == 8)

        // A run that starts past the context still encodes its first unit, whose forward throws.
        let full = LatentPipelineWindow(first: 3, firstPosition: 64, maxSteps: 4, maxContextLength: 64)
        #expect(full.encodeLimit < full.first && !full.encodesAhead(depth: 3))
    }
}
