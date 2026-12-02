// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import CoreAIShared
import Foundation
import FoundationModels

/// Debug-only `--replay-trajectory`: teacher-forces the latent-reasoning decoder along a reference
/// trajectory of the reference engine (a greedy run of its `HybridGenerationEngine`) and records, at
/// every decision, what our loop would have done.
///
/// Text steps feed the reference token; latent steps feed our own `latent_next` and exit exactly
/// where the reference span ended; tool calls feed the reference's observation tokens.

/// The reference trajectory, a JSON object with snake_case keys, token ids from the bundle's
/// tokenizer (`tokenizer(text, add_special_tokens=False)["input_ids"]` for text):
///
/// - `prompt_ids`, `prompt_len`: the chat-formatted prompt and its length;
/// - `generated_ids`: every id after the prompt, `</latent>` included (latent steps are not ids),
///   observations excluded;
/// - `latent_span_steps`, `latent_span_exits`: per span, the vectors fed and how it ended
///   (`anchor`, `max_steps`);
/// - `observations`: per tool call, `after` (the `generated_ids` count when it was fed), `tag`
///   (`python`, `search`), `content` (the call's content), `text` (`<result>…</result>` as fed) and
///   `token_ids` (its tokenization);
/// - `output`, `end_reason`; `end_tool_tag` (`</python>`, `</search>`), required when `end_reason` is
///   `tool_cap`: the stop tag of the final, capped tool request;
/// - optional counters, reported beside ours: `generation_steps`, `latent_steps`, `latent_spans`,
///   `anchor_exits`, `forced_exits`, `python_calls`, `tool_requests`, `turns`.
struct ReplayReference: Decodable {
    struct Observation: Decodable {
        /// Number of `generated_ids` before the observation was fed.
        var after: Int
        /// Tool tag of the call (`python`, `search`).
        var tag: String
        /// The call content `ToolExecutor.extract_content` gave the tool.
        var content: String
        /// `<result>…</result>` as fed.
        var text: String
        /// `tokenizer(text, add_special_tokens=False)["input_ids"]`.
        var tokenIds: [Int32]
    }

    var output: String
    var generatedIds: [Int32]
    var latentSpanSteps: [Int]
    var latentSpanExits: [String]
    var promptLen: Int
    var endReason: String
    var generationSteps: Int?
    var latentSteps: Int?
    var latentSpans: Int?
    var anchorExits: Int?
    var forcedExits: Int?
    var pythonCalls: Int?
    var toolRequests: Int?
    var turns: Int?
    var promptIds: [Int32]
    var observations: [Observation]
    /// Stop tag of a final, capped tool request (`end_reason` `tool_cap`).
    var endToolTag: String?
}

struct ReplayReport: Encodable {
    struct Prompt: Encodable {
        var ourLen: Int
        var refLen: Int
        var equal: Bool
        var firstDiff: Int?
    }
    struct TextDisagreement: Encodable {
        /// Index into the reference `generated_ids`.
        var pos: Int
        var refId: Int32
        var refText: String
        var ourId: Int32
        var ourText: String
        /// Our logit minus the reference token's logit, after penalty and mask (>= 0).
        var margin: Float
        /// The same before the repetition penalty and mask.
        var rawMargin: Float
        var nearTie: Bool
        /// Our mask blocks the reference token.
        var refMasked: Bool
        var context: String
    }
    struct Text: Encodable {
        var steps: Int
        var agree: Int
        var agreementPct: Double
        var nearTieDisagreements: Int
        var realDisagreements: Int
        /// Agreements whose top-2 gap (after penalty and mask) is below the near-tie threshold.
        var fragileAgreements: Int
        var disagreements: [TextDisagreement]
    }
    struct Span: Encodable {
        var index: Int
        /// Position in `generated_ids` of the span's `</latent>`.
        var pos: Int
        var refSteps: Int?
        var refExit: String?
        /// First latent step our exit rule fired (nil: never before the reference exit).
        var ourFirstExit: Int?
        var ourFirstExitKind: String?
        /// `</latent>` logit minus the best other logit when our rule first fired.
        var ourFirstExitMargin: Float?
        /// Our decision at the reference's exit step: `anchor`, `max_steps`, or `stay`.
        var ourDecisionAtRefExit: String?
        var readoutAtRefExit: String?
        /// `</latent>` logit minus the best other logit at the reference's exit step.
        var exitMarginAtRefExit: Float?
        var agree: Bool
    }
    struct Tool: Encodable {
        /// `generated_ids` count when the stop tag was checked.
        var after: Int
        var ourStopTag: String?
        var refStopTag: String?
        var agree: Bool
    }
    struct Observation: Encodable {
        var index: Int
        var refAfter: Int
        var fedAfter: Int
        var contentEqual: Bool?
        var ourContent: String?
        var refContent: String?
        var textEqual: Bool
        var ourText: String?
        var refText: String?
        var tokensEqual: Bool
        var ourTokenCount: Int
        var refTokenCount: Int
        var firstTokenDiff: Int?
    }
    struct Counter: Encodable {
        var ours: Int
        var ref: Int?
    }

    var reference: String
    var nearTieThreshold: Float
    var prompt: Prompt
    var text: Text
    var latentSpans: [Span]
    var latentAgree: Int
    var tools: [Tool]
    var observations: [Observation]
    var ourEndReason: String
    var refEndReason: String
    var endAgree: Bool
    var consumedIds: Int
    var refIds: Int
    var counters: [String: Counter]
    /// Reconstruction failures and other misalignments, in order.
    var issues: [String]
}

final class TrajectoryReplay: LatentReasoningReplay, @unchecked Sendable {
    static let nearTie: Float = 0.25

    let path: String
    let ref: ReplayReference
    let config: LatentReasoningConfig
    let codec: any LatentReasoningTextCodec
    /// The prompt to feed: the reference's.
    var promptTokens: [Int32] { ref.promptIds }
    private let prompt: ReplayReport.Prompt

    private var pos = 0
    private var spanIndex = 0
    private var obsIndex = 0
    private var stopped = false
    private var textSteps = 0
    private var textAgree = 0
    private var fragile = 0
    private var disagreements: [ReplayReport.TextDisagreement] = []
    private var openSpan: ReplayReport.Span?
    private var spans: [ReplayReport.Span] = []
    private var tools: [ReplayReport.Tool] = []
    private var observations: [ReplayReport.Observation] = []
    private var toolContent: String?
    private var issues: [String] = []

    init(path: String, config: LatentReasoningConfig, codec: any LatentReasoningTextCodec, ourPrompt: [Int32]) throws {
        self.path = path
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        self.ref = try decoder.decode(ReplayReference.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        guard ref.endReason != "tool_cap" || ref.endToolTag != nil else {
            throw InferenceRuntimeError.invalidArgument(
                "\(path): end_reason tool_cap needs end_tool_tag, the stop tag of the capped tool request")
        }
        self.config = config
        self.codec = codec
        let firstDiff = Self.firstDiff(ourPrompt, ref.promptIds)
        self.prompt = .init(
            ourLen: ourPrompt.count, refLen: ref.promptIds.count, equal: firstDiff == nil, firstDiff: firstDiff)
        if let firstDiff {
            issues.append(
                "prompt: our \(ourPrompt.count) tokens differ from the reference's \(ref.promptIds.count) at \(firstDiff); feeding the reference's"
            )
        }
        if ref.promptIds.count != ref.promptLen {
            issues.append("prompt: prompt_ids has \(ref.promptIds.count) tokens, prompt_len is \(ref.promptLen)")
        }
    }

    private func text(_ ids: some Collection<Int32>) -> String { codec.decode(Array(ids)) }

    private func issue(_ message: String) {
        issues.append(message)
        FileHandle.standardError.write(Data("replay: \(message)\n".utf8))
    }

    /// First index where `a` and `b` differ (the shorter length when one is a prefix), or nil.
    private static func firstDiff(_ a: [Int32], _ b: [Int32]) -> Int? {
        zip(a, b).enumerated().first { $0.element.0 != $0.element.1 }?.offset
            ?? (a.count == b.count ? nil : min(a.count, b.count))
    }

    /// Logit of `id` minus the best other finite logit.
    private static func gap(_ logits: [LogitsScalarType], of id: Int32) -> Float {
        var best = -Float.infinity
        for (i, v) in logits.enumerated() where i != Int(id) { best = max(best, Float(v)) }
        return Float(logits[Int(id)]) - best
    }

    // MARK: LatentReasoningReplay

    func textToken(ours: Int32, logits: [LogitsScalarType], rawLogits: [LogitsScalarType]) -> Int32? {
        if stopped { return nil }
        if obsIndex < ref.observations.count && ref.observations[obsIndex].after < pos {
            issue(
                "observation \(obsIndex) (after generated_ids[\(ref.observations[obsIndex].after)]) was never fed; our loop is decoding at \(pos)"
            )
            stopped = true
            return nil
        }
        guard pos < ref.generatedIds.count else {
            issue(
                "our loop wants text token \(ours) \(text([ours]).debugDescription) after the reference ended (\(ref.endReason)) at \(pos)"
            )
            stopped = true
            return nil
        }
        let refId = ref.generatedIds[pos]
        if refId == config.latentCloseTokenId {
            issue("generated_ids[\(pos)] closes a latent span but our loop is in text mode")
            stopped = true
            return nil
        }
        textSteps += 1
        if ours == refId {
            textAgree += 1
            if Self.gap(logits, of: ours) < Self.nearTie { fragile += 1 }
        } else {
            let margin = Float(logits[Int(ours)]) - Float(logits[Int(refId)])
            disagreements.append(
                .init(
                    pos: pos, refId: refId, refText: text([refId]), ourId: ours, ourText: text([ours]),
                    margin: margin, rawMargin: Float(rawLogits[Int(ours)]) - Float(rawLogits[Int(refId)]),
                    nearTie: margin < Self.nearTie, refMasked: !Float(logits[Int(refId)]).isFinite,
                    context: text(ref.generatedIds[max(0, pos - 12)..<pos])))
        }
        pos += 1
        return refId
    }

    func latentExit(ours: Bool?, stepsInSpan: Int, readout: Int32, logits: [LogitsScalarType]) -> Bool? {
        if openSpan == nil {
            let known = spanIndex < ref.latentSpanSteps.count
            if !known { issue("our loop opens latent span \(spanIndex) the reference does not have") }
            openSpan = .init(
                index: spanIndex, pos: pos, refSteps: known ? ref.latentSpanSteps[spanIndex] : nil,
                refExit: known ? ref.latentSpanExits[spanIndex] : nil, agree: false)
        }
        let kind = ours.map { $0 ? "max_steps" : "anchor" }
        if let kind, openSpan!.ourFirstExit == nil {
            openSpan!.ourFirstExit = stepsInSpan
            openSpan!.ourFirstExitKind = kind
            openSpan!.ourFirstExitMargin = Self.gap(logits, of: config.latentCloseTokenId)
        }
        guard var span = openSpan, let refSteps = span.refSteps, let refExit = span.refExit else { return ours }
        if stepsInSpan < refSteps { return nil }
        if stepsInSpan > refSteps {
            issue("latent span \(span.index) runs past the reference's \(refSteps) steps")
            return ours
        }
        span.ourDecisionAtRefExit = kind ?? "stay"
        span.readoutAtRefExit = text([readout])
        span.exitMarginAtRefExit = Self.gap(logits, of: config.latentCloseTokenId)
        span.agree = span.ourFirstExit == refSteps && span.ourFirstExitKind == refExit
        span.pos = pos
        if pos < ref.generatedIds.count && ref.generatedIds[pos] == config.latentCloseTokenId {
            pos += 1
        } else {
            issue("latent span \(span.index) ends after \(refSteps) steps but generated_ids[\(pos)] is not </latent>")
        }
        spans.append(span)
        openSpan = nil
        spanIndex += 1
        return ours ?? (refExit == "max_steps")
    }

    func toolStopTag(ours: String?) -> String? {
        let refTag: String?
        if obsIndex < ref.observations.count && ref.observations[obsIndex].after == pos {
            refTag = "</\(ref.observations[obsIndex].tag)>"
        } else if pos == ref.generatedIds.count && ref.endReason == "tool_cap" {
            // Recorded by the reference (required for tool_cap when the file loads).
            refTag = ref.endToolTag
        } else {
            refTag = nil
        }
        if ours != nil || refTag != nil {
            tools.append(.init(after: pos, ourStopTag: ours, refStopTag: refTag, agree: ours == refTag))
            if ours != refTag {
                issue(
                    "after generated_ids[..<\(pos)] our stop tag is \(ours ?? "none"), the reference's \(refTag ?? "none")"
                )
            }
        }
        return refTag
    }

    func observationTokens(resultText: String, ours: [Int32]) -> [Int32] {
        guard obsIndex < ref.observations.count else {
            issue("our loop feeds an observation the reference does not have: \(resultText.debugDescription)")
            return ours
        }
        let o = ref.observations[obsIndex]
        let firstDiff = Self.firstDiff(ours, o.tokenIds)
        let contentEqual = toolContent.map { $0 == o.content }
        let textEqual = resultText == o.text
        observations.append(
            .init(
                index: obsIndex, refAfter: o.after, fedAfter: pos, contentEqual: contentEqual,
                ourContent: contentEqual == false ? toolContent : nil,
                refContent: contentEqual == false ? o.content : nil, textEqual: textEqual,
                ourText: textEqual ? nil : resultText, refText: textEqual ? nil : o.text,
                tokensEqual: firstDiff == nil, ourTokenCount: ours.count, refTokenCount: o.tokenIds.count,
                firstTokenDiff: firstDiff))
        if o.after != pos { issue("observation \(obsIndex) fed after \(pos) ids, the reference's after \(o.after)") }
        if !textEqual { issue("observation \(obsIndex) text differs from the reference's") }
        if firstDiff != nil { issue("observation \(obsIndex): our tokenization differs at token \(firstDiff!)") }
        toolContent = nil
        obsIndex += 1
        return o.tokenIds
    }

    /// Body of the reference observation about to be fed, for the replay tool executor.
    func toolResult(tag: String, content: String) -> String {
        toolContent = content
        guard obsIndex < ref.observations.count else { return "" }
        let text = ref.observations[obsIndex].text
        guard text.hasPrefix("<result>"), text.hasSuffix("</result>") else { return text }
        return String(text.dropFirst("<result>".count).dropLast("</result>".count))
    }

    // MARK: Report

    func report(result: LatentReasoningResult) -> ReplayReport {
        if var span = openSpan {
            span.pos = pos
            spans.append(span)
            issues.append("latent span \(span.index) still open at the end (\(result.endReason))")
            openSpan = nil
        }
        if !stopped && pos < ref.generatedIds.count {
            issues.append(
                "our loop ended (\(result.endReason)) after \(pos) of \(ref.generatedIds.count) reference ids")
        }
        if spanIndex < ref.latentSpanSteps.count {
            issues.append("replayed \(spanIndex) of \(ref.latentSpanSteps.count) reference latent spans")
        }
        if obsIndex < ref.observations.count {
            issues.append("fed \(obsIndex) of \(ref.observations.count) reference observations")
        }
        let nearTies = disagreements.filter(\.nearTie).count
        let counters: [String: ReplayReport.Counter] = [
            "generation_steps": .init(ours: result.generationSteps, ref: ref.generationSteps),
            "latent_steps": .init(ours: result.latentSteps, ref: ref.latentSteps),
            "latent_spans": .init(ours: result.latentSpans, ref: ref.latentSpans),
            "anchor_exits": .init(ours: result.anchorExits, ref: ref.anchorExits),
            "forced_exits": .init(ours: result.forcedExits, ref: ref.forcedExits),
            "python_calls": .init(ours: result.pythonCalls, ref: ref.pythonCalls),
            "tool_requests": .init(ours: result.toolRequests, ref: ref.toolRequests),
            "turns": .init(ours: result.turns, ref: ref.turns),
        ]
        for (name, c) in counters.sorted(by: { $0.key < $1.key }) where c.ref != nil && c.ref != c.ours {
            issues.append("\(name): ours \(c.ours), reference \(c.ref!)")
        }
        return ReplayReport(
            reference: path, nearTieThreshold: Self.nearTie, prompt: prompt,
            text: .init(
                steps: textSteps, agree: textAgree,
                agreementPct: textSteps > 0 ? 100 * Double(textAgree) / Double(textSteps) : 0,
                nearTieDisagreements: nearTies, realDisagreements: disagreements.count - nearTies,
                fragileAgreements: fragile, disagreements: disagreements),
            latentSpans: spans, latentAgree: spans.filter(\.agree).count, tools: tools, observations: observations,
            ourEndReason: result.endReason, refEndReason: ref.endReason, endAgree: result.endReason == ref.endReason,
            consumedIds: pos, refIds: ref.generatedIds.count, counters: counters, issues: issues)
    }
}

/// A tool named after a reference trajectory's tool tag (`python` or `search`) that answers each
/// call with the body of the reference observation about to be fed, instead of running anything.
struct ReplayTool: Tool {
    let name: String
    let replay: TrajectoryReplay

    var description: String { "Replays the reference trajectory's \(name) observations." }

    /// The tag's content under the decoder's argument name for it (`code` or `query`).
    func call(arguments: GeneratedContent) async throws -> String {
        let content = try arguments.value(
            String.self, forProperty: LatentReasoningDecoder.toolArgumentNames[name] ?? name)
        return replay.toolResult(tag: name, content: content)
    }

    /// A replay tool for every tag the decoder calls tools for.
    static func tools(replay: TrajectoryReplay) -> [LatentReasoningTool] {
        LatentReasoningDecoder.toolArgumentNames.keys.sorted().map {
            LatentReasoningTool(ReplayTool(name: $0, replay: replay))
        }
    }
}
