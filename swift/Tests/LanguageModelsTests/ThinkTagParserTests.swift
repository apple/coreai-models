// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import FoundationModels
import TestUtilities
import Testing

@testable import CoreAILanguageModels

#if (arch(arm64) || arch(arm64e)) && canImport(CoreAI)

/// Bare-essentials coverage for `ThinkTagParser`. Pins the four behaviors
/// most likely to regress: full passthrough on non-reasoning models, a
/// complete in-one-chunk block, marker straddling two consumes (the
/// streaming buffer), and the end-of-stream flush path.
@Suite("ThinkTagParser — Tag-pair mode")
struct ThinkTagParserTests {
    @Test("No markers in stream — all input is emitted as .text")
    func passthroughWhenNoMarkers() {
        var parser = ThinkTagParser()
        let events = parser.consume("Hello, world!") + parser.flush()
        #expect(eventStrings(events, kind: .text) == ["Hello, world!"])
        #expect(eventStrings(events, kind: .reasoning).isEmpty)
    }

    @Test("Full block in one consume — text/reasoning/text split correctly")
    func fullBlockInOneConsume() {
        var parser = ThinkTagParser()
        let events = parser.consume("before<think>thoughts</think>after") + parser.flush()
        #expect(eventStrings(events, kind: .text) == ["before", "after"])
        #expect(eventStrings(events, kind: .reasoning) == ["thoughts"])
    }

    @Test("Marker split across consumes — buffer holds back partial match")
    func markerStraddlesTwoConsumes() {
        var parser = ThinkTagParser()
        // First chunk ends in "<thi" — a prefix of the open marker. Parser must
        // hold it (no .text("<thi") leaks) until the next chunk disambiguates.
        var events = parser.consume("before<thi")
        #expect(eventStrings(events, kind: .text) == ["before"])
        events += parser.consume("nk>thoughts</think>after")
        events += parser.flush()
        #expect(eventStrings(events, kind: .text) == ["before", "after"])
        #expect(eventStrings(events, kind: .reasoning) == ["thoughts"])
    }

    @Test("Unclosed <think> at EOS — flush drains held buffer as .reasoning")
    func unclosedThinkAtEndOfStream() {
        var parser = ThinkTagParser()
        let events = parser.consume("<think>unterminated thoughts") + parser.flush()
        #expect(eventStrings(events, kind: .text).isEmpty)
        #expect(eventStrings(events, kind: .reasoning) == ["unterminated thoughts"])
    }

    @Test("Prompt ends in <think> — output starts as reasoning, the close splits it")
    func promptOpensReasoning() {
        let format = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
        var parser = ThinkTagParser(format: format, startsInReasoning: true)
        let events = parser.consume("thoughts</think>\n\nanswer") + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["thoughts"])
        #expect(eventStrings(events, kind: .text) == ["\n\nanswer"])
    }

    @Test("A prompt tail opens reasoning only when it ends in the open marker")
    func promptTailDetection() {
        let format = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
        // Qwen3 with thinking on, and with it off (an empty block).
        #expect(ThinkTagParser.promptOpensReasoning("<|im_start|>assistant\n<think>\n", format: format))
        #expect(!ThinkTagParser.promptOpensReasoning("assistant\n<think>\n\n</think>\n\n", format: format))
        #expect(!ThinkTagParser.promptOpensReasoning("<|im_start|>assistant\n", format: format))
        #expect(!ThinkTagParser.promptOpensReasoning("<think>\nquoted", format: format))
    }

    // MARK: - Helpers

    private enum EventKind { case text, reasoning }

    private func eventStrings(_ events: [ThinkTagParser.Event], kind: EventKind) -> [String] {
        events.compactMap { event in
            switch (event, kind) {
            case (.text(let s), .text): return s
            case (.reasoning(let s), .reasoning): return s
            default: return nil
            }
        }
    }
}

/// A tool call a reasoning model writes before it closes `</think>`. Only text outside reasoning
/// reaches the tool call parser, so a call left in reasoning is shown and never run.
@Suite("ThinkTagParser — A tool call before the close")
struct ThinkTagParserToolCallExitTests {
    /// What Qwen3.6 wrote after a prompt that opened `<think>`: the call comes before any `</think>`.
    static let output = """
        The binary is built, so run it on 0.
        <tool_call>
        <function=bash>
        <parameter=command>
        echo "0" | /tmp/even_odd 2>&1
        </parameter>
        </function>
        </tool_call>
        """

    static let reasoning = "The binary is built, so run it on 0.\n"
    static let format = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
    static let toolCall = ThinkTagParser.ExitMarker(open: "<tool_call>", close: "</tool_call>", format: .json)
    static let ls = #"<tool_call>{"name":"ls","arguments":{}}</tool_call>"#

    struct Result: Equatable {
        var reasoning: String
        var text: String
        var calls: [String]
        var arguments: [String]
    }

    /// The reasoning, the text and the tool calls `deltas` come to, fed through both parsers in the
    /// order the server feeds them.
    static func run(_ deltas: [String], exitMarker: ThinkTagParser.ExitMarker? = toolCall) -> Result {
        run(
            deltas, through: ThinkTagParser(format: format, startsInReasoning: true, exitMarker: exitMarker),
            markers: exitMarker ?? toolCall)
    }

    /// `run` through `think`, with a tool call parser for `markers`.
    static func run(_ deltas: [String], through think: ThinkTagParser, markers: ThinkTagParser.ExitMarker)
        -> Result
    {
        var think = think
        var tools = ToolCallParser(openMarker: markers.open, closeMarker: markers.close, format: markers.format)
        var result = Result(reasoning: "", text: "", calls: [], arguments: [])
        var toolEvents: [ToolCallParser.Event] = []
        for event in deltas.flatMap({ think.consume($0) }) + think.flush() {
            switch event {
            case .reasoning(let r): result.reasoning += r
            case .text(let t): toolEvents += tools.consume(t)
            }
        }
        for event in toolEvents + tools.flush() {
            switch event {
            case .text(let t): result.text += t
            case .toolCall(_, let name, let args):
                result.calls.append(name)
                result.arguments.append(args)
            }
        }
        return result
    }

    /// `run` on `text` whole and split at every character, which must all agree.
    static func runSplit(_ text: String, exitMarker: ThinkTagParser.ExitMarker? = toolCall) -> Result {
        let whole = run([text], exitMarker: exitMarker)
        for offset in 1..<text.count {
            let at = text.index(text.startIndex, offsetBy: offset)
            let split = run([String(text[..<at]), String(text[at...])], exitMarker: exitMarker)
            #expect(split == whole, "split at \(offset)")
            if split != whole { break }
        }
        #expect(run(text.map { String($0) }, exitMarker: exitMarker) == whole, "a character at a time")
        return whole
    }

    static func command(_ arguments: String) -> String? {
        let object = try? JSONSerialization.jsonObject(with: Data(arguments.utf8)) as? [String: Any]
        return object?["command"] as? String
    }

    @Test("Without an exit marker, a call before the close stays reasoning and is never parsed")
    func callIsReasoningWithoutExitMarkers() {
        let result = Self.run([Self.output], exitMarker: nil)
        #expect(result.reasoning.contains("<tool_call>"))
        #expect(result.calls.isEmpty)
    }

    @Test("A tool call's open marker ends the reasoning, and the call reaches the tool call parser")
    func callEndsReasoning() throws {
        let result = Self.runSplit(Self.output)
        #expect(result.reasoning == Self.reasoning)
        #expect(result.calls == ["bash"])
        let arguments = try #require(result.arguments.first)
        #expect(Self.command(arguments)?.contains(#"echo "0" | /tmp/even_odd 2>&1"#) == true)
    }

    @Test("A close written after the call closes nothing, and is dropped rather than shown")
    func lateCloseIsDropped() {
        let result = Self.runSplit(Self.output + "\n</think>\nDone.")
        #expect(result.calls == ["bash"])
        #expect(!result.text.contains("</think>") && result.text.contains("Done."))
    }

    @Test("A close inside a call's arguments is part of them")
    func closeInArgumentsIsKept() throws {
        let call = #"<tool_call>{"name":"bash","arguments":{"command":"grep '</think>' log"}}</tool_call>"#
        let result = Self.runSplit("Search the log.\n" + call + "\n</think>\n")
        #expect(result.reasoning == "Search the log.\n")
        let arguments = try #require(result.arguments.first)
        #expect(Self.command(arguments) == "grep '</think>' log")
        #expect(!result.text.contains("</think>"))
    }

    @Test("Two calls before the close are both parsed, and the late close dropped")
    func twoCalls() {
        let result = Self.runSplit("Look first.\n" + Self.ls + "\n" + Self.ls + "\n</think>")
        #expect(result.calls == ["ls", "ls"])
        #expect(!result.text.contains("</think>"))
    }

    @Test("An open marker the reasoning only mentions stays reasoning, and the answer after it is kept")
    func mentionStaysReasoning() {
        let result = Self.runSplit("Calls go in <tool_call> tags.</think>\nThe answer is 4.")
        #expect(result.reasoning == "Calls go in <tool_call> tags.")
        #expect(result.text == "\nThe answer is 4.")
        #expect(result.calls.isEmpty)
    }

    @Test("A mention, then a real call after the close: the mention is reasoning and the call parses")
    func mentionThenCall() {
        let result = Self.runSplit("Calls go in <tool_call> tags.</think>\nListing.\n" + Self.ls)
        #expect(result.reasoning == "Calls go in <tool_call> tags.")
        #expect(result.calls == ["ls"])
        #expect(result.text.contains("Listing."))
    }

    @Test("A call the stream cuts off before it closes is reasoning, as it was")
    func cutOffCallIsReasoning() {
        let cut = String(Self.output.dropLast(20))
        let result = Self.run([cut])
        #expect(result.reasoning == cut)
        #expect(result.calls.isEmpty && result.text.isEmpty)
    }

    @Test("A new block after the call is reasoning, closed by its own close")
    func newBlockAfterCall() {
        let result = Self.runSplit(Self.output + "\n<think>again</think>Done.")
        #expect(result.calls == ["bash"])
        #expect(result.reasoning == Self.reasoning + "again")
        #expect(result.text.hasSuffix("Done."))
    }

    @Test("A turn that closes its reasoning before the call parses as it always did")
    func closedReasoningIsUnchanged() {
        let turn = "Run it.</think>\n" + Self.output.replacingOccurrences(of: Self.reasoning, with: "")
        let with = Self.run([turn])
        let without = Self.run([turn], exitMarker: nil)
        #expect(with == without)
        #expect(with.reasoning == "Run it." && with.calls == ["bash"])
    }

    @Test("A mention, then a real call with no close between: the mention is reasoning and the call parses")
    func mentionThenCallInReasoning() {
        let result = Self.runSplit("Calls go in <tool_call> tags. So:\n" + Self.ls)
        #expect(result.reasoning == "Calls go in <tool_call> tags. So:\n")
        #expect(result.calls == ["ls"])
    }

    @Test("A mention is known as soon as the text after it is, so the answer streams")
    func mentionDoesNotHoldTheAnswer() {
        var parser = ThinkTagParser(format: Self.format, startsInReasoning: true, exitMarker: Self.toolCall)
        let events = ["Calls go in <tool_call>", " tags.", "</think>", "The answer"].flatMap { parser.consume($0) }
        let text = events.compactMap { if case .text(let t) = $0 { return t } else { return nil } }.joined()
        #expect(text == "The answer")
    }

    @Test("A close marker in the answer after a mention is the answer's")
    func closeInAnswerAfterMention() {
        let result = Self.runSplit("Use <tool_call> tags.</think>\nWrap JSON then end with </tool_call>.")
        #expect(result.reasoning == "Use <tool_call> tags.")
        #expect(result.text == "\nWrap JSON then end with </tool_call>.")
    }

    @Test("A later call keeps a close in its arguments, and the late close is dropped")
    func secondCallKeepsCloseInArguments() throws {
        let grep = #"<tool_call>{"name":"bash","arguments":{"command":"grep '</think>' log"}}</tool_call>"#
        let result = Self.runSplit("Look.\n" + Self.ls + "\n" + grep + "\n</think>\nDone.")
        #expect(result.calls == ["ls", "bash"])
        #expect(Self.command(try #require(result.arguments.last)) == "grep '</think>' log")
        #expect(!result.text.contains("</think>") && result.text.hasSuffix("Done."))
    }

    @Test("A marker pair whose body is not a call stays reasoning")
    func nonCallMarkerPairIsReasoning() {
        for reasoning in [
            "Tools must go within <tool_call></tool_call> XML tags, but no tool is needed.\n",
            "x <tool_call>\n{not json}\n</tool_call> so I'll answer.\n",
        ] {
            let result = Self.runSplit(reasoning + "</think>Paris.")
            #expect(result.reasoning == reasoning)
            #expect(result.text == "Paris.")
            #expect(result.calls.isEmpty)
        }
    }

    @Test("A malformed tool call block after the close is text, not reasoning")
    func malformedBlockAfterCloseIsText() {
        let unread = #"<tool_call>{'name': 'write', 'arguments': {}}</tool_call>"#
        let result = Self.runSplit("Thinking.\n</think>" + unread + "\nDone.")
        #expect(result.reasoning == "Thinking.\n")
        #expect(result.calls.isEmpty)
        #expect(result.text == unread + "\nDone.")
    }

    @Test("A draft block that runs into a real call before the close stays reasoning, call and all")
    func draftRunningIntoCallIsReasoning() {
        let draft = "Plan. <tool_call>{'name': 'f'} oops, fixing: " + Self.ls + "\n"
        let result = Self.runSplit(draft + "</think>Done.")
        #expect(result.reasoning == draft)
        #expect(result.calls.isEmpty)
        #expect(result.text == "Done.")
    }

    @Test("A repeated open marker in the reasoning is a mention, and the call after it still ends the reasoning")
    func repeatedOpenMarkerEndsReasoning() {
        let result = Self.runSplit("Look first.\n<tool_call>\n" + Self.ls + "\n</think>")
        #expect(result.reasoning == "Look first.\n<tool_call>\n")
        #expect(result.calls == ["ls"])
        #expect(result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    @Test("Text between a call and the close makes it a draft, which stays reasoning")
    func callFollowedByTextIsReasoning() {
        for after in [" I used <tool_call> tags.", "\nWaiting for the result.\n"] {
            let result = Self.runSplit(Self.ls + after + "</think>Answer.")
            #expect(result.reasoning == Self.ls + after)
            #expect(result.text == "Answer.")
            #expect(result.calls.isEmpty)
        }
    }

    @Test("A call drafted and retracted stays reasoning, and the call after the close runs")
    func retractedDraftIsReasoning() {
        let rm = #"<tool_call>{"name":"rm","arguments":{"path":"/tmp/x"}}</tool_call>"#
        let reasoning = "Let me try " + rm + " wait, that is wrong, I should list first."
        let result = Self.runSplit(reasoning + "</think>\n" + Self.ls)
        #expect(result.reasoning == reasoning)
        #expect(result.calls == ["ls"])
        #expect(!result.text.contains("wait"))
    }

    @Test("A later call the stream cuts off is reasoning, and the calls before it still parse")
    func cutOffLaterCallIsReasoning() {
        let cut = #"<tool_call>{"name":"bash","arguments":{"#
        let result = Self.run([Self.ls + "\n" + cut])
        #expect(result.calls == ["ls"])
        #expect(result.reasoning == cut)
    }

    @Test("A newline-closed format: a mention before the newline stays reasoning, and a call parses")
    func newlineClosedFormat() {
        let mistral = ThinkTagParser.ExitMarker(open: "[TOOL_CALLS]", close: "\n", format: .json)
        let mention = Self.runSplit("[TOOL_CALLS] starts a call.\n</think>Answer.", exitMarker: mistral)
        #expect(mention.reasoning == "[TOOL_CALLS] starts a call.\n")
        #expect(mention.text == "Answer." && mention.calls.isEmpty)
        let call = Self.runSplit(#"Listing.[TOOL_CALLS][{"name":"ls","arguments":{}}]"# + "\n", exitMarker: mistral)
        #expect(call.reasoning == "Listing.")
        #expect(call.calls == ["ls"])
    }

    @Test("The executor's parser ends reasoning at a call only when tools are offered, and not at a draft")
    func executorParser() {
        let detection = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)
        let rm = #"<tool_call>{"name":"rm","arguments":{"path":"/tmp/x"}}</tool_call>"#
        let draft = "Let me try " + rm + " wait, I should list first."
        func run(_ text: String, offersTools: Bool) -> Result {
            Self.run(
                [text],
                through: CoreAILanguageModel.CoreAIExecutor.makeThinkParser(
                    format: Self.format, startsInReasoning: true, toolCallDetection: detection,
                    offersTools: offersTools),
                markers: Self.toolCall)
        }
        let offered = run(draft + "</think>\n" + Self.ls, offersTools: true)
        #expect(offered.reasoning == draft && offered.calls == ["ls"])
        #expect(run("Listing.\n" + Self.ls, offersTools: true).calls == ["ls"])
        #expect(run("Listing.\n" + Self.ls, offersTools: false).calls.isEmpty)
    }

    @Test("A held call is read in time linear in its length")
    func heldCallIsLinear() {
        var parser = ThinkTagParser(format: Self.format, startsInReasoning: true, exitMarker: Self.toolCall)
        let deltas = 20_000
        let clock = ContinuousClock()
        let elapsed = clock.measure {
            _ = parser.consume(#"<tool_call>{"name":"write","arguments":{"content":""#)
            for _ in 0..<deltas { _ = parser.consume("abcd") }
            _ = parser.consume(#""}}</tool_call>"#)
            _ = parser.flush()
        }
        // Rescanning the held text on every delta took about 10 s for 16,000 of them.
        #expect(elapsed < .seconds(2))
    }

    @Test("Outside reasoning an exit marker means nothing to the parser, and a later block still opens")
    func exitMarkerOutsideReasoning() {
        var parser = ThinkTagParser(format: Self.format, exitMarker: Self.toolCall)
        let events = parser.consume("<tool_call>x</tool_call><think>more</think>end") + parser.flush()
        let text = events.compactMap { if case .text(let t) = $0 { return t } else { return nil } }.joined()
        let reasoning = events.compactMap { if case .reasoning(let r) = $0 { return r } else { return nil } }
        #expect(text == "<tool_call>x</tool_call>end")
        #expect(reasoning == ["more"])
    }
}

@Suite("ThinkTagParser — Agentic mode")
struct ThinkTagParserAgenticTests {
    private let format = ThinkTagParser.Format.agentic(
        selfMarker: "to=self<|message|>",
        userMarker: "to=user<|message|>",
        endOfMessage: "<|eom|>",
        endOfTurn: "<|eot|>"
    )

    @Test("Single reasoning + response turn")
    func singleTurn() {
        var parser = ThinkTagParser(format: format)
        let input = "thinking here<|eom|>visible response<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["thinking here"])
        #expect(eventStrings(events, kind: .text) == ["visible response"])
    }

    @Test("Multiple reasoning segments before response")
    func multipleReasoningSegments() {
        var parser = ThinkTagParser(format: format)
        let input = "step 1<|eom|>to=self<|message|>step 2<|eom|>to=user<|message|>answer<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["step 1", "step 2"])
        #expect(eventStrings(events, kind: .text) == ["answer"])
    }

    @Test("Starts in reasoning mode (agentic default)")
    func startsInReasoning() {
        var parser = ThinkTagParser(format: format)
        let events = parser.consume("initial thought") + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["initial thought"])
        #expect(eventStrings(events, kind: .text).isEmpty)
    }

    @Test("Switch from user back to self (multi-turn)")
    func multiTurnSwitching() {
        var parser = ThinkTagParser(format: format)
        let input =
            "thought<|eom|>to=user<|message|>reply 1<|eot|>to=self<|message|>more thought<|eom|>to=user<|message|>reply 2<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["thought", "more thought"])
        #expect(eventStrings(events, kind: .text) == ["reply 1", "reply 2"])
    }

    @Test("Marker split across consumes")
    func markerStraddlesTwoConsumes() {
        var parser = ThinkTagParser(format: format)
        // Split "<|eom|>" across two chunks
        var events = parser.consume("thinking<|eo")
        #expect(eventStrings(events, kind: .reasoning).isEmpty)
        events += parser.consume("m|>to=user<|message|>response<|eot|>")
        events += parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["thinking"])
        #expect(eventStrings(events, kind: .text) == ["response"])
    }

    @Test("Token-by-token streaming")
    func tokenByToken() {
        var parser = ThinkTagParser(format: format)
        let input = "think<|eom|>to=user<|message|>hi<|eot|>"
        var events: [ThinkTagParser.Event] = []
        for char in input {
            events += parser.consume(String(char))
        }
        events += parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["think"])
        #expect(eventStrings(events, kind: .text) == ["hi"])
    }

    @Test("User marker directly transitions from reasoning (no eom)")
    func userMarkerDirectTransition() {
        var parser = ThinkTagParser(format: format)
        let input = "reasoning content to=user<|message|>visible<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["reasoning content "])
        #expect(eventStrings(events, kind: .text) == ["visible"])
    }

    @Test("Empty reasoning segment")
    func emptyReasoning() {
        var parser = ThinkTagParser(format: format)
        let input = "<|eom|>to=user<|message|>just response<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning).isEmpty)
        #expect(eventStrings(events, kind: .text) == ["just response"])
    }

    @Test("Unclosed reasoning at EOS — flush drains as .reasoning")
    func unclosedReasoningAtEOS() {
        var parser = ThinkTagParser(format: format)
        let events = parser.consume("partial thought without end") + parser.flush()
        let allReasoning = eventStrings(events, kind: .reasoning).joined()
        #expect(allReasoning == "partial thought without end")
        #expect(eventStrings(events, kind: .text).isEmpty)
    }

    @Test("Repeated eom without intervening content — malformed, best-effort")
    func repeatedEomNoContent() {
        var parser = ThinkTagParser(format: format)
        // Double <|eom|> is malformed — second one leaks as text prefix since
        // the parser is already in user mode and doesn't recognize it
        let input = "<|eom|><|eom|>to=user<|message|>response<|eot|>"
        let events = parser.consume(input) + parser.flush()
        let allText = eventStrings(events, kind: .text).joined()
        #expect(allText.contains("response"))
    }

    @Test("Markers embedded in content don't confuse parser")
    func markersInContent() {
        var parser = ThinkTagParser(format: format)
        // The text "discuss eom behavior" shouldn't trigger on "eom" substring
        let input = "discuss eom behavior<|eom|>to=user<|message|>ok<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["discuss eom behavior"])
        #expect(eventStrings(events, kind: .text) == ["ok"])
    }

    @Test("Very long reasoning segment")
    func longReasoningSegment() {
        var parser = ThinkTagParser(format: format)
        let longText = String(repeating: "reasoning step. ", count: 100)
        let input = "\(longText)<|eom|>to=user<|message|>done<|eot|>"
        let events = parser.consume(input) + parser.flush()
        let allReasoning = eventStrings(events, kind: .reasoning).joined()
        #expect(allReasoning == longText)
        #expect(eventStrings(events, kind: .text) == ["done"])
    }

    @Test("Newlines and special characters in content")
    func specialCharsInContent() {
        var parser = ThinkTagParser(format: format)
        let input = "line1\nline2\ttab<|eom|>to=user<|message|>hello 🌍<|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning) == ["line1\nline2\ttab"])
        #expect(eventStrings(events, kind: .text) == ["hello 🌍"])
    }

    @Test("Empty buffer — consume empty string produces no events")
    func emptyConsume() {
        var parser = ThinkTagParser(format: format)
        let events = parser.consume("") + parser.flush()
        #expect(events.isEmpty)
    }

    @Test("Only end markers, no content")
    func onlyMarkers() {
        var parser = ThinkTagParser(format: format)
        let input = "<|eom|>to=user<|message|><|eot|>to=self<|message|><|eom|>to=user<|message|><|eot|>"
        let events = parser.consume(input) + parser.flush()
        #expect(eventStrings(events, kind: .reasoning).isEmpty)
        #expect(eventStrings(events, kind: .text).isEmpty)
    }

    // MARK: - Helpers

    private enum EventKind { case text, reasoning }

    private func eventStrings(_ events: [ThinkTagParser.Event], kind: EventKind) -> [String] {
        events.compactMap { event in
            switch (event, kind) {
            case (.text(let s), .text): return s
            case (.reasoning(let s), .reasoning): return s
            default: return nil
            }
        }
    }
}

@Suite("ThinkTagParser — Format detection")
struct ThinkTagParserDetectionTests {
    @Test("Tokenizer with think tags detects tag-pair format")
    func detectsTagPairForThinkTokens() {
        let tokenizer = MockTokenizer(vocab: [
            "<think>": 100, "</think>": 101,
            "<eos>": 2,
        ])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .tagPair(let open, let close) = format else {
            Issue.record("Expected .tagPair, got \(format)")
            return
        }
        #expect(open == "<think>")
        #expect(close == "</think>")
    }

    @Test("Agentic tokenizer (eom+eot+message) detects agentic format")
    func detectsAgenticFormat() {
        let tokenizer = MockTokenizer(vocab: [
            "<|eom|>": 200, "<|eot|>": 201,
            "<|message|>": 202,
            "<eos>": 2,
        ])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .agentic(let selfM, let userM, let eom, let eot) = format else {
            Issue.record("Expected .agentic, got \(format)")
            return
        }
        #expect(selfM == "to=self<|message|>")
        #expect(userM == "to=user<|message|>")
        #expect(eom == "<|eom|>")
        #expect(eot == "<|eot|>")
    }

    @Test("Tokenizer with reasoning_start/end detects that variant")
    func detectsReasoningStartEnd() {
        let tokenizer = MockTokenizer(vocab: [
            "<|reasoning_start|>": 300, "<|reasoning_end|>": 301,
            "<eos>": 2,
        ])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .tagPair(let open, let close) = format else {
            Issue.record("Expected .tagPair, got \(format)")
            return
        }
        #expect(open == "<|reasoning_start|>")
        #expect(close == "<|reasoning_end|>")
    }

    @Test("Plain tokenizer (no special tokens) falls back to <think>")
    func fallbackToThinkTags() {
        let tokenizer = MockTokenizer(vocab: ["<eos>": 2])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .tagPair(let open, let close) = format else {
            Issue.record("Expected .tagPair, got \(format)")
            return
        }
        #expect(open == "<think>")
        #expect(close == "</think>")
    }

    @Test("Agentic format takes priority over tag-pair when both present")
    func agenticPriorityOverTagPair() {
        let tokenizer = MockTokenizer(vocab: [
            "<think>": 100, "</think>": 101,
            "<|eom|>": 200, "<|eot|>": 201,
            "<|message|>": 202,
            "<eos>": 2,
        ])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .agentic = format else {
            Issue.record("Expected .agentic (priority), got \(format)")
            return
        }
    }

    @Test("eom+eot without message token falls back to tag-pair")
    func eomEotWithoutMessageFallsBack() {
        let tokenizer = MockTokenizer(vocab: [
            "<|eom|>": 200, "<|eot|>": 201,
            "<eos>": 2,
        ])
        let format = detectThinkingFormat(using: tokenizer)
        guard case .tagPair = format else {
            Issue.record("Expected .tagPair fallback, got \(format)")
            return
        }
    }
}

/// Gemma 4's channel block: `<|channel>thought` opens it, `<channel|>` closes it. The open marker
/// has no newline, so an empty block still parses; one newline after it is dropped.
@Suite("ThinkTagParser — Gemma channel markers")
struct ThinkTagParserChannelTests {
    static let format = ThinkTagParser.Format.tagPair(open: "<|channel>thought", close: "<channel|>")
    static let stream = "<|channel>thought\nplan<channel|>Answer"

    struct Split: Equatable {
        var reasoning: String
        var text: String
    }

    /// The reasoning and text `deltas` come to, fed through a parser for `format`.
    static func run(_ deltas: [String], startsInReasoning: Bool = false) -> Split {
        var parser = ThinkTagParser(format: format, startsInReasoning: startsInReasoning)
        var split = Split(reasoning: "", text: "")
        for event in deltas.flatMap({ parser.consume($0) }) + parser.flush() {
            switch event {
            case .reasoning(let r): split.reasoning += r
            case .text(let t): split.text += t
            }
        }
        return split
    }

    @Test("A block and the answer after it split into reasoning and text")
    func splits() {
        #expect(Self.run([Self.stream]) == Split(reasoning: "plan", text: "Answer"))
    }

    @Test("The split is the same when the stream is cut at every byte offset")
    func everyByteOffset() {
        let bytes = Array(Self.stream.utf8)
        let expected = Split(reasoning: "plan", text: "Answer")
        for offset in 0...bytes.count {
            let first = String(decoding: bytes[..<offset], as: UTF8.self)
            let second = String(decoding: bytes[offset...], as: UTF8.self)
            #expect(Self.run([first, second]) == expected, "cut at byte \(offset)")
        }
    }

    @Test("The split is the same when the stream arrives one byte at a time")
    func oneByteDeltas() {
        let deltas = Self.stream.map { String($0) }
        #expect(Self.run(deltas) == Split(reasoning: "plan", text: "Answer"))
    }

    @Test("An empty block parses, with or without the newline after thought")
    func emptyBlock() {
        #expect(Self.run(["<|channel>thought\n<channel|>Hi"]) == Split(reasoning: "", text: "Hi"))
        #expect(Self.run(["<|channel>thought<channel|>Hi"]) == Split(reasoning: "", text: "Hi"))
    }

    @Test("The newline after the open marker is dropped even when it arrives in a later delta")
    func newlineInLaterDelta() {
        #expect(Self.run(["<|channel>thought", "\nplan<channel|>Answer"]) == Split(reasoning: "plan", text: "Answer"))
        #expect(Self.run(["<|channel>thought", "\n", "<channel|>Hi"]) == Split(reasoning: "", text: "Hi"))
        #expect(
            Self.run(["<|channel>thought", "", "\nplan<channel|>Answer"]) == Split(reasoning: "plan", text: "Answer"))
    }

    @Test("Only one newline is dropped, and text that is not a newline is kept")
    func onlyOneNewline() {
        #expect(Self.run(["<|channel>thought\n\nplan<channel|>Answer"]) == Split(reasoning: "\nplan", text: "Answer"))
        #expect(Self.run(["<|channel>thought", " plan<channel|>Answer"]) == Split(reasoning: " plan", text: "Answer"))
    }

    @Test("A prompt-opened block keeps its newline, and <think> keeps its newline")
    func newlineKeptElsewhere() {
        #expect(
            Self.run(["\nplan<channel|>Answer"], startsInReasoning: true)
                == Split(reasoning: "\nplan", text: "Answer"))
        var parser = ThinkTagParser(open: "<think>", close: "</think>")
        let events = parser.consume("<think>\nplan</think>Answer") + parser.flush()
        #expect(events.contains { if case .reasoning("\nplan") = $0 { true } else { false } })
    }

    @Test("A prompt that opened the block starts as reasoning, and a block's close splits it")
    func startsInReasoning() {
        #expect(
            Self.run(["plan<channel|><|tool_call>call:x{}<tool_call|>"], startsInReasoning: true)
                == Split(reasoning: "plan", text: "<|tool_call>call:x{}<tool_call|>"))
    }

    @Test("promptOpensReasoning is true only when the prompt tail ends in the open marker")
    func promptTails() {
        // After a tool response, with thinking on, the template opens the block.
        #expect(
            ThinkTagParser.promptOpensReasoning(
                "<|turn>user\nRun it.<turn|>\n<|turn>model\n<|tool_call>call:run{}<tool_call|><|tool_response>ok<tool_response|><|channel>thought\n",
                format: Self.format))
        // A new turn, and a tool response with thinking off, leave the model outside a block.
        #expect(!ThinkTagParser.promptOpensReasoning("<|turn>user\nhi<turn|>\n<|turn>model\n", format: Self.format))
        #expect(
            !ThinkTagParser.promptOpensReasoning(
                "<|turn>model\n<|tool_call>call:run{}<tool_call|><|tool_response>ok<tool_response|>",
                format: Self.format))
    }
}

#endif

// MARK: - stripCompleted (no platform restriction — pure string processing)

@Suite("ThinkTagParser.stripCompleted")
struct ThinkTagStripTests {
    @Test("Strips completed thinking blocks and unclosed tails")
    func stripVariants() {
        #expect(ThinkTagParser.stripCompleted(from: "<think>reason</think>Answer") == "Answer")
        #expect(ThinkTagParser.stripCompleted(from: "Hello<think>still...") == "Hello")
        #expect(ThinkTagParser.stripCompleted(from: "<think>all</think>") == "")
        #expect(ThinkTagParser.stripCompleted(from: "No tags here") == "No tags here")
        #expect(ThinkTagParser.stripCompleted(from: "") == "")
    }

    @Test("Custom markers")
    func customMarkers() {
        #expect(ThinkTagParser.stripCompleted(from: "<r>x</r>Y", open: "<r>", close: "</r>") == "Y")
    }

    @Test("Preserves whitespace")
    func preservesWhitespace() {
        #expect(ThinkTagParser.stripCompleted(from: "Hello ") == "Hello ")
        #expect(ThinkTagParser.stripCompleted(from: "<think>x</think>Answer ") == "Answer ")
    }
}
