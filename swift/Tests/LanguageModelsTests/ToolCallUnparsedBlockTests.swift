// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

/// A tool call dialect the parser reads, with one body it reads as a call named `f` and bodies it cannot read.
private struct Dialect: Sendable, CustomTestStringConvertible {
    let name: String
    let open: String
    let close: String
    let format: ToolCallParser.Format
    let valid: String
    let malformed: [String]

    var testDescription: String { name }
    /// Whether the close is a newline, so a call the stream ends inside still parses.
    var newlineClosed: Bool { close == "\n" }
    /// The block as the model writes it: open marker, body, close marker.
    func block(_ body: String) -> String { open + body + close }
}

private let qwen3JSON = Dialect(
    name: "Qwen3 / SmolLM3 JSON", open: "<tool_call>", close: "</tool_call>", format: .json,
    valid: #"{"name":"f","arguments":{}}"#,
    malformed: [
        #"{'name': 'f', 'arguments': {}}"#,
        "{\"name\":\"f\",\"arguments\":{\"content\":\"a\nb\"}}",
    ])

private let phi = Dialect(
    name: "Phi", open: "<|tool_call|>", close: "<|/tool_call|>", format: .json,
    valid: #"[{"name":"f","arguments":{}}]"#,
    malformed: [#"[{name: f}]"#])

private let atem = Dialect(
    name: "ATEM", open: "<atem:function_calls>", close: "</atem:function_calls>", format: .atem,
    valid: #"<atem:invoke name="f"></atem:invoke>"#,
    malformed: [#"<atem:invoke name="f">"#])

private let dialects: [Dialect] = [
    qwen3JSON,
    phi,
    Dialect(
        name: "function_calls", open: "<function_calls>", close: "</function_calls>", format: .json,
        valid: #"{"name":"f","arguments":{}}"#,
        malformed: [#"{"name""#]),
    Dialect(
        name: "Qwen3-Coder, JSON fallback", open: "<tool_call>", close: "</tool_call>", format: .json,
        valid: "<function=f></function>",
        malformed: ["<function=f>"]),
    Dialect(
        name: "Qwen3-Coder, xmlFunction", open: "<tool_call>", close: "</tool_call>", format: .xmlFunction,
        valid: "<function=f><parameter=x>1</parameter></function>",
        malformed: ["<function=f>"]),
    atem,
    Dialect(
        name: "Mistral", open: "[TOOL_CALLS]", close: "\n", format: .json,
        valid: #"[{"name":"f","arguments":{}}]"#,
        malformed: ["call f"]),
]

/// What the parser emits for an input: its text, the names of its calls, how many blocks it could not read,
/// and how many calls it dropped from a block it read.
private struct Outcome: Equatable {
    var text = ""
    var calls: [String] = []
    var unread = 0
    var dropped = 0
}

private func feed(_ pieces: [String], _ dialect: Dialect) -> Outcome {
    var parser = ToolCallParser(openMarker: dialect.open, closeMarker: dialect.close, format: dialect.format)
    var events: [ToolCallParser.Event] = []
    for piece in pieces { events += parser.consume(piece) }
    events += parser.flush()
    var outcome = Outcome()
    for event in events {
        switch event {
        case .text(let t): outcome.text += t
        case .toolCall(_, let name, _): outcome.calls.append(name)
        }
    }
    outcome.unread = parser.unparsedBlockCount
    outcome.dropped = parser.droppedCallCount
    return outcome
}

/// `input` fed whole, split at every offset, and one character at a time. The results must agree; the whole
/// result is returned.
private func outcome(_ input: String, _ dialect: Dialect) -> Outcome {
    let whole = feed([input], dialect)
    for offset in stride(from: 1, to: input.count, by: 1) {
        let at = input.index(input.startIndex, offsetBy: offset)
        #expect(feed([String(input[..<at]), String(input[at...])], dialect) == whole, "split at \(offset)")
    }
    #expect(feed(input.map { String($0) }, dialect) == whole, "a character at a time")
    return whole
}

@Suite("Tool-call blocks the parser cannot read are kept as text")
private struct ToolCallUnparsedBlockTests {
    @Test("A valid block is still a call and counts no unread block", arguments: dialects)
    func validBlockIsCall(_ dialect: Dialect) {
        #expect(outcome(dialect.block(dialect.valid), dialect) == Outcome(text: "", calls: ["f"], unread: 0))
    }

    @Test("A closed block that holds no call is text, exactly as written", arguments: dialects)
    func malformedClosedBlockIsText(_ dialect: Dialect) {
        for body in dialect.malformed {
            let input = dialect.block(body)
            #expect(outcome(input, dialect) == Outcome(text: input, calls: [], unread: 1), "\(body)")
        }
    }

    @Test("A block the stream ends inside is text; a newline-closed call still parses at the end", arguments: dialects)
    func unterminatedBlock(_ dialect: Dialect) {
        for body in dialect.malformed {
            let input = dialect.open + body
            #expect(outcome(input, dialect) == Outcome(text: input, calls: [], unread: 1), "\(body)")
        }
        let valid = dialect.open + dialect.valid
        if dialect.newlineClosed {
            #expect(outcome(valid, dialect) == Outcome(text: "", calls: ["f"], unread: 0))
        } else {
            #expect(outcome(valid, dialect) == Outcome(text: valid, calls: [], unread: 1))
        }
    }

    @Test("A malformed block and a valid one give the call, and the malformed block stays text", arguments: dialects)
    func malformedAndValidTogether(_ dialect: Dialect) {
        for body in dialect.malformed {
            let bad = dialect.block(body)
            let good = dialect.block(dialect.valid)
            #expect(outcome(bad + good, dialect) == Outcome(text: bad, calls: ["f"], unread: 1), "malformed first")
            #expect(outcome(good + bad, dialect) == Outcome(text: bad, calls: ["f"], unread: 1), "valid first")
        }
    }

    @Test("A lone open marker at the end is text", arguments: dialects)
    func loneOpenMarkerIsText(_ dialect: Dialect) {
        #expect(outcome(dialect.open, dialect) == Outcome(text: dialect.open, calls: [], unread: 1))
    }

    @Test("An open marker in the prose before a call is text, and the call is read")
    func nestedOpenMarkerIsProse() {
        let input = #"Use <tool_call> tags. <tool_call>{"name":"f","arguments":{}}</tool_call>"#
        #expect(outcome(input, qwen3JSON) == Outcome(text: "Use <tool_call> tags. ", calls: ["f"], unread: 1))
    }

    @Test("A block left open before a valid block is text and counted as unread")
    func openBlockBeforeValidBlock() {
        let input = #"<tool_call>{'name': 'g'}"# + "\n" + #"<tool_call>{"name":"f","arguments":{}}</tool_call>"#
        let expected = Outcome(text: "<tool_call>{'name': 'g'}\n", calls: ["f"], unread: 1)
        #expect(outcome(input, qwen3JSON) == expected)
    }

    @Test("A repeated open marker with only whitespace after it is dropped, and counts no unread block")
    func repeatedOpenMarkerIsDropped() {
        for gap in ["", "\n", " \n "] {
            let input = "<tool_call>" + gap + #"<tool_call>{"name":"f","arguments":{}}</tool_call>"#
            let expected = Outcome(text: "", calls: ["f"], unread: 0)
            #expect(outcome(input, qwen3JSON) == expected, "gap \(gap.debugDescription)")
        }
    }

    @Test("A JSON array's dropped calls are counted from its elements, not from markers in its strings")
    func jsonDroppedCountIsExact() {
        let array = phi.block(#"[{"name":"f","arguments":{"x":"<function=g>"}},{"arguments":{}}]"#)
        #expect(outcome(array, phi) == Outcome(text: "", calls: ["f"], unread: 0, dropped: 1))
        let object = qwen3JSON.block(#"{"name":"f","arguments":{"x":"<function=g> <function=h>"}}"#)
        #expect(outcome(object, qwen3JSON) == Outcome(text: "", calls: ["f"], unread: 0, dropped: 0))
    }

    @Test("A call a parsed block holds but the parser cannot read is counted as dropped")
    func droppedCallIsCounted() {
        let array = phi.block(#"[{"name":"f","arguments":{}},{"arguments":{}}]"#)
        #expect(outcome(array, phi) == Outcome(text: "", calls: ["f"], unread: 0, dropped: 1))
        let unclosed = atem.block(
            #"<atem:invoke name="f"></atem:invoke><atem:invoke name="g"><atem:parameter name="x">1</atem:parameter>"#)
        #expect(outcome(unclosed, atem) == Outcome(text: "", calls: ["f"], unread: 0, dropped: 1))
    }

    @Test("Two ATEM messages in one agentic reply give both calls")
    func agenticMessagesGiveBothCalls() {
        func message(_ name: String) -> String {
            atem.block(
                "\n<atem:invoke name=\"\(name)\">\n<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n")
        }
        let input = message("a") + "<|eom|><|start|>assistant to=b<|message|>" + message("b")
        #expect(outcome(input, atem).calls == ["a", "b"])
    }
}
