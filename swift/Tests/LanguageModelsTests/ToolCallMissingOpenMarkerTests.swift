// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILanguageModels

/// Qwen3-Coder sometimes writes `<function=NAME>…</function></tool_call>` without the opening `<tool_call>`.
@Suite("Tool calls written without the opening <tool_call>")
struct ToolCallMissingOpenMarkerTests {
    private static let bareCall = """
        <function=run_tests>
        <parameter=path>
        tests/
        </parameter>
        </function>
        </tool_call>
        """

    private func parse(_ chunks: [String], format: ToolCallParser.Format = .json) -> [ToolCallParser.Event] {
        var parser = ToolCallParser(format: format)
        return chunks.flatMap { parser.consume($0) } + parser.flush()
    }

    private func text(_ events: [ToolCallParser.Event]) -> String {
        events.map { if case .text(let t) = $0 { t } else { "" } }.joined()
    }

    private func calls(_ events: [ToolCallParser.Event]) -> [(name: String, args: String)] {
        events.compactMap { if case .toolCall(_, let name, let args) = $0 { (name, args) } else { nil } }
    }

    @Test("a call closed by </tool_call> is read as a call", arguments: [ToolCallParser.Format.json, .xmlFunction])
    func bareCallIsCall(format: ToolCallParser.Format) {
        let events = parse(["Running the tests.\n" + Self.bareCall], format: format)
        #expect(text(events) == "Running the tests.\n")
        #expect(calls(events).map(\.name) == ["run_tests"])
        #expect(calls(events).first?.args == #"{"path":"tests\/"}"#)
    }

    @Test("streamed one character at a time, it gives the same events")
    func bareCallStreamed() {
        let input = "Running the tests.\n" + Self.bareCall + "\nDone."
        let events = parse(input.map { String($0) })
        #expect(text(events) == "Running the tests.\n\nDone.")
        #expect(calls(events).map(\.name) == ["run_tests"])
    }

    @Test("text before <function= streams out before the call ends")
    func textBeforeBareCallIsNotHeld() {
        var parser = ToolCallParser()
        let events = parser.consume("Running the tests.\n<func")
        #expect(text(events) == "Running the tests.\n")
    }

    @Test("<function= with no </tool_call> stays text as written")
    func bareFunctionInProseIsText() {
        let input = "Qwen3-Coder writes calls as <function=NAME>…</function>."
        let events = parse([input])
        #expect(text(events) == input)
        #expect(calls(events).isEmpty)
    }

    @Test("<function= followed by a whole <tool_call> block: only the block is a call")
    func bareFunctionBeforeFramedBlock() {
        let framed = "<tool_call>\n<function=b>\n</function>\n</tool_call>"
        let events = parse(["<function=a>\n</function>\n" + framed])
        #expect(text(events) == "<function=a>\n</function>\n")
        #expect(calls(events).map(\.name) == ["b"])
    }

    @Test("a </tool_call> after an unfinished <function= stays text")
    func unfinishedBareFunctionIsText() {
        let input = "<function=run_tests>\n<parameter=path>\ntests/\n</tool_call>"
        let events = parse([input])
        #expect(text(events) == input)
        #expect(calls(events).isEmpty)
    }

    @Test("formats with other markers do not look for <function=")
    func otherMarkersIgnoreBareFunction() {
        var parser = ToolCallParser(openMarker: "[TOOL_CALLS]", closeMarker: "\n", format: .json)
        let input = "<function=a>\n</function>\n</tool_call>"
        let events = parser.consume(input) + parser.flush()
        #expect(text(events) == input)
    }
}
