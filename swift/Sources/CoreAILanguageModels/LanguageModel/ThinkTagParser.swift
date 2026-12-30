// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// Streaming parser that segments a model's text deltas into plain text and
/// reasoning content emitted inside chain-of-thought markers.
///
/// Two formats are supported:
///
/// **Tag-pair**: symmetric open/close markers wrap
/// reasoning content inline: `<think>reasoning</think>response`. Given a tool call format as an exit
/// marker, a call the model writes before it closes the block also ends the reasoning.
///
/// **Agentic**: multi-turn message routing where reasoning
/// is emitted as `to=self` messages and responses as `to=user` messages,
/// delimited by message boundary tokens.
public struct ThinkTagParser {
    public enum Event {
        case text(String)
        case reasoning(String)
    }

    /// Format configuration for the parser.
    public enum Format: Sendable {
        /// Symmetric open/close tag pair (e.g. `<think>`/`</think>`).
        case tagPair(open: String, close: String)

        /// Agentic message routing with role-based delimiters.
        /// - `selfMarker`: string that begins a reasoning segment (e.g. "to=self<|message|>")
        /// - `userMarker`: string that begins a user-facing segment (e.g. "to=user<|message|>")
        /// - `endOfMessage`: terminates a reasoning segment (e.g. "<|eom|>")
        /// - `endOfTurn`: terminates a user-facing segment (e.g. "<|eot|>")
        case agentic(selfMarker: String, userMarker: String, endOfMessage: String, endOfTurn: String)
    }

    /// A tool call format's markers, given to a parser so a call the model writes before the close ends
    /// the reasoning block (``init(format:startsInReasoning:exitMarker:)``).
    public struct ExitMarker: Sendable, Equatable {
        public let open: String
        public let close: String
        /// How a call is written between the markers, which decides whether a block is one.
        public let format: ToolCallParser.Format

        public init(open: String, close: String, format: ToolCallParser.Format = .json) {
            self.open = open
            self.close = close
            self.format = format
        }

        /// The exit marker for a reply that may hold tool calls: the detected format's, when tools are
        /// offered and the model has one, and nil otherwise.
        public static func forToolCalls(_ detection: ToolCallDetection?, offered: Bool) -> ExitMarker? {
            guard offered, let detection else { return nil }
            return ExitMarker(open: detection.openMarker, close: detection.closeMarker, format: detection.format)
        }

        /// What a call's body starts with, after any whitespace. Text that starts any other way after
        /// the open marker only mentions it.
        var callStarts: [String] {
            switch format {
            // `.json` falls back to Qwen3-Coder's `<function=…>`, which shares its markers.
            case .json: ["{", "[", "<function="]
            case .xmlFunction: ["<function="]
            case .atem: ["<atem:invoke"]
            }
        }

        /// Whether `body`, the text between the markers, is only calls the tool call parser would emit. A
        /// body the parser reads in part, such as a draft block that runs into a call, is not.
        func isCall(_ body: Substring) -> Bool {
            var parser = ToolCallParser(openMarker: open, closeMarker: close, format: format)
            var hasCall = false
            for event in parser.consume(open + body + close) + parser.flush() {
                switch event {
                case .toolCall: hasCall = true
                case .text(let text): if !text.allSatisfy(\.isWhitespace) { return false }
                }
            }
            return hasCall
        }
    }

    /// Where reading held tool calls has got to. Offsets count UTF-8 bytes from the buffer's start,
    /// so each delta scans only what it added.
    private struct HeldCalls {
        /// The length of the buffer's prefix that is whole calls and the whitespace between them.
        var calls = 0
        /// Where the call being read opens, or nil between calls.
        var open: Int? = 0
        /// Whether that call's body has started the way a call does, so it is not a mention.
        var started = false
        /// Where the search for that call's close goes on.
        var scanFrom: Int
    }

    private let format: Format
    /// A tool call format whose calls end a tag-pair reasoning block as the close does, and stay in
    /// the text.
    private let exitMarker: ExitMarker?
    private var buffer: String = ""
    private var insideThink: Bool = false
    /// Tool calls the reasoning may be writing, held from the first one's open marker, which starts
    /// the buffer, until the parser can tell. Nothing is emitted meanwhile.
    private var held: HeldCalls?
    /// Set when the output opens a `<|channel>thought` block, until the character after the marker arrives.
    private var awaitingChannelNewline = false

    /// Gemma 4's reasoning open marker: `<|channel>` then the one-token label `thought`.
    static let gemmaChannelOpen = "<|channel>thought"

    /// - Parameter exitMarker: A tool call format whose call also ends a reasoning block, written
    ///   before the close. Tag-pair format only.
    public init(open: String = "<think>", close: String = "</think>", exitMarker: ExitMarker? = nil) {
        self.format = .tagPair(open: open, close: close)
        self.exitMarker = Self.usable(exitMarker)
    }

    public init(format: Format, exitMarker: ExitMarker? = nil) {
        self.format = format
        self.exitMarker = Self.usable(exitMarker)
        if case .agentic = format {
            self.insideThink = true
        }
    }

    /// - Parameters:
    ///   - startsInReasoning: The prompt already ends inside a reasoning block, so the output begins
    ///     as reasoning and the first marker the model writes is the close. See
    ///     ``promptOpensReasoning(_:tokenizer:format:)``.
    ///   - exitMarker: A tool call format whose calls, written before the close, also end a reasoning
    ///     block. The calls stay in the text, for a tool call parser to read. They count only when
    ///     each body starts and parses as a call in the format, and nothing but whitespace, another
    ///     call, the close, a new block or the end of the stream follows them. Anything else stays
    ///     reasoning: a marker the reasoning only mentions, a block that is not a call, or a call
    ///     drafted and then talked about. From a marker on, text is held until the parser can tell.
    ///     Tag-pair format only.
    public init(format: Format, startsInReasoning: Bool, exitMarker: ExitMarker? = nil) {
        self.init(format: format, exitMarker: exitMarker)
        if case .tagPair = format, startsInReasoning {
            self.insideThink = true
        }
    }

    /// `marker`, unless it has an empty marker the parser cannot look for.
    private static func usable(_ marker: ExitMarker?) -> ExitMarker? {
        guard let marker, !marker.open.isEmpty, !marker.close.isEmpty else { return nil }
        return marker
    }

    /// How many of a prompt's last tokens ``promptOpensReasoning(_:tokenizer:format:)`` decodes:
    /// enough to hold a generation prompt's open marker and the whitespace after it (Qwen3's
    /// `<think>\n` is two tokens), with room for a template that writes a few more.
    public static let promptTailTokenCount = 8

    /// Whether a rendered prompt leaves the model inside a reasoning block, judged from its last
    /// ``promptTailTokenCount`` tokens. See ``promptOpensReasoning(_:format:)``.
    public static func promptOpensReasoning(_ promptTokens: [Int], tokenizer: any Tokenizer, format: Format)
        -> Bool
    {
        promptOpensReasoning(
            tokenizer.decode(tokens: Array(promptTokens.suffix(promptTailTokenCount))), format: format)
    }

    /// Whether `promptTail`, the end of a rendered prompt, leaves the model inside a reasoning block:
    /// it ends with the open marker and nothing after it but whitespace.
    ///
    /// A chat template that turns thinking on can write the open marker itself (Qwen3 ends the
    /// prompt with `<think>\n`), so the model never generates it. A template that turns thinking off
    /// writes an empty block (`<think>\n\n</think>\n\n`), which ends with the close, not the open.
    public static func promptOpensReasoning(_ promptTail: String, format: Format) -> Bool {
        guard case .tagPair(let open, _) = format,
            let opened = promptTail.range(of: open, options: .backwards)
        else { return false }
        return promptTail[opened.upperBound...].allSatisfy(\.isWhitespace)
    }

    public mutating func consume(_ delta: String) -> [Event] {
        buffer.append(delta)
        switch format {
        case .tagPair:
            return drainTagPair(isFinal: false)
        case .agentic:
            return drainAgentic(isFinal: false)
        }
    }

    public mutating func flush() -> [Event] {
        switch format {
        case .tagPair:
            return drainTagPair(isFinal: true)
        case .agentic:
            return drainAgentic(isFinal: true)
        }
    }

    // MARK: - Tag-pair mode

    private mutating func drainTagPair(isFinal: Bool) -> [Event] {
        var events: [Event] = []
        while true {
            dropChannelNewline()
            if let exit = exitMarker, held != nil {
                guard resolveHeld(exit, isFinal: isFinal, into: &events) else { return events }
                continue
            }
            if insideThink, let exit = exitMarker, let range = buffer.range(of: exit.open),
                buffer.range(of: closeMarkerForTagPair).map({ range.lowerBound < $0.lowerBound }) ?? true
            {
                // Maybe a tool call before the close. Held from its open marker until it is known.
                let before = String(buffer[buffer.startIndex..<range.lowerBound])
                if !before.isEmpty { events.append(.reasoning(before)) }
                buffer = String(buffer[range.lowerBound...])
                held = HeldCalls(scanFrom: exit.open.utf8.count)
                continue
            }
            let marker = insideThink ? closeMarkerForTagPair : openMarkerForTagPair
            let makeEvent: (String) -> Event = insideThink ? { .reasoning($0) } : { .text($0) }

            if let range = buffer.range(of: marker) {
                let before = String(buffer[buffer.startIndex..<range.lowerBound])
                if !before.isEmpty { events.append(makeEvent(before)) }
                buffer = String(buffer[range.upperBound...])
                insideThink.toggle()
                if insideThink, openMarkerForTagPair == Self.gemmaChannelOpen {
                    awaitingChannelNewline = true
                }
            } else {
                // Inside reasoning, the start of an exit marker is held back too, so `<tool_` at the
                // end of one delta is not emitted as reasoning before the rest arrives.
                let holding = insideThink ? [marker] + (exitMarker.map { [$0.open] } ?? []) : [marker]
                emitSafe(holding: holding, isFinal: isFinal, as: makeEvent, into: &events)
                return events
            }
        }
    }

    /// Drops one newline right after `<|channel>thought`, so the reasoning starts as it does when the
    /// prompt opened the block. Waits while the buffer is empty.
    private mutating func dropChannelNewline() {
        guard awaitingChannelNewline, let first = buffer.first else { return }
        awaitingChannelNewline = false
        if first == "\n" { buffer.removeFirst() }
    }

    /// Reads the held tool calls on from where the last delta left off, and decides what they were once
    /// it can tell. Returns false while it has to wait for more.
    ///
    /// Each call's body has to start as a call does, then parse as one once its close arrives; a close
    /// of the reasoning inside the body is part of it. After a call only whitespace, another call, the
    /// reasoning's close or a new block may come, and those three end the reasoning at the first call.
    /// Text after a call means the reasoning is talking about a draft, so all of it stays reasoning.
    private mutating func resolveHeld(_ exit: ExitMarker, isFinal: Bool, into events: inout [Event]) -> Bool {
        guard var state = held else { return true }
        let close = closeMarkerForTagPair
        while true {
            guard let open = state.open else {
                guard let next = firstNonWhitespace(from: state.calls) else {
                    guard isFinal else {
                        held = state
                        return false
                    }
                    // The stream ended after the calls.
                    emitHeld(upTo: buffer.utf8.count, as: { .text($0) }, into: &events)
                    insideThink = false
                    return true
                }
                let after = [close, openMarkerForTagPair, exit.open].map { match($0, at: next) }
                if !isFinal, after.contains(.partial) {
                    held = state
                    return false
                }
                if after[0] == .full {
                    // The reasoning's late close closes nothing now, and is dropped.
                    emitHeld(upTo: next, skipping: close.utf8.count, as: { .text($0) }, into: &events)
                    insideThink = false
                } else if after[1] == .full {
                    // A new block, which the reasoning stays in.
                    emitHeld(upTo: next, skipping: openMarkerForTagPair.utf8.count, as: { .text($0) }, into: &events)
                } else if after[2] == .full {
                    state.open = next
                    state.started = false
                    state.scanFrom = next + exit.open.utf8.count
                    continue
                } else {
                    emitHeld(upTo: next, as: { .reasoning($0) }, into: &events)
                }
                return true
            }
            let body = open + exit.open.utf8.count
            if !state.started {
                guard let first = firstNonWhitespace(from: body) else {
                    guard isFinal else {
                        held = state
                        return false
                    }
                    endCutOff(at: open, body: body, into: &events)
                    return true
                }
                let start = exit.callStarts.map { match($0, at: first) }
                if start.contains(.full) {
                    state.started = true
                } else if !isFinal, start.contains(.partial) {
                    held = state
                    return false
                } else {
                    // Only a mention: the marker is reasoning, and so is what follows it, up to the close.
                    emitHeld(upTo: body, as: { .reasoning($0) }, into: &events)
                    return true
                }
            }
            guard let callClose = find(exit.close, from: state.scanFrom) else {
                guard isFinal else {
                    state.scanFrom = max(body, buffer.utf8.count - exit.close.utf8.count + 1)
                    held = state
                    return false
                }
                endCutOff(at: open, body: body, into: &events)
                return true
            }
            if exit.isCall(buffer[index(body)..<index(callClose)]) {
                state.calls = callClose + exit.close.utf8.count
                state.open = nil
                continue
            }
            // Not a call: reasoning, which a close inside the block ends.
            if let mention = find(close, from: body), mention < callClose {
                emitHeld(upTo: mention, skipping: close.utf8.count, as: { .reasoning($0) }, into: &events)
                insideThink = false
            } else {
                emitHeld(upTo: callClose + exit.close.utf8.count, as: { .reasoning($0) }, into: &events)
            }
            return true
        }
    }

    /// Ends the hold at the end of the stream, with the call that opens at `open` cut off. The calls
    /// before it are text. The cut call is reasoning, as it always was, up to a close the reasoning
    /// wrote after its marker.
    private mutating func endCutOff(at open: Int, body: Int, into events: inout [Event]) {
        let close = closeMarkerForTagPair
        emitHeld(upTo: open, as: { .text($0) }, into: &events)
        if let mention = find(close, from: body - open) {
            emitHeld(upTo: mention, skipping: close.utf8.count, as: { .reasoning($0) }, into: &events)
            insideThink = false
        } else {
            emitHeld(upTo: buffer.utf8.count, as: { .reasoning($0) }, into: &events)
        }
    }

    /// Emits the buffer up to UTF-8 offset `end` as one event, drops `skipping` bytes after it, and
    /// ends the hold.
    private mutating func emitHeld(
        upTo end: Int, skipping: Int = 0, as makeEvent: (String) -> Event, into events: inout [Event]
    ) {
        let text = String(buffer[buffer.startIndex..<index(end)])
        if !text.isEmpty { events.append(makeEvent(text)) }
        buffer = String(buffer[index(end + skipping)...])
        held = nil
    }

    /// Emits all of the buffer but a tail that could start one of `held`, or all of it at the end.
    private mutating func emitSafe(
        holding held: [String], isFinal: Bool, as makeEvent: (String) -> Event, into events: inout [Event]
    ) {
        let safe = isFinal ? buffer.endIndex : held.map { lastSafeIndex(forTag: $0) }.min() ?? buffer.endIndex
        guard safe > buffer.startIndex else { return }
        let toEmit = String(buffer[buffer.startIndex..<safe])
        if !toEmit.isEmpty { events.append(makeEvent(toEmit)) }
        buffer = String(buffer[safe...])
    }

    // MARK: - UTF-8 offsets into the buffer

    private func index(_ offset: Int) -> String.Index {
        buffer.utf8.index(buffer.utf8.startIndex, offsetBy: offset)
    }

    /// Where the first byte at or after `offset` that is not ASCII whitespace is, if any.
    private func firstNonWhitespace(from offset: Int) -> Int? {
        var at = offset
        for byte in buffer.utf8[index(offset)...] {
            switch byte {
            case 0x20, 0x09, 0x0A, 0x0D: at += 1
            default: return at
            }
        }
        return nil
    }

    private enum Match { case full, partial, none }

    /// Whether the buffer has `marker` at `offset`, or ends inside one that starts there.
    private func match(_ marker: String, at offset: Int) -> Match {
        let rest = buffer.utf8[index(offset)...]
        if rest.starts(with: marker.utf8) { return .full }
        return marker.utf8.starts(with: rest) ? .partial : .none
    }

    /// Where the first `marker` at or after `offset` starts, if any.
    private func find(_ marker: String, from offset: Int) -> Int? {
        let bytes = buffer.utf8
        guard let first = marker.utf8.first else { return nil }
        var i = index(offset)
        var at = offset
        while i < bytes.endIndex {
            if bytes[i] == first, bytes[i...].starts(with: marker.utf8) { return at }
            bytes.formIndex(after: &i)
            at += 1
        }
        return nil
    }

    private var openMarkerForTagPair: String {
        if case .tagPair(let open, _) = format { return open }
        return ""
    }

    private var closeMarkerForTagPair: String {
        if case .tagPair(_, let close) = format { return close }
        return ""
    }

    // MARK: - Agentic mode

    /// Try to consume a routing header at the start of the buffer.
    /// Returns true if a header was consumed, setting `insideThink` accordingly.
    ///
    /// Handles two prefix variants:
    /// - First turn: ` to=<target><|message|>` (leading space, no `<|start|>`)
    /// - Subsequent segments: `<|start|>assistant to=<target><|message|>`
    ///
    /// Non-destructive on failure: saves and restores buffer if no complete
    /// routing header is matched.
    private mutating func consumeEntryMarker(
        selfMarker: String, userMarker: String, messageToken: String
    ) -> Bool {
        let saved = buffer

        if buffer.hasPrefix(" to=") {
            buffer.removeFirst()
        }

        let headerPrefix = "<|start|>assistant "
        if buffer.hasPrefix(headerPrefix) {
            buffer = String(buffer.dropFirst(headerPrefix.count))
        }

        if buffer.hasPrefix(selfMarker) {
            buffer = String(buffer.dropFirst(selfMarker.count))
            insideThink = true
            return true
        }
        if buffer.hasPrefix(userMarker) {
            buffer = String(buffer.dropFirst(userMarker.count))
            insideThink = false
            return true
        }
        if buffer.hasPrefix("to="),
            let range = buffer.range(of: messageToken)
        {
            buffer = String(buffer[range.upperBound...])
            insideThink = false
            return true
        }

        buffer = saved
        return false
    }

    /// Returns true if the buffer could be the start of a routing header that
    /// hasn't fully arrived yet during streaming.
    private func isPartialRoutingHeader() -> Bool {
        if buffer.isEmpty { return false }
        let headerPrefix = "<|start|>assistant "
        if headerPrefix.hasPrefix(buffer) { return true }
        if buffer.hasPrefix(headerPrefix) && buffer.range(of: "<|message|>") == nil {
            return true
        }
        if buffer.hasPrefix("to=") && buffer.range(of: "<|message|>") == nil {
            return true
        }
        if " to=".hasPrefix(buffer) { return true }
        if buffer.hasPrefix(" to=") && buffer.range(of: "<|message|>") == nil {
            return true
        }
        return false
    }

    private mutating func drainAgentic(isFinal: Bool) -> [Event] {
        guard case .agentic(let selfMarker, let userMarker, let eom, let eot) = format else {
            return []
        }
        let messageToken = "<|message|>"

        var events: [Event] = []
        while true {
            if !isFinal && isPartialRoutingHeader() {
                return events
            }
            // A reply cut off inside an assistant routing header (for example by max_tokens) ends
            // with markup, not text.
            if isFinal && buffer.hasPrefix("<|start|>assistant") && buffer.range(of: messageToken) == nil {
                buffer = ""
                return events
            }

            _ = consumeEntryMarker(selfMarker: selfMarker, userMarker: userMarker, messageToken: messageToken)

            if insideThink {
                if let range = buffer.range(of: eom) {
                    let before = String(buffer[buffer.startIndex..<range.lowerBound])
                    if !before.isEmpty { events.append(.reasoning(before)) }
                    buffer = String(buffer[range.upperBound...])
                    insideThink = false
                } else if let range = buffer.range(of: userMarker) {
                    let before = String(buffer[buffer.startIndex..<range.lowerBound])
                    if !before.isEmpty { events.append(.reasoning(before)) }
                    buffer = String(buffer[range.upperBound...])
                    insideThink = false
                } else {
                    let holdBack = max(eom.count, userMarker.count) - 1
                    return emitSafe(events: &events, holdBack: isFinal ? 0 : holdBack, asReasoning: true)
                }
            } else {
                if let range = buffer.range(of: eot) {
                    let before = String(buffer[buffer.startIndex..<range.lowerBound])
                    if !before.isEmpty { events.append(.text(before)) }
                    buffer = String(buffer[range.upperBound...])
                    insideThink = true
                } else if let range = buffer.range(of: selfMarker) {
                    let before = String(buffer[buffer.startIndex..<range.lowerBound])
                    if !before.isEmpty { events.append(.text(before)) }
                    buffer = String(buffer[range.upperBound...])
                    insideThink = true
                } else {
                    let holdBack = max(eot.count, selfMarker.count) - 1
                    return emitSafe(events: &events, holdBack: isFinal ? 0 : holdBack, asReasoning: false)
                }
            }
        }
    }

    private mutating func emitSafe(events: inout [Event], holdBack: Int, asReasoning: Bool) -> [Event] {
        let safeEnd: String.Index
        if holdBack <= 0 || buffer.isEmpty {
            safeEnd = buffer.endIndex
        } else {
            safeEnd = buffer.index(buffer.endIndex, offsetBy: -min(holdBack, buffer.count))
        }
        if safeEnd > buffer.startIndex {
            let toEmit = String(buffer[buffer.startIndex..<safeEnd])
            if !toEmit.isEmpty {
                events.append(asReasoning ? .reasoning(toEmit) : .text(toEmit))
            }
            buffer = String(buffer[safeEnd...])
        }
        return events
    }

    // MARK: - Helpers

    private func lastSafeIndex(forTag tag: String) -> String.Index {
        let maxHold = tag.count - 1
        guard !buffer.isEmpty, maxHold > 0 else { return buffer.endIndex }
        let holdStart = buffer.index(buffer.endIndex, offsetBy: -min(maxHold, buffer.count))
        for offset in 0..<buffer.distance(from: holdStart, to: buffer.endIndex) {
            let idx = buffer.index(holdStart, offsetBy: offset)
            if tag.starts(with: buffer[idx...]) {
                return idx
            }
        }
        return buffer.endIndex
    }

    /// Strip all completed thinking blocks from a full string.
    /// Unclosed blocks at the end are also removed.
    public static func stripCompleted(
        from text: String, open: String = "<think>", close: String = "</think>"
    ) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        var remaining = text[...]
        while let startRange = remaining.range(of: open) {
            result.append(contentsOf: remaining[remaining.startIndex..<startRange.lowerBound])
            if let endRange = remaining.range(of: close, range: startRange.upperBound..<remaining.endIndex) {
                remaining = remaining[endRange.upperBound...]
            } else {
                // Unclosed block — discard everything from here
                return result
            }
        }
        result.append(contentsOf: remaining)
        return result
    }

    /// Strip reasoning content for a given format (handles both tag-pair and agentic).
    public static func stripReasoning(from text: String, format: Format) -> String {
        switch format {
        case .tagPair(let open, let close):
            return stripCompleted(from: text, open: open, close: close)
        case .agentic(let selfMarker, let userMarker, let eom, let eot):
            var parser = ThinkTagParser(
                format: .agentic(
                    selfMarker: selfMarker, userMarker: userMarker,
                    endOfMessage: eom, endOfTurn: eot))
            let events = parser.consume(text) + parser.flush()
            return events.compactMap { event -> String? in
                if case .text(let t) = event { return t }
                return nil
            }.joined()
        }
    }
}
