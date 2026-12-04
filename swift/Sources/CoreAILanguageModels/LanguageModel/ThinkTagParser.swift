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
/// reasoning content inline: `<think>reasoning</think>response`. A tool call's open marker, given as
/// an exit marker, also ends the reasoning: a model can write its call before it closes the block.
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

    /// A tool call's markers, given to a parser so a call written before the close ends the
    /// reasoning block (``init(format:startsInReasoning:exitMarkers:)``).
    public struct ExitMarker: Sendable, Equatable {
        public let open: String
        public let close: String

        public init(open: String, close: String) {
            self.open = open
            self.close = close
        }

        /// The exit markers for a reply that may hold tool calls: the detected format's, when tools are
        /// offered and the model has one, and none otherwise.
        public static func forToolCalls(_ detection: ToolCallDetection?, offered: Bool) -> [ExitMarker] {
            guard offered, let detection else { return [] }
            return [ExitMarker(open: detection.openMarker, close: detection.closeMarker)]
        }
    }

    private let format: Format
    /// Tool calls that end a tag-pair reasoning block as the close does, and stay in the text.
    private let exitMarkers: [ExitMarker]
    private var buffer: String = ""
    private var insideThink: Bool = false
    /// Reasoning met an exit marker, which starts the buffer, and its call has not closed yet. Until it
    /// does, nothing is emitted: if the close comes first, the marker was only mentioned.
    private var pendingExit: ExitMarker?
    /// Reasoning ended at a tool call, so the close the model may still write closes nothing, and is
    /// dropped. Only outside a call: `inCall` is the call the text is in.
    private var closeStillDue = false
    private var inCall: ExitMarker?

    /// - Parameter exitMarkers: Tool calls whose open marker also ends a reasoning block, written
    ///   before the close. Tag-pair format only.
    public init(open: String = "<think>", close: String = "</think>", exitMarkers: [ExitMarker] = []) {
        self.format = .tagPair(open: open, close: close)
        self.exitMarkers = exitMarkers.filter { !$0.open.isEmpty && !$0.close.isEmpty }
    }

    public init(format: Format, exitMarkers: [ExitMarker] = []) {
        self.format = format
        self.exitMarkers = exitMarkers.filter { !$0.open.isEmpty && !$0.close.isEmpty }
        if case .agentic = format {
            self.insideThink = true
        }
    }

    /// - Parameters:
    ///   - startsInReasoning: The prompt already ends inside a reasoning block, so the output begins
    ///     as reasoning and the first marker the model writes is the close. See
    ///     ``promptOpensReasoning(_:tokenizer:format:)``.
    ///   - exitMarkers: Tool calls whose open marker also ends a reasoning block, written before the
    ///     close. The call stays in the text, for a tool call parser to read. An open marker the
    ///     reasoning only mentions, with the close after it and no call closing first, stays reasoning;
    ///     the text after such a mention is held until the parser can tell. Tag-pair format only.
    public init(format: Format, startsInReasoning: Bool, exitMarkers: [ExitMarker] = []) {
        self.init(format: format, exitMarkers: exitMarkers)
        if case .tagPair = format, startsInReasoning {
            self.insideThink = true
        }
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
            if let exit = pendingExit {
                guard resolveExit(exit, isFinal: isFinal, into: &events) else { return events }
                continue
            }
            if insideThink, let (exit, range) = earliestExitMarker(),
                buffer.range(of: closeMarkerForTagPair).map({ range.lowerBound < $0.lowerBound }) ?? true
            {
                // Maybe a tool call before the close. Held from its open marker until it is known.
                let before = String(buffer[buffer.startIndex..<range.lowerBound])
                if !before.isEmpty { events.append(.reasoning(before)) }
                buffer = String(buffer[range.lowerBound...])
                pendingExit = exit
                continue
            }
            if !insideThink, closeStillDue {
                guard drainAfterExit(isFinal: isFinal, into: &events) else { return events }
                continue
            }
            let marker = insideThink ? closeMarkerForTagPair : openMarkerForTagPair
            let makeEvent: (String) -> Event = insideThink ? { .reasoning($0) } : { .text($0) }

            if let range = buffer.range(of: marker) {
                let before = String(buffer[buffer.startIndex..<range.lowerBound])
                if !before.isEmpty { events.append(makeEvent(before)) }
                buffer = String(buffer[range.upperBound...])
                insideThink.toggle()
            } else {
                // Inside reasoning, the start of an exit marker is held back too, so `<tool_` at the
                // end of one delta is not emitted as reasoning before the rest arrives.
                let held = insideThink ? [marker] + exitMarkers.map(\.open) : [marker]
                emitSafe(holding: held, isFinal: isFinal, as: makeEvent, into: &events)
                return events
            }
        }
    }

    /// Decides what a held exit marker was, once its call closes, the stream ends, or neither yet.
    /// Returns false while it has to wait for more.
    ///
    /// The call is real when it closes and no close of the reasoning comes before another open marker
    /// does: a close inside the call's arguments is part of them. A close that comes first, with the
    /// call never closing or another one opening after it, means the marker was only mentioned, and
    /// the reasoning goes on to that close.
    private mutating func resolveExit(_ exit: ExitMarker, isFinal: Bool, into events: inout [Event]) -> Bool {
        let afterOpen = buffer.index(buffer.startIndex, offsetBy: exit.open.count)
        let close = closeMarkerForTagPair
        if let callClose = buffer.range(of: exit.close, range: afterOpen..<buffer.endIndex) {
            let call = afterOpen..<callClose.lowerBound
            let lastOpen = buffer.range(of: exit.open, options: .backwards, range: call)
            if let lastOpen,
                let mention = buffer.range(of: close, range: afterOpen..<lastOpen.lowerBound)
            {
                endReasoning(at: mention, into: &events)
            } else {
                // A call: the reasoning ends at its marker, which the text keeps.
                pendingExit = nil
                insideThink = false
                closeStillDue = true
                inCall = exit
            }
            return true
        }
        guard isFinal else { return false }
        if let mention = buffer.range(of: close, range: afterOpen..<buffer.endIndex) {
            endReasoning(at: mention, into: &events)
        } else {
            // A call cut off, or a mention the reasoning never closed: reasoning, as it always was.
            if !buffer.isEmpty { events.append(.reasoning(buffer)) }
            buffer = ""
            pendingExit = nil
        }
        return true
    }

    /// Ends the reasoning at a close that came after a mentioned exit marker.
    private mutating func endReasoning(at close: Range<String.Index>, into events: inout [Event]) {
        let reasoning = String(buffer[buffer.startIndex..<close.lowerBound])
        if !reasoning.isEmpty { events.append(.reasoning(reasoning)) }
        buffer = String(buffer[close.upperBound...])
        pendingExit = nil
        insideThink = false
    }

    /// Text after reasoning ended at a tool call: passed through, calls included, except the close the
    /// model writes late, outside a call. Returns false when it needs more input.
    private mutating func drainAfterExit(isFinal: Bool, into events: inout [Event]) -> Bool {
        if let call = inCall {
            // The call's own text, a close of the reasoning in its arguments included.
            let afterOpen =
                buffer.hasPrefix(call.open)
                ? buffer.index(buffer.startIndex, offsetBy: call.open.count) : buffer.startIndex
            guard let end = buffer.range(of: call.close, range: afterOpen..<buffer.endIndex) else {
                emitSafe(holding: [call.close], isFinal: isFinal, as: { .text($0) }, into: &events)
                return false
            }
            events.append(.text(String(buffer[buffer.startIndex..<end.upperBound])))
            buffer = String(buffer[end.upperBound...])
            inCall = nil
            return true
        }
        let close = closeMarkerForTagPair
        let open = openMarkerForTagPair
        var next: (range: Range<String.Index>, kind: Int, call: ExitMarker?)?
        func consider(_ range: Range<String.Index>?, _ kind: Int, _ call: ExitMarker? = nil) {
            guard let range, next.map({ range.lowerBound < $0.range.lowerBound }) ?? true else { return }
            next = (range, kind, call)
        }
        consider(buffer.range(of: close), 0)
        consider(buffer.range(of: open), 1)
        for exit in exitMarkers { consider(buffer.range(of: exit.open), 2, exit) }
        guard let next else {
            emitSafe(
                holding: [close, open] + exitMarkers.map(\.open), isFinal: isFinal, as: { .text($0) },
                into: &events)
            return false
        }
        let before = String(buffer[buffer.startIndex..<next.range.lowerBound])
        if !before.isEmpty { events.append(.text(before)) }
        switch next.kind {
        case 0:
            // The close of a block that already ended: dropped.
            buffer = String(buffer[next.range.upperBound...])
            closeStillDue = false
        case 1:
            // A new block: the close that follows is its own.
            buffer = String(buffer[next.range.upperBound...])
            closeStillDue = false
            insideThink = true
        default:
            buffer = String(buffer[next.range.lowerBound...])
            inCall = next.call
        }
        return true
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

    /// The earliest exit marker in the buffer, and where.
    private func earliestExitMarker() -> (ExitMarker, Range<String.Index>)? {
        exitMarkers.compactMap { exit in buffer.range(of: exit.open).map { (exit, $0) } }
            .min { $0.1.lowerBound < $1.1.lowerBound }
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
