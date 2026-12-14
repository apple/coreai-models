// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// Streaming parser that detects tool call blocks in the model's token stream.
public struct ToolCallParser: Sendable {
    public enum Event {
        case text(String)
        case toolCall(id: String, name: String, argsJSON: String)
    }

    public enum Format: Sendable, Equatable {
        case json
        case atem
        /// Qwen3-Coder style: `<function=NAME><parameter=K>V</parameter>…</function>` inside the markers.
        case xmlFunction
    }

    private let openMarker: String
    private let closeMarker: String
    private let format: Format
    private var buffer: String = ""
    private var isInsideToolCall: Bool = false
    /// Inside a `<function=…>` call written without its opening `<tool_call>` (Qwen3-Coder), held until
    /// `</tool_call>` shows whether it is a call.
    private var isInsideBareFunction: Bool = false
    /// Whether the text before `buffer` leaves a line with nothing on it but spaces or tabs, so a
    /// `<function=` at the start of `buffer` would begin a line.
    private var isAtLineStart = true
    /// Blocks emitted as `.text` because they held no call the format reads or the stream ended inside them.
    public private(set) var unparsedBlockCount = 0
    /// Calls dropped from a block that did yield calls, such as a JSON array element with no `name` or an
    /// invoke that never closes. Exact for JSON, counted by array element; an estimate for ATEM and
    /// `<function=…>` bodies, counted from their invoke or function markers.
    public private(set) var droppedCallCount = 0

    public init(
        openMarker: String = "<tool_call>",
        closeMarker: String = "</tool_call>",
        format: Format = .json
    ) {
        self.openMarker = openMarker
        self.closeMarker = closeMarker
        self.format = format
    }

    public mutating func consume(_ delta: String) -> [Event] {
        buffer.append(delta)
        return drain(isFinal: false)
    }

    /// Emit any pending buffered content as final events.
    ///
    /// Required at end of stream — without it, text held back to wait for a
    /// possible marker match is silently lost. A block the stream ends inside
    /// is emitted as text, open marker included. Exception: newline-terminated
    /// formats (e.g. Mistral's `[TOOL_CALLS]`) have no trailing close token, so
    /// the buffered content is parsed on EOS first, and is text only if no call
    /// is read.
    public mutating func flush() -> [Event] {
        drain(isFinal: true)
    }

    private mutating func drain(isFinal: Bool) -> [Event] {
        var events: [Event] = []
        while true {
            if isInsideBareFunction {
                guard endBareFunction(events: &events) else { break }
                continue
            }
            if !isInsideToolCall,
                let bare = bareFunctionStart(atLineStart: Self.isAtLineStart(after: events, from: isAtLineStart))
            {
                let before = String(buffer[..<bare])
                if !before.isEmpty { events.append(.text(before)) }
                buffer = String(buffer[bare...])
                isInsideBareFunction = true
                continue
            }
            guard let range = buffer.range(of: isInsideToolCall ? closeMarker : openMarker) else { break }
            processMarker(at: range, events: &events)
            isInsideToolCall.toggle()
        }
        processRemainder(of: &events, isFinal: isFinal)
        isAtLineStart = Self.isAtLineStart(after: events, from: isAtLineStart)
        return events
    }

    // MARK: - Qwen3-Coder call without its opening marker

    private static let bareFunctionOpen = "<function="

    /// Qwen3-Coder sometimes writes `<function=NAME>…</function></tool_call>`, leaving out `<tool_call>`.
    /// Only the formats that read `<function=…>` bodies between Qwen's markers look for it.
    private var readsBareFunctions: Bool {
        (format == .json || format == .xmlFunction) && openMarker == "<tool_call>" && closeMarker == "</tool_call>"
    }

    /// Where the first `<function=` that begins a line, and comes before any open marker, starts in
    /// `buffer`. One in the middle of a line is prose that mentions the syntax, so it streams out as
    /// text. `atLineStart` says whether the start of `buffer` begins a line.
    private func bareFunctionStart(atLineStart: Bool) -> String.Index? {
        guard readsBareFunctions else { return nil }
        let end = buffer.range(of: openMarker)?.lowerBound ?? buffer.endIndex
        var searchStart = buffer.startIndex
        while let bare = buffer.range(of: Self.bareFunctionOpen, range: searchStart..<end) {
            if Self.isAtLineStart(after: buffer[..<bare.lowerBound], from: atLineStart) {
                return bare.lowerBound
            }
            searchStart = bare.upperBound
        }
        return nil
    }

    /// Whether `text`, written after a point where `atLineStart` held, ends on a line with nothing on it
    /// but spaces or tabs.
    private static func isAtLineStart(after text: Substring, from atLineStart: Bool) -> Bool {
        var result = atLineStart
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\n", "\r": result = true
            case " ", "\t": break
            default: result = false
            }
        }
        return result
    }

    /// Whether `events`, emitted after a point where `atLineStart` held, end at the start of a line. A tool
    /// call ends its block, so what follows it starts afresh.
    private static func isAtLineStart(after events: [Event], from atLineStart: Bool) -> Bool {
        events.reduce(atLineStart) { result, event in
            switch event {
            case .text(let text): isAtLineStart(after: text[...], from: result)
            case .toolCall: true
            }
        }
    }

    /// Ends the bare `<function=…>` text at the start of `buffer` once a close or open marker follows it.
    /// It is a call only when it ends in `</function>` and the close marker comes next; anything else is
    /// text as written. Returns false while neither marker has arrived.
    private mutating func endBareFunction(events: inout [Event]) -> Bool {
        let close = buffer.range(of: closeMarker)
        let open = buffer.range(of: openMarker)
        if let close, open.map({ close.lowerBound < $0.lowerBound }) ?? true {
            let body = String(buffer[..<close.lowerBound])
            let calls =
                body.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("</function>")
                ? readCalls(from: body) : []
            if calls.isEmpty {
                // The close marker shows the model meant a call, so it counts as an unread block.
                unparsedBlockCount += 1
                events.append(.text(body + closeMarker))
            } else {
                events.append(contentsOf: calls)
            }
            buffer = String(buffer[close.upperBound...])
        } else if let open {
            events.append(.text(String(buffer[..<open.lowerBound])))
            buffer = String(buffer[open.lowerBound...])
        } else {
            return false
        }
        isInsideBareFunction = false
        return true
    }

    private mutating func processMarker(at range: Range<String.Index>, events: inout [Event]) {
        let before = String(buffer[buffer.startIndex..<range.lowerBound])
        if isInsideToolCall {
            events.append(contentsOf: blockEvents(before, close: String(buffer[range])))
        } else if !before.isEmpty {
            events.append(.text(before))
        }
        buffer = String(buffer[range.upperBound...])
    }

    private mutating func processRemainder(of events: inout [Event], isFinal: Bool) {
        if isInsideBareFunction {
            guard isFinal else { return }
            events.append(.text(buffer))
            buffer = ""
            isInsideBareFunction = false
        } else if isInsideToolCall {
            guard isFinal else { return }
            // A newline-closed block ends at the end of the reply, so it is whole; any other is cut off.
            events.append(contentsOf: blockEvents(buffer, close: closeMarker == "\n" ? "" : nil))
            buffer = ""
        } else {
            var safe = isFinal ? buffer.endIndex : lastSafeIndex(in: buffer, forTag: openMarker)
            if !isFinal, readsBareFunctions {
                safe = min(safe, lastSafeIndex(in: buffer, forTag: Self.bareFunctionOpen))
            }
            if safe > buffer.startIndex {
                let toEmit = String(buffer[buffer.startIndex..<safe])
                if !toEmit.isEmpty { events.append(.text(toEmit)) }
                buffer = String(buffer[safe...])
            }
        }
    }

    /// The events for the block `body`, closed by `close` (nil if the stream ended inside it). A block with no
    /// call the format reads, or that never closed, is text exactly as written, markers included. If only the
    /// part after the last open marker in `body` is a call, the part before that marker is an unread block
    /// and text, or, when it is only whitespace, a repeated marker that is dropped.
    private mutating func blockEvents(_ body: String, close: String?) -> [Event] {
        if let close {
            let calls = readCalls(from: body)
            if !calls.isEmpty { return calls }
            if !openMarker.isEmpty, let lastOpen = body.range(of: openMarker, options: .backwards) {
                let inner = readCalls(from: String(body[lastOpen.upperBound...]))
                if !inner.isEmpty {
                    let before = String(body[..<lastOpen.lowerBound])
                    if before.allSatisfy(\.isWhitespace) { return inner }
                    unparsedBlockCount += 1
                    return [.text(openMarker + before)] + inner
                }
            }
        }
        unparsedBlockCount += 1
        return [.text(openMarker + body + (close ?? ""))]
    }

    /// The calls `body` holds. Calls it appears to hold but that were not read are added to `droppedCallCount`.
    private mutating func readCalls(from body: String) -> [Event] {
        let calls = parseToolCalls(from: body)
        if !calls.isEmpty {
            droppedCallCount += max(0, apparentCallCount(in: body) - calls.count)
        }
        return calls
    }

    /// How many calls `body` appears to hold: a JSON array's elements, or its invoke or function markers.
    private func apparentCallCount(in body: String) -> Int {
        func count(_ marker: String) -> Int {
            body.components(separatedBy: marker).count - 1
        }
        switch format {
        case .atem:
            return count("<atem:invoke")
        case .xmlFunction:
            return count("<function=")
        case .json:
            // JSON wins when it reads anything; otherwise the body is the Qwen3-Coder XML fallback.
            if Self.parseJSONToolCalls(from: body).isEmpty { return count("<function=") }
            let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("["), let data = trimmed.data(using: .utf8),
                let array = try? JSONSerialization.jsonObject(with: data) as? [Any]
            {
                return array.count
            }
            return 1
        }
    }

    private func parseToolCalls(from content: String) -> [Event] {
        switch format {
        case .json:
            // Qwen3-Coder shares Qwen3's `<tool_call>` markers, so it detects as `.json`.
            // Try JSON first; only fall back to XML `<function=…>` if JSON yields no call.
            // Attempting JSON first avoids misrouting a JSON call whose arg text contains
            // `<function=`.
            let jsonEvents = Self.parseJSONToolCalls(from: content)
            return jsonEvents.isEmpty ? parseXMLFunctionToolCalls(from: content) : jsonEvents
        case .atem:
            return parseATEMToolCalls(from: content)
        case .xmlFunction:
            return parseXMLFunctionToolCalls(from: content)
        }
    }

    // MARK: - JSON Format

    /// Single object `{"name":..}` (Qwen3) or array `[{"name":..},..]` (Mistral). A forced `tool_choice` reply
    /// has the same shape and is read here too. Empty when `json` is neither.
    package static func parseJSONToolCalls(from json: String) -> [Event] {
        let trimmed = json.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = trimmed.data(using: .utf8) else { return [] }

        if trimmed.hasPrefix("["),
            let array = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        {
            // Every element is an object here (or the decode above fails), so text element i is object i.
            let elements = RawJSON.arrayElements(of: trimmed)
            return array.enumerated().compactMap { index, obj in
                makeJSONToolCallEvent(from: obj, rawObject: index < elements.count ? elements[index] : nil)
            }
        }

        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return makeJSONToolCallEvent(from: obj, rawObject: trimmed).map { [$0] } ?? []
        }

        return []
    }

    /// `rawObject` is the model's text for the call object. Its `arguments` value is passed on as written when
    /// it is a JSON object, so key order, `/` and number spelling are the model's. The object is re-encoded only
    /// when the text cannot give it back (no raw text, or the key is spelled with escapes). A string `arguments`
    /// passes through decoded, as before.
    private static func makeJSONToolCallEvent(from obj: [String: Any], rawObject: String?) -> Event? {
        guard let name = obj["name"] as? String else { return nil }

        let argsJSON: String
        if let argsDict = obj["arguments"] as? [String: Any] {
            if let raw = rawObject.flatMap({ RawJSON.memberValue(of: $0, key: "arguments") }),
                raw.hasPrefix("{"), RawJSON.isJSON(raw)
            {
                argsJSON = raw
            } else {
                // No key order to recover here: `[String: Any]` has none. Only reached for escaped keys.
                argsJSON =
                    (try? JSONSerialization.data(withJSONObject: argsDict, options: [.withoutEscapingSlashes]))
                    .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
            }
        } else if let argsStr = obj["arguments"] as? String {
            argsJSON = argsStr
        } else {
            argsJSON = "{}"
        }

        let callId = "call_\(UUID().uuidString.prefix(8).lowercased())"
        return .toolCall(id: callId, name: name, argsJSON: argsJSON)
    }

    // MARK: - ATEM Format

    /// Parse `<atem:invoke name="fn"><atem:parameter name="k">v</atem:parameter></atem:invoke>` blocks.
    private func parseATEMToolCalls(from xml: String) -> [Event] {
        let invokePattern = "<atem:invoke\\s+name=\"([^\"]+)\"[^>]*>(.*?)</atem:invoke>"
        guard let invokeRegex = try? NSRegularExpression(pattern: invokePattern, options: .dotMatchesLineSeparators)
        else { return [] }

        let nsString = xml as NSString
        let matches = invokeRegex.matches(in: xml, range: NSRange(location: 0, length: nsString.length))

        return matches.compactMap { match -> Event? in
            guard match.numberOfRanges >= 3 else { return nil }
            let name = nsString.substring(with: match.range(at: 1))
            let body = nsString.substring(with: match.range(at: 2))
            // ATEM has no JSON of its own to pass on, so the arguments are encoded here, in the order written.
            let argsJSON = RawJSON.object(parseATEMParameters(from: body))
            let callId = "call_\(UUID().uuidString.prefix(8).lowercased())"
            return .toolCall(id: callId, name: name, argsJSON: argsJSON)
        }
    }

    private func parseATEMParameters(from body: String) -> [(key: String, json: String)] {
        let paramPattern = "<atem:parameter\\s+name=\"([^\"]+)\">(.*?)</atem:parameter>"
        guard let paramRegex = try? NSRegularExpression(pattern: paramPattern, options: .dotMatchesLineSeparators)
        else { return [] }

        let nsBody = body as NSString
        let matches = paramRegex.matches(in: body, range: NSRange(location: 0, length: nsBody.length))

        var members: [(key: String, json: String)] = []
        for match in matches {
            guard match.numberOfRanges >= 3 else { continue }
            let key = nsBody.substring(with: match.range(at: 1))
            let rawValue = nsBody.substring(with: match.range(at: 2))
            RawJSON.setMember(&members, key, RawJSON.scalar(coerceATEMValue(rawValue)))
        }
        return members
    }

    /// Whether `text` is a JSON number literal: an optional minus, an integer part without leading
    /// zeros, then an optional fraction and exponent.
    private static func isJSONNumber(_ text: String) -> Bool {
        var bytes = text.utf8[...]
        func digits() -> Int {
            let count = bytes.prefix(while: { (0x30...0x39).contains($0) }).count
            bytes = bytes.dropFirst(count)
            return count
        }
        if bytes.first == UInt8(ascii: "-") { bytes = bytes.dropFirst() }
        if bytes.first == UInt8(ascii: "0") {
            bytes = bytes.dropFirst()
        } else if digits() == 0 {
            return false
        }
        if bytes.first == UInt8(ascii: ".") {
            bytes = bytes.dropFirst()
            guard digits() > 0 else { return false }
        }
        if bytes.first == UInt8(ascii: "e") || bytes.first == UInt8(ascii: "E") {
            bytes = bytes.dropFirst()
            if bytes.first == UInt8(ascii: "+") || bytes.first == UInt8(ascii: "-") { bytes = bytes.dropFirst() }
            guard digits() > 0 else { return false }
        }
        return bytes.isEmpty
    }

    private func coerceATEMValue(_ raw: String) -> Any {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "true" { return true }
        if trimmed == "false" { return false }
        // Only a JSON number literal is a number: `02134`, `+5`, `.5` and `5.` are text a tool
        // should receive as written (a ZIP code, a signed offset), not a number Swift can parse.
        guard Self.isJSONNumber(trimmed) else { return trimmed }
        if let intVal = Int(trimmed) { return intVal }
        // A value too large for Double parses as infinity, which JSONSerialization rejects
        // by raising an Objective-C exception that `try?` can't catch. Keep it a string.
        if let doubleVal = Double(trimmed), doubleVal.isFinite, trimmed.contains(".") { return doubleVal }
        return trimmed
    }

    // MARK: - XML Function Format (Qwen3-Coder)

    /// Parse `<function=NAME><parameter=K>V</parameter>…</function>` blocks (Qwen3-Coder).
    /// Values are coerced to bool/Int/Double/array/object so JSON-schema types survive.
    private func parseXMLFunctionToolCalls(from xml: String) -> [Event] {
        let fnPattern = "<function=([^>]+)>(.*?)</function>"
        guard let fnRegex = try? NSRegularExpression(pattern: fnPattern, options: .dotMatchesLineSeparators)
        else { return [] }

        let nsString = xml as NSString
        let matches = fnRegex.matches(in: xml, range: NSRange(location: 0, length: nsString.length))

        return matches.compactMap { match -> Event? in
            guard match.numberOfRanges >= 3 else { return nil }
            let name = nsString.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            let body = nsString.substring(with: match.range(at: 2))
            let argsJSON = RawJSON.object(parseXMLFunctionParameters(from: body))
            let callId = "call_\(UUID().uuidString.prefix(8).lowercased())"
            return .toolCall(id: callId, name: name, argsJSON: argsJSON)
        }
    }

    /// The parameters in the order the model wrote them, each value as JSON text.
    private func parseXMLFunctionParameters(from body: String) -> [(key: String, json: String)] {
        let paramPattern = "<parameter=([^>]+)>(.*?)</parameter>"
        guard let paramRegex = try? NSRegularExpression(pattern: paramPattern, options: .dotMatchesLineSeparators)
        else { return [] }

        let nsBody = body as NSString
        let matches = paramRegex.matches(in: body, range: NSRange(location: 0, length: nsBody.length))

        var members: [(key: String, json: String)] = []
        for match in matches where match.numberOfRanges >= 3 {
            let key = nsBody.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            let value = nsBody.substring(with: match.range(at: 2))
            RawJSON.setMember(&members, key, coerceXMLFunctionValue(value))
        }
        return members
    }

    /// JSON text for a parameter value. A `[`/`{` body that is JSON is kept as the model wrote it; anything else
    /// is a scalar coerced to its JSON-schema type.
    private func coerceXMLFunctionValue(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("[") || trimmed.hasPrefix("{"), RawJSON.isJSON(trimmed) {
            return trimmed
        }
        return RawJSON.scalar(coerceATEMValue(trimmed))
    }
}

// MARK: - Raw JSON

/// Byte-level reads and writes of JSON text for the parsers. `RawJSON.memberValue` and `arrayElements` return the
/// model's own bytes, without decoding or re-encoding them, so a call's arguments keep the key order, the `/`
/// and the number spelling the model wrote. Only the writers here build text, and they keep the order they are given.
enum RawJSON {
    /// The raw text of the value of `key` in the object `object`, or nil. The last duplicate wins, as
    /// `JSONSerialization` decodes it. A key spelled with escapes does not match.
    static func memberValue(of object: String, key: String) -> String? {
        let bytes = Array(object.utf8)
        var index = skipSpace(bytes, 0)
        guard index < bytes.count, bytes[index] == UInt8(ascii: "{") else { return nil }
        index += 1
        var found: String?
        while index < bytes.count {
            index = skipSpace(bytes, index)
            guard index < bytes.count, bytes[index] == UInt8(ascii: "\""), let keyEnd = stringEnd(bytes, index)
            else { break }
            let keyBytes = bytes[(index + 1)..<(keyEnd - 1)]
            index = skipSpace(bytes, keyEnd)
            guard index < bytes.count, bytes[index] == UInt8(ascii: ":") else { break }
            index = skipSpace(bytes, index + 1)
            guard let end = valueEnd(bytes, index) else { break }
            if keyBytes.elementsEqual(key.utf8) {
                found = String(decoding: bytes[index..<end], as: UTF8.self)
            }
            index = skipSpace(bytes, end)
            guard index < bytes.count, bytes[index] == UInt8(ascii: ",") else { break }
            index += 1
        }
        return found
    }

    /// The raw texts of the elements of the array `array`, in order. Empty when `array` is not an array.
    static func arrayElements(of array: String) -> [String] {
        let bytes = Array(array.utf8)
        var index = skipSpace(bytes, 0)
        guard index < bytes.count, bytes[index] == UInt8(ascii: "[") else { return [] }
        index += 1
        var elements: [String] = []
        while index < bytes.count {
            index = skipSpace(bytes, index)
            guard index < bytes.count, bytes[index] != UInt8(ascii: "]"), let end = valueEnd(bytes, index)
            else { break }
            elements.append(String(decoding: bytes[index..<end], as: UTF8.self))
            index = skipSpace(bytes, end)
            guard index < bytes.count, bytes[index] == UInt8(ascii: ",") else { break }
            index += 1
        }
        return elements
    }

    /// True when `text` parses as JSON.
    static func isJSON(_ text: String) -> Bool {
        (try? JSONSerialization.jsonObject(with: Data(text.utf8))) != nil
    }

    /// A JSON string literal for `text`, with `/` left unescaped.
    static func string(_ text: String) -> String {
        // JSONSerialization writes a one-element array; the brackets are the array's, not the string's.
        guard
            let data = try? JSONSerialization.data(withJSONObject: [text], options: [.withoutEscapingSlashes]),
            let encoded = String(data: data, encoding: .utf8), encoded.count >= 2
        else { return "\"\"" }
        return String(encoded.dropFirst().dropLast())
    }

    /// JSON text for a scalar the parsers coerced: a string, a number or a boolean.
    static func scalar(_ value: Any) -> String {
        if let text = value as? String { return string(text) }
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes]),
            let text = String(data: data, encoding: .utf8)
        else { return "null" }
        return text
    }

    /// A JSON object from `members`, in that order, each value already JSON text. Compact, as `JSONSerialization` writes.
    static func object(_ members: [(key: String, json: String)]) -> String {
        "{" + members.map { string($0.key) + ":" + $0.json }.joined(separator: ",") + "}"
    }

    /// Sets `key` to `json`: replaces the value of an existing key in place, else appends it.
    static func setMember(_ members: inout [(key: String, json: String)], _ key: String, _ json: String) {
        if let index = members.firstIndex(where: { $0.key == key }) {
            members[index].json = json
        } else {
            members.append((key: key, json: json))
        }
    }

    /// JSON whitespace: space, tab, line feed, carriage return.
    private static let whitespace: [UInt8] = [0x20, 0x09, 0x0A, 0x0D]
    /// What ends a bare number, `true`, `false` or `null`.
    private static let delimiters: [UInt8] = [UInt8(ascii: ","), UInt8(ascii: "}"), UInt8(ascii: "]")] + whitespace

    private static func skipSpace(_ bytes: [UInt8], _ start: Int) -> Int {
        var index = start
        while index < bytes.count, whitespace.contains(bytes[index]) { index += 1 }
        return index
    }

    /// The index just past the string that opens at `start`, or nil when it never closes.
    private static func stringEnd(_ bytes: [UInt8], _ start: Int) -> Int? {
        var index = start + 1
        while index < bytes.count {
            switch bytes[index] {
            case UInt8(ascii: "\\"): index += 2
            case UInt8(ascii: "\""): return index + 1
            default: index += 1
            }
        }
        return nil
    }

    /// The index just past the JSON value that starts at `start`, or nil when no complete value starts there.
    private static func valueEnd(_ bytes: [UInt8], _ start: Int) -> Int? {
        guard start < bytes.count else { return nil }
        switch bytes[start] {
        case UInt8(ascii: "\""):
            return stringEnd(bytes, start)
        case UInt8(ascii: "{"), UInt8(ascii: "["):
            var depth = 0
            var index = start
            while index < bytes.count {
                switch bytes[index] {
                case UInt8(ascii: "\""):
                    guard let end = stringEnd(bytes, index) else { return nil }
                    index = end
                    continue
                case UInt8(ascii: "{"), UInt8(ascii: "["):
                    depth += 1
                case UInt8(ascii: "}"), UInt8(ascii: "]"):
                    depth -= 1
                    if depth == 0 { return index + 1 }
                default:
                    break
                }
                index += 1
            }
            return nil
        default:
            // A number, `true`, `false` or `null`: up to the next delimiter.
            var index = start
            while index < bytes.count, !delimiters.contains(bytes[index]) {
                index += 1
            }
            return index > start ? index : nil
        }
    }
}

// MARK: - Tool Call Marker Detection

public struct ToolCallDetection: Sendable {
    public let openMarker: String
    public let closeMarker: String
    public let format: ToolCallParser.Format
    /// Whether the chat template renders tools from a system message's `tools` key (e.g. Phi)
    /// rather than the top-level `tools` variable (e.g. Qwen3).
    public let toolsInSystemMessage: Bool

    public init(
        openMarker: String,
        closeMarker: String,
        format: ToolCallParser.Format,
        toolsInSystemMessage: Bool = false
    ) {
        self.openMarker = openMarker
        self.closeMarker = closeMarker
        self.format = format
        self.toolsInSystemMessage = toolsInSystemMessage
    }
}

/// Injects the tools JSON into a system message for dialects whose chat template reads
/// `message['tools']` (e.g. Phi). Attaches to an existing system message, else synthesizes a
/// leading one. Gate the call on `toolsInSystemMessage` so top-level-`tools` families (e.g. Qwen3)
/// are not perturbed by a synthetic system message.
/// Serializes tool specs to a JSON string for the `applyToolsToSystemMessage` injection.
/// Keys are sorted so the server and FM paths produce identical output.
public func toolsJSONForSystemMessage(_ toolSpecs: [[String: any Sendable]]) -> String? {
    guard
        let data = try? JSONSerialization.data(withJSONObject: toolSpecs, options: [.sortedKeys]),
        let json = String(data: data, encoding: .utf8)
    else { return nil }
    return json
}

public func applyToolsToSystemMessage(
    _ messages: [[String: any Sendable]],
    toolsJSON: String
) -> [[String: any Sendable]] {
    var out = messages
    // A `developer` message is the system message when the template takes that role as it is.
    if let idx = out.firstIndex(where: { ["system", "developer"].contains($0["role"] as? String) }) {
        out[idx]["tools"] = toolsJSON
    } else {
        // Content is empty by design: Phi's template renders a system message's tools as
        // "<|system|>{content}<|tool|>{tools}<|/tool|>", so the tools carry the payload and the
        // content adds nothing. Empty string (not nil) concatenates cleanly in the template.
        out.insert(["role": "system", "content": "", "tools": toolsJSON], at: 0)
    }
    return out
}

/// Attaches tool specs to a system message when the detected dialect reads `message['tools']`
/// (e.g. Phi). No-op when no specs, no detection, or the dialect uses top-level `tools` (e.g.
/// Qwen3). Shared by the server (ChatHandler) and FM (CoreAILanguageModel) prompt-building paths.
public func injectToolsIntoSystemMessageIfNeeded(
    _ messages: [[String: any Sendable]],
    toolSpecs: [[String: any Sendable]]?,
    detection: ToolCallDetection?
) -> [[String: any Sendable]] {
    guard let toolSpecs, detection?.toolsInSystemMessage == true,
        let toolsJSON = toolsJSONForSystemMessage(toolSpecs)
    else { return messages }
    return applyToolsToSystemMessage(messages, toolsJSON: toolsJSON)
}

extension ToolCallDetection {
    /// `id` as the chat template takes a tool call ID. Mistral's `[TOOL_CALLS]` templates refuse any ID
    /// that is not 9 alphanumeric characters, so for that dialect an ID such as `call_ab12cd34` becomes
    /// its last 9 letters and digits, left-padded with `0`. A call and its result map the same way, so
    /// they still pair up. Other dialects get `id` unchanged.
    public func templateCallId(_ id: String) -> String {
        guard openMarker == "[TOOL_CALLS]" else { return id }
        let alphanumeric = id.filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        let last9 = String(alphanumeric.suffix(9))
        return String(repeating: "0", count: 9 - last9.count) + last9
    }

    /// The open marker's token ID when the marker is one vocabulary entry (`<tool_call>` in Qwen3 and
    /// SmolLM3); nil when the model writes it as several tokens.
    public func openMarkerTokenId(in tokenizer: any Tokenizer) -> Int32? {
        guard tokenizer.vocabContains(openMarker), let id = tokenizer.convertTokenToId(openMarker) else { return nil }
        return Int32(id)
    }
}

/// Probes a tokenizer's vocabulary for known tool-call special tokens.
public func detectToolCallFormat(using tokenizer: any Tokenizer) -> ToolCallDetection? {
    // ATEM special tokens (if a future tokenizer adds them)
    if tokenizer.vocabContains("<atem:function_calls>"),
        tokenizer.vocabContains("</atem:function_calls>")
    {
        return ToolCallDetection(
            openMarker: "<atem:function_calls>",
            closeMarker: "</atem:function_calls>",
            format: .atem
        )
    }

    // ATEM via agentic model signature: <|eom|> + <|eot|> + <|start|> + <|message|>
    // indicate a Meta agentic model that emits ATEM tags as regular text.
    if tokenizer.vocabContains("<|eom|>"),
        tokenizer.vocabContains("<|eot|>"),
        tokenizer.vocabContains("<|start|>"),
        tokenizer.vocabContains("<|message|>")
    {
        return ToolCallDetection(
            openMarker: "<atem:function_calls>",
            closeMarker: "</atem:function_calls>",
            format: .atem
        )
    }

    // `toolsInSystem`: Phi's template reads tools from the system message; other JSON dialects
    // use the top-level `tools` variable.
    let tagPairs: [(open: String, close: String, toolsInSystem: Bool)] = [
        ("<tool_call>", "</tool_call>", false),
        ("<|tool_call|>", "<|/tool_call|>", true),
        ("<function_calls>", "</function_calls>", false),
    ]
    for pair in tagPairs
    where tokenizer.vocabContains(pair.open)
        && tokenizer.vocabContains(pair.close)
    {
        return ToolCallDetection(
            openMarker: pair.open, closeMarker: pair.close, format: .json,
            toolsInSystemMessage: pair.toolsInSystem)
    }
    if tokenizer.vocabContains("[TOOL_CALLS]") {
        return ToolCallDetection(openMarker: "[TOOL_CALLS]", closeMarker: "\n", format: .json)
    }
    return nil
}

// MARK: - Thinking Format Detection

/// The thinking format for a tokenizer: the one its vocabulary marks, or `<think>` when it marks none.
public func detectThinkingFormat(using tokenizer: any Tokenizer) -> ThinkTagParser.Format {
    if tokenizer.vocabContains("<|eom|>"),
        tokenizer.vocabContains("<|eot|>"),
        tokenizer.vocabContains("<|message|>")
    {
        return .agentic(
            selfMarker: "to=self<|message|>",
            userMarker: "to=user<|message|>",
            endOfMessage: "<|eom|>",
            endOfTurn: "<|eot|>"
        )
    }

    let candidates: [(open: String, close: String)] = [
        ("<think>", "</think>"),
        ("<|reasoning_start|>", "<|reasoning_end|>"),
    ]
    for pair in candidates {
        if tokenizer.vocabContains(pair.open),
            tokenizer.vocabContains(pair.close)
        {
            return .tagPair(open: pair.open, close: pair.close)
        }
    }

    // Gemma 4 opens its block with `<|channel>` and then the label `thought`, which is one ordinary
    // token. Harmony's `<|channel|>` is a different token and does not match this exact probe.
    if tokenizer.vocabContains("<|channel>"),
        tokenizer.vocabContains("<channel|>")
    {
        return .tagPair(open: ThinkTagParser.gemmaChannelOpen, close: "<channel|>")
    }
    return .tagPair(open: "<think>", close: "</think>")
}

/// Turn-end token ID for an agentic thinking format, or nil.
///
/// Agentic models stop on `<|eot|>` so a runner doesn't loop self->user turns.
/// Returns the id only when the format is `.agentic` and its `endOfTurn` token
/// is a genuine vocabulary entry.
public func agenticEndOfTurnTokenId(
    thinkingFormat: ThinkTagParser.Format,
    tokenizer: any Tokenizer
) -> Int32? {
    guard case .agentic(_, _, _, let eot) = thinkingFormat,
        tokenizer.vocabContains(eot),
        let id = tokenizer.convertTokenToId(eot)
    else { return nil }
    return Int32(id)
}
