// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// Streaming parser that detects tool call blocks in the model's token stream.
public struct ToolCallParser: Sendable {
    public enum Event: Sendable {
        case text(String)
        case toolCall(id: String, name: String, argsJSON: String)
    }

    /// A tool call block as the model wrote it, and the calls read from it.
    public struct Block: Sendable {
        /// The text between the markers, as written.
        public let text: String
        /// Whether the close marker ended the block; false when the stream ended inside it. A newline-closed block
        /// (Mistral's `[TOOL_CALLS]`) that the stream ends inside is not closed either, though its calls are read.
        public let isClosed: Bool
        /// The `.toolCall` events read from the block; empty when it held none the format reads.
        public let calls: [Event]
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
    /// The offered tools' parameter types, which decide how an XML or ATEM argument value is read.
    private let argumentTypes: ToolArgumentTypes
    /// Called once with each block, closed or cut off by the end of the stream.
    private let onBlock: (@Sendable (Block) -> Void)?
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
        format: Format = .json,
        argumentTypes: ToolArgumentTypes = ToolArgumentTypes(),
        onBlock: (@Sendable (Block) -> Void)? = nil
    ) {
        self.openMarker = openMarker
        self.closeMarker = closeMarker
        self.format = format
        self.argumentTypes = argumentTypes
        self.onBlock = onBlock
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
            reportBlock(body, isClosed: true, calls: calls)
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
            reportBlock(buffer, isClosed: false, calls: [])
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

    /// The events for the block `body`, closed by `close` (nil if the stream ended inside it), passed once to
    /// `onBlock`.
    private mutating func blockEvents(_ body: String, close: String?) -> [Event] {
        let events = readBlock(body, close: close)
        if onBlock != nil {
            let calls = events.filter {
                if case .toolCall = $0 { true } else { false }
            }
            reportBlock(body, isClosed: close?.isEmpty == false, calls: calls)
        }
        return events
    }

    /// Passes a block to `onBlock`: one between the markers, or a bare `<function=…>` call that the close
    /// marker ends (closed) or the stream ends inside (not closed).
    private func reportBlock(_ body: String, isClosed: Bool, calls: [Event]) {
        onBlock?(Block(text: body, isClosed: isClosed, calls: calls))
    }

    /// A block with no call the format reads, or that never closed, is text exactly as written, markers
    /// included. If only the part after the last open marker in `body` is a call, the part before that marker
    /// is an unread block and text, or, when it is only whitespace, a repeated marker that is dropped.
    private mutating func readBlock(_ body: String, close: String?) -> [Event] {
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
            return array.compactMap { Self.makeJSONToolCallEvent(from: $0) }
        }

        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return Self.makeJSONToolCallEvent(from: obj).map { [$0] } ?? []
        }

        return []
    }

    private static func makeJSONToolCallEvent(from obj: [String: Any]) -> Event? {
        guard let name = obj["name"] as? String else { return nil }

        let argsJSON: String
        if let argsDict = obj["arguments"] as? [String: Any],
            let argsData = try? JSONSerialization.data(withJSONObject: argsDict),
            let argsStr = String(data: argsData, encoding: .utf8)
        {
            argsJSON = argsStr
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
            let args = parseATEMParameters(from: body, tool: name)
            let argsJSON: String
            if args.isEmpty {
                argsJSON = "{}"
            } else if let data = try? JSONSerialization.data(withJSONObject: args),
                let str = String(data: data, encoding: .utf8)
            {
                argsJSON = str
            } else {
                argsJSON = "{}"
            }
            let callId = "call_\(UUID().uuidString.prefix(8).lowercased())"
            return .toolCall(id: callId, name: name, argsJSON: argsJSON)
        }
    }

    /// A parameter ends at the first `</atem:parameter>` after it, so its value may hold `<atem:parameter` text. One
    /// with no `</atem:parameter>` after it ends at the next `<atem:parameter` or at the end of the invoke.
    private func parseATEMParameters(from body: String, tool: String) -> [String: Any] {
        let paramPattern =
            "<atem:parameter\\s+name=\"([^\"]+)\">(?:(.*?)</atem:parameter>|(.*?)(?=<atem:parameter\\s|\\z))"
        guard let paramRegex = try? NSRegularExpression(pattern: paramPattern, options: .dotMatchesLineSeparators)
        else { return [:] }

        let nsBody = body as NSString
        let matches = paramRegex.matches(in: body, range: NSRange(location: 0, length: nsBody.length))

        var result: [String: Any] = [:]
        for match in matches {
            guard match.numberOfRanges >= 4 else { continue }
            let key = nsBody.substring(with: match.range(at: 1))
            result[key] = Self.argumentValue(
                Self.value(of: match, in: nsBody), types: argumentTypes.types(ofParameter: key, inTool: tool),
                guessesJSON: false)
        }
        return result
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

    // MARK: - XML Function Format (Qwen3-Coder)

    /// Parse `<function=NAME><parameter=K>V</parameter>…</function>` blocks (Qwen3-Coder).
    /// Each value is read as its parameter's schema type, or guessed when the tool has none for it.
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
            let argsJSON = jsonString(from: parseXMLFunctionParameters(from: body, tool: name))
            let callId = "call_\(UUID().uuidString.prefix(8).lowercased())"
            return .toolCall(id: callId, name: name, argsJSON: argsJSON)
        }
    }

    /// A parameter ends at the first `</parameter>` after it, so its value may hold `<parameter=` text, unless a
    /// `<parameter=` starts a line before it: the template writes each tag on its own line, so a parameter missing
    /// its `</parameter>` ends at the next one, as in vLLM's Qwen3-Coder parser. One with no `</parameter>` after
    /// it ends at the next `<parameter=` or at `</function>`.
    private func parseXMLFunctionParameters(from body: String, tool: String) -> [String: Any] {
        let paramPattern = "<parameter=([^>]+)>(?:((?:(?!\\n<parameter=).)*?)</parameter>|(.*?)(?=<parameter=|\\z))"
        guard let paramRegex = try? NSRegularExpression(pattern: paramPattern, options: .dotMatchesLineSeparators)
        else { return [:] }

        let nsBody = body as NSString
        let matches = paramRegex.matches(in: body, range: NSRange(location: 0, length: nsBody.length))

        var result: [String: Any] = [:]
        for match in matches where match.numberOfRanges >= 4 {
            let key = nsBody.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            result[key] = Self.argumentValue(
                Self.value(of: match, in: nsBody), types: argumentTypes.types(ofParameter: key, inTool: tool),
                guessesJSON: true)
        }
        return result
    }

    // MARK: - Argument Values

    /// The value text of a parameter `match`: group 2 when its close tag ended it, else group 3.
    private static func value(of match: NSTextCheckingResult, in body: NSString) -> String {
        let closed = match.range(at: 2)
        return body.substring(with: closed.location != NSNotFound ? closed : match.range(at: 3))
    }

    /// The JSON value of an argument the model wrote as `raw` text between parameter tags.
    ///
    /// With `types`, one newline after the open tag and one before the close (or the end of the call, when the
    /// close is missing) are part of the format and are dropped; any other whitespace is the value's (a file's
    /// final newline, an `old_string`'s indentation). The value is the first of null, integer, number, boolean,
    /// object, array and string that the type list has and the text reads as, as vLLM converts: a boolean is
    /// `true`, `false`, `1` or `0` in any case; a string type keeps the text as it is. Text that fits none of the
    /// types stays a string, for the client to refuse. Without `types`, the value is trimmed of surrounding
    /// whitespace and guessed: `true`/`false`, a whole number, a decimal and, when `guessesJSON`, a JSON array or
    /// object.
    static func argumentValue(_ raw: String, types: Set<ToolArgumentTypes.ValueType>?, guessesJSON: Bool) -> Any {
        var value = Substring(raw)
        if value.hasPrefix("\n") { value = value.dropFirst() }
        if value.hasSuffix("\n") { value = value.dropLast() }
        let text = String(value)
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let types, !types.isEmpty else { return guessedValue(trimmed, guessesJSON: guessesJSON) }
        for type in ToolArgumentTypes.ValueType.conversionOrder where types.contains(type) {
            switch type {
            case .null:
                if trimmed.lowercased() == "null" { return NSNull() }
            case .integer:
                if let int = Int(trimmed) { return int }
            case .number:
                if let int = Int(trimmed) { return int }
                if let double = finiteDouble(trimmed) { return double }
            case .boolean:
                switch trimmed.lowercased() {
                case "true", "1": return true
                case "false", "0": return false
                default: break
                }
            case .object:
                if let object = jsonContainer(trimmed) as? [String: Any] { return object }
            case .array:
                if let array = jsonContainer(trimmed) as? [Any] { return array }
            case .string:
                return text
            }
        }
        return text
    }

    /// The value of an argument whose parameter type is not known, from its `trimmed` text.
    private static func guessedValue(_ trimmed: String, guessesJSON: Bool) -> Any {
        if guessesJSON, trimmed.hasPrefix("[") || trimmed.hasPrefix("{"), let json = jsonContainer(trimmed) {
            return json
        }
        if trimmed == "true" { return true }
        if trimmed == "false" { return false }
        // Only a JSON number literal is a number: `02134`, `+5`, `.5` and `5.` stay text a tool
        // receives as written (a ZIP code, a signed offset).
        if Self.isJSONNumber(trimmed) {
            if let int = Int(trimmed) { return int }
            if trimmed.contains("."), let double = finiteDouble(trimmed) { return double }
        }
        return trimmed
    }

    /// A value too large for Double parses as infinity, which JSONSerialization rejects by raising an
    /// Objective-C exception that `try?` can't catch, so only a finite one is a number. Hex (`0x10`) is not
    /// one: Swift's `Double` reads it, but Python's `float` does not, so vLLM keeps it as text.
    private static func finiteDouble(_ text: String) -> Double? {
        guard !text.contains(where: { $0 == "x" || $0 == "X" }), let double = Double(text), double.isFinite
        else { return nil }
        return double
    }

    /// The JSON array or object `text` holds, if it can be written back as JSON.
    private static func jsonContainer(_ text: String) -> Any? {
        guard let data = text.data(using: .utf8), let json = try? JSONSerialization.jsonObject(with: data),
            JSONSerialization.isValidJSONObject(json)
        else { return nil }
        return json
    }

    /// Deterministic JSON object string (sorted keys) from coerced args.
    private func jsonString(from dict: [String: Any]) -> String {
        guard !dict.isEmpty,
            let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
            let str = String(data: data, encoding: .utf8)
        else { return "{}" }
        return str
    }
}

// MARK: - Tool Argument Types

/// The JSON-schema types the offered tools declare for their parameters, by tool name and parameter name.
///
/// Formats that write each argument as text between tags (Qwen3-Coder XML, ATEM) need them to read a value:
/// `False` is a boolean for a boolean parameter, and `[1, 2]` or `42` is text for a string one.
public struct ToolArgumentTypes: Sendable, Equatable {
    /// A JSON-schema `type`.
    public enum ValueType: String, Sendable, Hashable {
        case null, integer, number, boolean, object, array, string

        /// The order a value is tried in when a parameter allows several types, as vLLM tries them.
        static let conversionOrder: [ValueType] = [.null, .integer, .number, .boolean, .object, .array, .string]

        /// The type a schema `type` name means, read as vLLM reads it: trimmed, any case, and with vLLM's aliases
        /// (`str`, `int`, `float`, `bool`, `dict`, `list`, ...).
        init?(schemaName name: String) {
            let name = name.trimmingCharacters(in: .whitespaces).lowercased()
            self.init(rawValue: Self.aliases[name] ?? name)
        }

        /// vLLM's `_TYPE_ALIASES`.
        private static let aliases: [String: String] = [
            "str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
            "int": "integer", "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer",
            "uint64": "integer", "long": "integer", "short": "integer", "unsigned": "integer",
            "float": "number", "float32": "number", "float64": "number", "double": "number",
            "bool": "boolean", "dict": "object", "arr": "array", "list": "array", "sequence": "array",
        ]
    }

    private var byTool: [String: [String: Set<ValueType>]]

    /// Types by tool name, then parameter name.
    public init(_ byTool: [String: [String: Set<ValueType>]] = [:]) {
        self.byTool = byTool
    }

    /// Types from each tool's name and its `parameters` JSON schema, decoded as by JSONSerialization. A
    /// parameter's types come from its `type` (a name or a list), its `enum` values and its `anyOf`, `oneOf` and
    /// `allOf` choices. A tool whose schema is nil or has no `properties`, a parameter with no type found, and
    /// one with an `anyOf` or `oneOf` choice that names no type (such as a `$ref`) have none. A later tool with
    /// the same name replaces an earlier one.
    public init(schemas: [(name: String, parameters: [String: Any]?)]) {
        var byTool: [String: [String: Set<ValueType>]] = [:]
        for (name, schema) in schemas {
            guard let properties = schema?["properties"] as? [String: Any] else {
                byTool[name] = nil
                continue
            }
            byTool[name] = properties.compactMapValues { Self.types(in: $0) }
        }
        self.byTool = byTool
    }

    /// The types `parameter` of `tool` may take, or nil when they are not known.
    public func types(ofParameter parameter: String, inTool tool: String) -> Set<ValueType>? {
        byTool[tool]?[parameter]
    }

    /// The types `schema` allows, or nil when it names none or allows a choice it names no type for.
    private static func types(in schema: Any) -> Set<ValueType>? {
        guard let schema = schema as? [String: Any] else { return nil }
        var types = Set<ValueType>()
        switch schema["type"] {
        case let name as String:
            if let type = ValueType(schemaName: name) { types.insert(type) }
        case let names as [Any]:
            types.formUnion(names.compactMap { ($0 as? String).flatMap(ValueType.init(schemaName:)) })
        default:
            break
        }
        for value in schema["enum"] as? [Any] ?? [] {
            types.insert(valueType(of: value))
        }
        for key in ["anyOf", "oneOf"] {
            for choice in schema[key] as? [Any] ?? [] {
                // A value may be any type a choice such as `{"$ref": ...}` allows, so the types are not known.
                guard let choiceTypes = Self.types(in: choice) else { return nil }
                types.formUnion(choiceTypes)
            }
        }
        for choice in schema["allOf"] as? [Any] ?? [] {
            types.formUnion(Self.types(in: choice) ?? [])
        }
        return types.isEmpty ? nil : types
    }

    /// The type of a value JSONSerialization decoded.
    private static func valueType(of value: Any) -> ValueType {
        switch CoreAILanguageModel.CoreAIExecutor.JSONValue(value) {
        case .string: .string
        case .int: .integer
        case .double: .number
        case .bool: .boolean
        case .array: .array
        case .object: .object
        case .null: .null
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
