// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// How past tool calls and tool results reach the chat template.
///
/// In an agentic loop the client sends back the model's earlier calls (`tool_calls` on an assistant message) and
/// their results (role `tool` messages). Some chat templates drop the calls or render the results as plain user
/// turns, so the model never sees what it already called and calls it again. The two rewrites put that history
/// into the prompt in the model's own format:
///
/// - `markers` writes each past call into the assistant message's text between the model's tool-call markers, in
///   the model's own format, e.g. `<tool_call>{"name": "get_weather", "arguments": {...}}</tool_call>`, and removes
///   `tool_calls` from that message so the template cannot render the call twice. JSON tool-call dialects only;
///   the others keep the template's rendering.
/// - `response` wraps each tool result in `<tool_response>` ... `</tool_response>`, so the model can tell a result
///   from a user message.
///
/// `markers,response` applies both.
///
/// `markers`, `response` and `markers,response` are for measuring campaigns and evals; `auto` rewrites only where a
/// rewrite was measured.
package enum ToolHistoryMode: String, Sendable, CaseIterable {
    /// Rewrite only the measured case (`ToolHistoryRendering.resolve`); every other model resolves to `template`, so
    /// its prompts are unchanged.
    case auto
    /// No rewrite: pass `tool_calls` and role `tool` messages to the chat template as the client sent them.
    case template
    /// Write each past call into the assistant text between the model's tool-call markers.
    case markers
    /// Wrap each tool result in `<tool_response>` ... `</tool_response>`.
    case response
    /// Both `markers` and `response`.
    case markersAndResponse = "markers,response"
}

/// An open and a close marker, e.g. `<tool_call>` and `</tool_call>`.
package struct MarkerPair: Sendable, Equatable {
    package let open: String
    package let close: String

    package init(open: String, close: String) {
        self.open = open
        self.close = close
    }
}

/// What `apply` rewrites; resolved once per model. SmolLM3's template drops past `tool_calls` and renders tool
/// results as user turns, so the model repeats its call; writing the call in its markers and wrapping the result
/// fixed that (SmolLM3-3B, reasoning off, 21 samples: 0/21 answers without, 21/21 with).
package struct ToolHistoryRendering: Sendable, Equatable {
    /// Markers for past calls; nil leaves `tool_calls` to the template.
    package let callMarkers: MarkerPair?
    /// Markers for tool results; nil leaves role `tool` content as is.
    package let responseMarkers: MarkerPair?
    /// One line for the startup log, e.g. "auto -> markers,response (template drops tool_calls; ...)".
    package let summary: String
    /// The mode this rendering resolved to, never `.auto`.
    package let mode: ToolHistoryMode

    package init(callMarkers: MarkerPair?, responseMarkers: MarkerPair?, summary: String) {
        self.callMarkers = callMarkers
        self.responseMarkers = responseMarkers
        self.summary = summary
        self.mode = Self.resolvedMode(writesCalls: callMarkers != nil, writesResults: responseMarkers != nil)
    }

    package static let template = ToolHistoryRendering(callMarkers: nil, responseMarkers: nil, summary: "template")

    package var rewritesAnything: Bool { callMarkers != nil || responseMarkers != nil }

    /// The mode that writes what the flags say.
    private static func resolvedMode(writesCalls: Bool, writesResults: Bool) -> ToolHistoryMode {
        switch (writesCalls, writesResults) {
        case (false, false): .template
        case (true, false): .markers
        case (false, true): .response
        case (true, true): .markersAndResponse
        }
    }

    /// Candidate markers for tool results.
    package static let responsePairs: [MarkerPair] = [
        MarkerPair(open: "<tool_response>", close: "</tool_response>")
    ]

    /// The rendering for `mode` on a model with `tokenizer` and tool-call `detection`.
    ///
    /// A probe renders two short conversations through the chat template, so it reads what the template does
    /// rather than its source. `.auto` rewrites only the case measured on SmolLM3-3B with reasoning off: JSON call
    /// markers, a template that drops `tool_calls` and renders role `tool` as a plain user turn, and a one-token
    /// `<tool_response>` pair. It does not look at the reasoning setting. Explicit modes write what they name, except
    /// a result wrap the template already writes. A probe that throws resolves `.auto` to `.template`.
    package static func resolve(
        mode: ToolHistoryMode, tokenizer: any Tokenizer, detection: ToolCallDetection?
    ) -> ToolHistoryRendering {
        // The model's own JSON call markers. The ATEM, XML-function and Mistral dialects serialize calls
        // differently, so they keep the template's rendering.
        let callPair: MarkerPair? = {
            guard let detection, detection.format == .json, detection.closeMarker != "\n" else { return nil }
            return MarkerPair(open: detection.openMarker, close: detection.closeMarker)
        }()
        let resultPair = responsePairs.first { tokenizer.vocabContains($0.open) && tokenizer.vocabContains($0.close) }
        let probe: Probe?
        let probeFailure: String?
        do {
            probe = try Probe(tokenizer: tokenizer)
            probeFailure = nil
        } catch {
            probe = nil
            probeFailure = "\(error)"
        }

        // Explicit modes: write what the flags say, except a result wrap the template already writes, which would
        // wrap each result twice.
        func explicit(writesCalls: Bool, writesResults: Bool) -> ToolHistoryRendering {
            let templateWrapsResults = probe?.templateWrapsResults ?? false
            let callMarkers = writesCalls ? callPair : nil
            let responseMarkers = writesResults && !templateWrapsResults ? (resultPair ?? responsePairs[0]) : nil
            var reason = "explicit"
            if writesCalls && callPair == nil { reason += "; no JSON tool-call markers, calls stay in the template" }
            if writesResults && templateWrapsResults {
                reason += "; the template already wraps tool results, left to it"
            } else if writesResults && resultPair == nil {
                reason += "; no one-token <tool_response>, written as text"
            }
            if let probe, callMarkers != nil, probe.templateRendersCalls {
                reason += "; warning: the template also renders tool_calls, they are dropped"
            }
            if let probeFailure { reason += "; probe failed: \(probeFailure)" }
            return make(mode: mode, callMarkers: callMarkers, responseMarkers: responseMarkers, reason: reason)
        }

        switch mode {
        case .auto:
            guard let probe else {
                return ToolHistoryRendering(
                    callMarkers: nil, responseMarkers: nil,
                    summary: "auto -> template (probe failed: \(probeFailure ?? "unknown"))")
            }
            let measuredCase =
                callPair != nil && probe.templateDropsCalls && resultPair != nil && probe.toolRendersAsUser
            var facts = [
                probe.templateRendersCalls ? "template renders tool_calls" : "template drops tool_calls",
                probe.toolRendersAsUser ? "role tool renders as user" : "role tool renders differently",
            ]
            facts.append(resultPair != nil ? "<tool_response> is one token" : "no one-token <tool_response>")
            return make(
                mode: mode,
                callMarkers: measuredCase ? callPair : nil,
                responseMarkers: measuredCase ? resultPair : nil,
                reason: facts.joined(separator: "; "))

        case .template:
            return explicit(writesCalls: false, writesResults: false)
        case .markers:
            return explicit(writesCalls: true, writesResults: false)
        case .response:
            return explicit(writesCalls: false, writesResults: true)
        case .markersAndResponse:
            return explicit(writesCalls: true, writesResults: true)
        }
    }

    private static func make(
        mode: ToolHistoryMode, callMarkers: MarkerPair?, responseMarkers: MarkerPair?, reason: String
    ) -> ToolHistoryRendering {
        let resolved = Self.resolvedMode(writesCalls: callMarkers != nil, writesResults: responseMarkers != nil)
        return ToolHistoryRendering(
            callMarkers: callMarkers, responseMarkers: responseMarkers,
            summary: "\(mode.rawValue) -> \(resolved.rawValue) (\(reason))")
    }

    /// What the chat template does with a past call and a tool result, from two renders.
    private struct Probe {
        let templateRendersCalls: Bool
        let toolRendersAsUser: Bool
        let templateWrapsResults: Bool

        var templateDropsCalls: Bool { !templateRendersCalls }

        init(tokenizer: any Tokenizer) throws {
            // A nine-character alphanumeric id: Mistral's template raises on anything else.
            let call = TemplateValues.toolCall(
                id: "callprobe", name: "coreai_probe_fn", arguments: "{\"coreai_probe_arg\": 1}")
            let withTool: [[String: any Sendable]] = [
                ["role": "user", "content": "coreai_probe_user"],
                ["role": "assistant", "content": "", "tool_calls": [call]],
                ["role": "tool", "tool_call_id": "callprobe", "content": "coreai_probe_result"],
            ]
            let withUser: [[String: any Sendable]] =
                Array(withTool.dropLast()) + [["role": "user", "content": "coreai_probe_result"]]
            let rendered = try Self.render(withTool, tokenizer: tokenizer)
            let renderedWithUser = try Self.render(withUser, tokenizer: tokenizer)
            templateRendersCalls = rendered.contains("coreai_probe_fn")
            toolRendersAsUser = rendered == renderedWithUser
            templateWrapsResults = ToolHistoryRendering.responsePairs.contains {
                rendered.contains($0.open) && !renderedWithUser.contains($0.open)
            }
        }

        private static func render(_ messages: [[String: any Sendable]], tokenizer: any Tokenizer) throws -> String {
            let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
            return tokenizer.decode(tokens: tokens)
        }
    }

    // MARK: - Rewriting

    /// The call as the model writes it: `open`, a line with `{"name": ..., "arguments": ...}` in Python's
    /// `json.dumps` spacing, `close`. Nil when `callMarkers` is nil.
    package func callText(name: String, arguments: String) -> String? {
        guard let callMarkers else { return nil }
        let args: String
        if arguments.allSatisfy(\.isWhitespace) {
            args = "{}"
        } else if (try? JSONSerialization.jsonObject(with: Data(arguments.utf8), options: [.fragmentsAllowed])) != nil {
            args = Self.pythonStyleJSON(arguments)
        } else {
            args = Self.jsonString(arguments)
        }
        return callMarkers.open + "\n" + "{\"name\": " + Self.jsonString(name) + ", \"arguments\": " + args
            + "}\n" + callMarkers.close
    }

    /// A JSON string literal for `text`, with `/` left unescaped.
    static func jsonString(_ text: String) -> String {
        // JSONSerialization writes a one-element array; the brackets are the array's, not the string's.
        guard
            let data = try? JSONSerialization.data(withJSONObject: [text], options: [.withoutEscapingSlashes]),
            let encoded = String(data: data, encoding: .utf8), encoded.count >= 2
        else { return "\"\"" }
        return String(encoded.dropFirst().dropLast())
    }

    /// Re-spaces a JSON document as Python's `json.dumps` does (`", "` and `": "`), keeping key order and
    /// the bytes of every string. `{"path":"a.py"}` becomes `{"path": "a.py"}`.
    ///
    /// Walks Unicode scalars, not `Character`s: a `"` followed by a combining mark is one `Character` that is
    /// not equal to `"`, which would lose track of where strings start and end.
    package static func pythonStyleJSON(_ json: String) -> String {
        var out = String.UnicodeScalarView()
        var inString = false
        var escaped = false
        for scalar in json.unicodeScalars {
            if inString {
                out.append(scalar)
                if escaped {
                    escaped = false
                } else if scalar == "\\" {
                    escaped = true
                } else if scalar == "\"" {
                    inString = false
                }
                continue
            }
            switch scalar {
            case "\"":
                inString = true
                out.append(scalar)
            case ",":
                out.append(contentsOf: ", ".unicodeScalars)
            case ":":
                out.append(contentsOf: ": ".unicodeScalars)
            case " ", "\t", "\n", "\r":
                break
            default:
                out.append(scalar)
            }
        }
        return String(out)
    }

    /// Rewrites the template messages the callers built, before the tools injection.
    ///
    /// `calls` maps a message index to that assistant message's raw `(name, arguments)` pairs. With a
    /// `callMarkers`, those messages lose `tool_calls` and get the calls in their content. With a
    /// `responseMarkers`, each role `tool` message is wrapped on its own. Consecutive tool results are NOT
    /// merged into one turn: each keeps its own user-side turn and its own wrap, which is what the A/B measured
    /// (SmolLM3 renders each as a user turn, and that is the prompt the answers came from).
    package func apply(
        _ messages: [[String: any Sendable]], calls: [Int: [(name: String, arguments: String)]]
    ) -> [[String: any Sendable]] {
        guard rewritesAnything else { return messages }
        return messages.enumerated().map { index, message in
            var message = message
            let role = message["role"] as? String
            if role == "assistant", callMarkers != nil, let pairs = calls[index], !pairs.isEmpty {
                let blocks = pairs.compactMap { callText(name: $0.name, arguments: $0.arguments) }
                message["tool_calls"] = nil
                message["content"] = Self.appending(blocks.joined(separator: "\n"), to: message["content"])
            } else if role == "tool", let responseMarkers {
                message["content"] = Self.wrapped(message["content"], in: responseMarkers)
            }
            return message
        }
    }

    /// `text` after `content` on its own line; a new text part when `content` is a parts array.
    private static func appending(_ text: String, to content: (any Sendable)?) -> any Sendable {
        if let parts = contentParts(content) {
            return parts + [["type": "text", "text": text] as [String: any Sendable]]
        }
        let prefix = content as? String ?? ""
        guard !prefix.isEmpty else { return text }
        return prefix.hasSuffix("\n") ? prefix + text : prefix + "\n" + text
    }

    /// `content` between `pair`'s markers, each on its own line; text parts around a parts array.
    private static func wrapped(_ content: (any Sendable)?, in pair: MarkerPair) -> any Sendable {
        if let parts = contentParts(content) {
            let head = ["type": "text", "text": pair.open + "\n"] as [String: any Sendable]
            let tail = ["type": "text", "text": "\n" + pair.close] as [String: any Sendable]
            return [head] + parts + [tail]
        }
        return pair.open + "\n" + (content as? String ?? "") + "\n" + pair.close
    }

    /// A chat template's parts array (`[{"type": ..., "text": ...}]`), however the caller typed it.
    private static func contentParts(_ content: (any Sendable)?) -> [[String: any Sendable]]? {
        if let parts = content as? [[String: any Sendable]] { return parts }
        return nil
    }
}
