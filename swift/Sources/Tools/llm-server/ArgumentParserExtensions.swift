// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels

extension KVCacheStrategy: ExpressibleByArgument {
    public init?(argument: String) {
        if let value = KVCacheStrategy(rawValue: argument) {
            self = value
        } else {
            switch argument.lowercased() {
            case "auto":
                self = .auto
            case "fixed-size", "fixed", "fixed_size":
                self = .fixedSize
            case "growing":
                self = .growing
            case "chunked":
                self = .chunked
            default:
                return nil
            }
        }
    }

    public static var allValueStrings: [String] {
        ["auto", "fixed-size", "growing", "chunked"]
    }

    public static var defaultCompletionKind: CompletionKind {
        .list(allValueStrings)
    }
}

extension PrefillGraphPolicy: ExpressibleByArgument {}

extension ToolHistoryMode: ExpressibleByArgument {
    /// A mode name, or `markers` and `response` joined by a comma in either order.
    public init?(argument: String) {
        let parts = argument.lowercased().split(separator: ",").map { String($0.filter { !$0.isWhitespace }) }
        if parts.sorted() == ["markers", "response"] {
            self = .markersAndResponse
        } else if parts.count == 1, let mode = ToolHistoryMode(rawValue: parts[0]) {
            self = mode
        } else {
            return nil
        }
    }

    public static var allValueDescriptions: [String: String] {
        [
            ToolHistoryMode.auto.rawValue:
                "markers,response for templates that drop past tool calls and have a one-token "
                + "<tool_response> (SmolLM3); template for every other model. The startup log prints the choice.",
            ToolHistoryMode.template.rawValue:
                "No rewrite: the chat template renders tool_calls and role tool messages as the client sent them.",
            ToolHistoryMode.markers.rawValue:
                "Write each past tool call into the assistant text between the model's tool-call markers "
                + "(e.g. <tool_call>...</tool_call>), as the model wrote it. JSON tool-call dialects only.",
            ToolHistoryMode.response.rawValue:
                "Wrap each tool result in <tool_response>...</tool_response> so it is not read as a user turn.",
            ToolHistoryMode.markersAndResponse.rawValue: "Both markers and response.",
        ]
    }
}
