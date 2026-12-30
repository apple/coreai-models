// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import Foundation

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
    package init?(argument: String) {
        let parts = argument.lowercased().split(separator: ",", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        if parts.sorted() == ["markers", "response"] {
            self = .markersAndResponse
        } else if parts.count == 1, let mode = ToolHistoryMode(rawValue: parts[0]) {
            self = mode
        } else {
            return nil
        }
    }

    // markers, response and markers,response still parse but stay out of --help: they force one rendering on
    // any model, for measuring campaigns and evals that A/B it against auto and template.
    package static var allValueStrings: [String] {
        [ToolHistoryMode.auto.rawValue, ToolHistoryMode.template.rawValue]
    }

    package static var allValueDescriptions: [String: String] {
        [
            ToolHistoryMode.auto.rawValue:
                "Writes past calls in the model's tool-call markers and wraps tool results in <tool_response> when "
                + "the model writes JSON tool calls between markers, its template drops past tool calls and renders "
                + "tool results as plain user turns, and <tool_response> is one token (SmolLM3, measured with "
                + "reasoning off); no rewrite otherwise. The startup log prints the choice.",
            ToolHistoryMode.template.rawValue:
                "No rewrite: the chat template renders tool_calls and role tool messages as the client sent them.",
        ]
    }
}
