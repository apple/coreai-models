// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// Thrown when server flags request contradictory reasoning defaults.
public enum ReasoningEffortError: Error, CustomStringConvertible {
    /// `--no-thinking` was combined with a non-`none` `--default-reasoning-effort`.
    case contradiction(default: String)

    public var description: String {
        switch self {
        case .contradiction(let value):
            return "--no-thinking conflicts with --default-reasoning-effort \(value); --no-thinking means none"
        }
    }
}

/// Resolves a reasoning-effort value into chat-template keyword arguments, which are then passed to
/// `applyChatTemplate(additionalContext:)`.
///
/// Reasoning models expose their thinking budget through different chat-template variables (for
/// example `reasoning_effort` or a boolean `enable_thinking`). Binding the canonical value to each
/// known variable lets one request field drive them all: a chat template reads only the variables
/// it references, so setting the others alongside is safe.
public enum ReasoningEffort {
    /// Canonical value that requests no reasoning.
    public static let none = "none"

    /// Maps a canonical effort value to chat-template keyword arguments.
    ///
    /// - `nil` or empty returns an empty dictionary, so the template keeps its own default.
    /// - `"none"` sets `enable_thinking` to `false` for templates that support disabling reasoning.
    /// - any level (for example `low`, `medium`, `high`) binds the level to `reasoning_effort` and
    ///   sets `enable_thinking` to `true`.
    public static func templateContext(_ effort: String?) -> [String: any Sendable] {
        templateJSONContext(effort).mapValues(\.templateValue)
    }

    /// Template context keys populated by the tokenizer that `chat_template_kwargs` must not override.
    private static let reservedTemplateKeys = ["messages", "tools", "add_generation_prompt"]

    /// Validates `chatTemplateKwargs` and checks for conflicts with an explicit `reasoningEffort`.
    ///
    /// Throws `ServerError.badRequest` when `chatTemplateKwargs` uses a reserved key (`messages`,
    /// `tools`, `add_generation_prompt`), contains a `null` value (top-level or nested), or specifies
    /// the same reasoning template variable as `reasoningEffort` with a different value.
    public static func validateTemplateKwargs(
        reasoningEffort: String?,
        chatTemplateKwargs: [String: JSONValue]?
    ) throws {
        guard let kwargs = chatTemplateKwargs, !kwargs.isEmpty else { return }
        for key in reservedTemplateKeys {
            if kwargs[key] != nil {
                throw ServerError.badRequest(
                    "chat_template_kwargs cannot override reserved key '\(key)'"
                )
            }
        }
        for key in kwargs.keys.sorted() {
            if let value = kwargs[key], containsNull(value) {
                throw ServerError.badRequest(
                    "chat_template_kwargs value for '\(key)' cannot be null"
                )
            }
        }
        guard let trimmed = reasoningEffort?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return
        }
        for (key, effortValue) in templateJSONContext(trimmed) {
            if let kwargValue = kwargs[key], kwargValue != effortValue {
                throw ServerError.badRequest(
                    "conflicting values for '\(key)' in reasoning_effort (\(trimmed)) and chat_template_kwargs"
                )
            }
        }
        // `"none"` omits `reasoning_effort` from `templateContext` so templates that reject `"none"`
        // don't fail, but an explicit non-`"none"` `reasoning_effort` inside `chat_template_kwargs`
        // still conflicts with top-level `reasoning_effort: "none"`.
        if trimmed.lowercased() == none, let kwargEffort = kwargs["reasoning_effort"] {
            guard case .string(let value) = kwargEffort,
                value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == none
            else {
                throw ServerError.badRequest(
                    "conflicting values for 'reasoning_effort' in reasoning_effort (\(trimmed)) "
                        + "and chat_template_kwargs"
                )
            }
        }
    }

    /// Merges `reasoningEffort` and `chatTemplateKwargs` into the chat template's `additionalContext`.
    ///
    /// Throws `ServerError.badRequest` when `chatTemplateKwargs` fails validation or conflicts with
    /// `reasoningEffort`.
    public static func mergedTemplateContext(
        reasoningEffort: String?,
        chatTemplateKwargs: [String: JSONValue]?
    ) throws -> [String: any Sendable] {
        try validateTemplateKwargs(reasoningEffort: reasoningEffort, chatTemplateKwargs: chatTemplateKwargs)
        var context = chatTemplateKwargs ?? [:]
        for (key, value) in templateJSONContext(reasoningEffort) {
            context[key] = value
        }
        return context.mapValues(\.templateValue)
    }

    private static func containsNull(_ value: JSONValue) -> Bool {
        switch value {
        case .null:
            return true
        case .string, .number, .bool:
            return false
        case .array(let items):
            return items.contains(where: containsNull)
        case .object(let members):
            return members.values.contains(where: containsNull)
        }
    }

    /// Resolves the effort for a request: the per-request value takes precedence, then the server
    /// default, then `nil` (leaving the template default in place).
    public static func resolve(request: String?, default defaultEffort: String?) -> String? {
        request ?? defaultEffort
    }

    /// Resolves the effort for a request that may carry `chat_template_kwargs`.
    ///
    /// When `request` is omitted and `chat_template_kwargs` sets `enable_thinking` or `reasoning_effort`,
    /// the server default is skipped so `chat_template_kwargs` controls thinking without mixing in
    /// contradictory default keys.
    public static func resolve(
        request: String?,
        default defaultEffort: String?,
        chatTemplateKwargs: [String: JSONValue]?
    ) -> String? {
        if let request { return request }
        if chatTemplateKwargs?["enable_thinking"] != nil || chatTemplateKwargs?["reasoning_effort"] != nil {
            return nil
        }
        return defaultEffort
    }

    private static func templateJSONContext(_ effort: String?) -> [String: JSONValue] {
        guard let value = effort?.trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty else {
            return [:]
        }
        if value.lowercased() == none {
            return ["enable_thinking": .bool(false)]
        }
        return [
            "reasoning_effort": .string(value),
            "enable_thinking": .bool(true),
        ]
    }

    /// Whether a resolved effort disables model thinking (canonical `none`), which the template
    /// sees as `enable_thinking:false`.
    public static func disablesThinking(_ effort: String?) -> Bool {
        effort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == none
    }

    /// Folds the `--no-thinking` alias into the server's `--default-reasoning-effort`. `--no-thinking`
    /// means `none`; combining it with a non-`none` default is a contradiction.
    public static func resolveDefault(defaultReasoningEffort: String?, noThinking: Bool) throws -> String? {
        guard noThinking else { return defaultReasoningEffort }
        if let value = defaultReasoningEffort, !disablesThinking(value) {
            throw ReasoningEffortError.contradiction(default: value)
        }
        return none
    }
}
