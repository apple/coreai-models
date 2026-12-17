// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// What the server does with a chat request's tools, from `tools`, `tool_choice` and
/// `parallel_tool_calls`. Tools are rendered into the prompt in every mode.
public enum ToolCallMode: Sendable, Equatable {
    /// The request has no tools (absent or empty): nothing to parse.
    case noTools
    /// `tool_choice` "none": no tool calls are parsed, and the model's open marker is banned.
    case disabled
    /// `tool_choice` "auto" or absent: tool calls are parsed from the reply; with `parallel` false,
    /// only the first is kept.
    case auto(parallel: Bool)
    /// `tool_choice` "required" or a named function: the reply is constrained to `schema`, a JSON
    /// tool call (`{"name", "arguments"}`) or an array of them.
    case forced(schema: String)

    /// Whether tool calls are parsed out of the reply with the model's markers.
    public var parsesToolCalls: Bool {
        switch self {
        case .auto: true
        case .noTools, .disabled, .forced: false
        }
    }

    /// Whether the model's tool-call open marker is banned from sampling.
    public var suppressesToolCallMarker: Bool {
        switch self {
        case .disabled: true
        case .noTools, .auto, .forced: false
        }
    }

    /// Whether more than one parsed tool call is kept.
    public var allowsParallelCalls: Bool {
        switch self {
        case .auto(let parallel): parallel
        case .noTools, .disabled, .forced: true
        }
    }

    /// The JSON schema a forced tool call constrains the reply to; nil otherwise.
    public var forcedSchema: String? {
        switch self {
        case .forced(let schema): schema
        case .noTools, .disabled, .auto: nil
        }
    }
}

extension ChatCompletionRequest {
    /// The request's tool-call mode. Throws `ServerError.badRequest` for a `tool_choice` the request
    /// cannot have: "required" or a named function without tools, a function that is not in `tools`, a
    /// forced call with `raw` or image input, or a forced call whose tool parameters are not an object schema.
    public func toolCallMode() throws -> ToolCallMode {
        let tools = self.tools ?? []
        switch toolChoice ?? .auto {
        case .auto:
            return tools.isEmpty ? .noTools : .auto(parallel: parallelToolCalls ?? true)
        case .none:
            return tools.isEmpty ? .noTools : .disabled
        case .required:
            guard !tools.isEmpty else {
                throw ServerError.badRequest(#"tool_choice "required" needs at least one tool in tools"#)
            }
            try requireForcedToolChoiceAllowed(#"tool_choice "required""#)
            let calls = try tools.enumerated().map { try ToolCallSchema.call(for: $1.function, index: $0) }
            let schemas = calls.map(\.schema)
            let one = schemas.count == 1 ? schemas[0] : #"{"anyOf":["# + schemas.joined(separator: ",") + "]}"
            let schema = parallelToolCalls ?? true ? #"{"type":"array","items":"# + one + #","minItems":1}"# : one
            let defs = calls.reduce(into: [String: Any]()) { all, call in all.merge(call.defs) { first, _ in first } }
            return .forced(schema: try ToolCallSchema.withDefs(schema, defs))
        case .function(let name):
            guard let index = tools.firstIndex(where: { $0.function.name == name }) else {
                if tools.isEmpty {
                    throw ServerError.badRequest(
                        #"tool_choice names function ""# + name + #"" but the request has no tools"#)
                }
                let names = tools.map(\.function.name).joined(separator: ", ")
                throw ServerError.badRequest(
                    #"tool_choice names function ""# + name + #"", which is not in tools ("# + names + ")")
            }
            try requireForcedToolChoiceAllowed(#"tool_choice function ""# + name + #"""#)
            let call = try ToolCallSchema.call(for: tools[index].function, index: index)
            return .forced(schema: try ToolCallSchema.withDefs(call.schema, call.defs))
        }
    }

    /// A forced call cannot be raw or read images. A `response_format` is allowed, as OpenAI allows it: it
    /// shapes the final text, and a forced turn's reply is the call, so the call's schema takes precedence.
    private func requireForcedToolChoiceAllowed(_ what: String) throws {
        if raw == true { throw ServerError.badRequest("\(what) cannot be combined with raw") }
        if hasImageInput { throw ServerError.badRequest("\(what) is not supported with image input") }
    }
}

/// JSON schemas for forced tool calls.
enum ToolCallSchema {
    /// The schema of one call, `{"name": <the function's name>, "arguments": <its parameters>}`, with `name`
    /// first so the model writes it first.
    ///
    /// The parameters' own `$defs` and `definitions` come back separately, to go at the root of the final
    /// schema: a `$ref` is a JSON pointer from the root, and the parameters are no longer the root. `index`
    /// keeps the names of different tools apart. Throws `ServerError.badRequest` when `parameters` is not an
    /// object schema.
    static func call(for function: FunctionDefinition, index: Int) throws -> (schema: String, defs: [String: Any]) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let name = String(decoding: try encoder.encode(function.name), as: UTF8.self)
        var defs: [String: Any] = [:]
        let arguments: String
        switch function.parameters {
        case nil, .null?:
            arguments = #"{"type":"object"}"#
        case .object(let members)? where members.isEmpty:
            arguments = #"{"type":"object"}"#
        case .object(let members)?:
            // A call's `arguments` is a JSON object, so any other schema type would let the model write
            // arguments that the call cannot carry.
            if let type = members["type"] {
                guard case .string("object") = type else {
                    throw ServerError.badRequest(
                        #"tools: the parameters of function ""# + function.name + #"" must be an object schema"#)
                }
            }
            let hoisted = hoistDefinitions(members.mapValues { $0.asJSONObject() }, prefix: "tool\(index)")
            defs = hoisted.defs
            let data = try JSONSerialization.data(
                withJSONObject: hoisted.schema, options: [.sortedKeys, .withoutEscapingSlashes])
            arguments = String(decoding: data, as: UTF8.self)
        case .string?, .number?, .bool?, .array?:
            throw ServerError.badRequest(
                #"tools: the parameters of function ""# + function.name + #"" are not a JSON object"#)
        }
        let schema =
            #"{"type":"object","properties":{"name":{"const":"# + name + #"},"arguments":"# + arguments
            + #"},"required":["name","arguments"],"additionalProperties":false}"#
        return (schema, defs)
    }

    /// `schema` (a JSON object) with `defs` added as its root `$defs`, or `schema` unchanged when there are
    /// no definitions.
    static func withDefs(_ schema: String, _ defs: [String: Any]) throws -> String {
        guard !defs.isEmpty, schema.hasSuffix("}") else { return schema }
        let data = try JSONSerialization.data(withJSONObject: defs, options: [.sortedKeys, .withoutEscapingSlashes])
        return schema.dropLast() + #","$defs":"# + String(decoding: data, as: UTF8.self) + "}"
    }

    /// Moves `$defs` and `definitions` out of `parameters` and points every local `$ref` at the moved copy.
    ///
    /// The moved definitions are named `<prefix>_<name>` (from `$defs`) and `<prefix>-<name>` (from
    /// `definitions`). A `$ref` to the parameters themselves (`#` or `#/...`) points at a copy of them named
    /// `<prefix>`. The three forms cannot collide.
    private static func hoistDefinitions(_ parameters: [String: Any], prefix: String) -> (
        schema: [String: Any], defs: [String: Any]
    ) {
        var schema = parameters
        var defs: [String: Any] = [:]
        for (key, separator) in [("$defs", "_"), ("definitions", "-")] {
            for (name, value) in schema.removeValue(forKey: key) as? [String: Any] ?? [:] {
                defs[prefix + separator + name] = value
            }
        }
        var refersToRoot = false
        func ref(_ ref: String) -> String {
            for (key, separator) in [("#/$defs/", "_"), ("#/definitions/", "-")] where ref.hasPrefix(key) {
                return "#/$defs/" + prefix + separator + ref.dropFirst(key.count)
            }
            guard ref == "#" || ref.hasPrefix("#/") else { return ref }
            refersToRoot = true
            return "#/$defs/" + prefix + ref.dropFirst(1)
        }
        func rewrite(_ value: Any) -> Any {
            if let object = value as? [String: Any] {
                return object.reduce(into: [String: Any]()) { result, member in
                    if member.key == "$ref", let target = member.value as? String {
                        result[member.key] = ref(target)
                    } else {
                        result[member.key] = rewrite(member.value)
                    }
                }
            }
            if let array = value as? [Any] { return array.map(rewrite) }
            return value
        }
        schema = rewrite(schema) as? [String: Any] ?? schema
        defs = defs.mapValues(rewrite)
        if refersToRoot { defs[prefix] = schema }
        return (schema, defs)
    }
}
