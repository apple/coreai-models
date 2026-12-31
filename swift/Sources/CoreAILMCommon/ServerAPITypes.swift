// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

// MARK: - Chat Completion Request

public struct ChatCompletionRequest: Decodable, Sendable {
    public let model: String?
    public let messages: [ChatMessage]
    public let temperature: Double?
    public let maxTokens: Int?
    public let maxCompletionTokens: Int?
    public let topP: Double?
    public let topK: Int?
    public let seed: UInt64?
    /// Additive penalty scaled by how often a token has already appeared (range [-2, 2]).
    /// Applied as `logit -= frequencyPenalty * count`.
    public let frequencyPenalty: Double?
    /// Additive penalty applied once if a token has appeared at all (range [-2, 2]).
    /// Applied as `logit -= presencePenalty` for any seen token.
    public let presencePenalty: Double?
    /// Per-token logit bias keyed by token-ID string → bias value (range [-100, 100]).
    /// Applied as `logit += bias` before sampling.
    public let logitBias: [String: Double]?
    public let stream: Bool?
    public let stop: [String]?
    public let responseFormat: ResponseFormat?
    public let tools: [ToolDefinition]?
    public let toolChoice: ToolChoice?
    public let parallelToolCalls: Bool?
    public let raw: Bool?
    /// Reasoning-effort control, OpenAI-compatible. Canonical values are none, low, medium, high;
    /// other values pass through to the model's chat template.
    public let reasoningEffort: String?
    /// Return the prompt's token IDs and each choice's generated token IDs (vLLM's field). Off by
    /// default, and then the response has neither and generation records nothing.
    public let returnTokenIds: Bool?
    /// `stream_options.include_usage`: end the stream with a chunk that has no choices and the request's
    /// usage. Nil when the request has no `stream_options`, which is only allowed with `stream: true`.
    public let includeUsage: Bool?
    /// Fields of the request the server accepts and does nothing with, one short line each, sorted:
    /// the fields `support(_:)` marks ignored and the fields this type does not know at all.
    public let warnings: [String]
    /// Why the request asks for something the server cannot give and a client would rely on (more
    /// than one choice, log-probabilities), or nil. The server answers such a request with 400.
    public let unsupported: String?

    enum CodingKeys: String, CodingKey, CaseIterable {
        case model, messages, temperature, stream, stop, tools, raw, seed
        case streamOptions = "stream_options"
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case frequencyPenalty = "frequency_penalty"
        case presencePenalty = "presence_penalty"
        case logitBias = "logit_bias"
        case responseFormat = "response_format"
        case toolChoice = "tool_choice"
        case parallelToolCalls = "parallel_tool_calls"
        case reasoningEffort = "reasoning_effort"
        case returnTokenIds = "return_token_ids"
    }

    enum StreamOptionsKeys: String, CodingKey {
        case includeUsage = "include_usage"
    }

    /// What the server does with a request field.
    enum FieldSupport: Equatable {
        case honoured
        /// Accepted and not used; the reason is reported in the response's `warnings`.
        case ignored(String)
    }

    /// What the server does with each field this type decodes. No `default`, so a new field does
    /// not compile until it has a decision.
    static func support(_ key: CodingKeys) -> FieldSupport {
        switch key {
        case .messages, .temperature, .stream, .streamOptions, .stop, .tools, .toolChoice, .parallelToolCalls, .raw,
            .seed, .maxTokens, .maxCompletionTokens, .topP, .topK, .frequencyPenalty, .presencePenalty, .logitBias,
            .responseFormat, .reasoningEffort, .returnTokenIds:
            return .honoured
        // Not checked: the server serves one model and the response names it; a warning on every
        // request would be noise.
        case .model:
            return .honoured
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        model = try container.decodeIfPresent(String.self, forKey: .model)
        messages = try container.decode([ChatMessage].self, forKey: .messages)
        temperature = try container.decodeIfPresent(Double.self, forKey: .temperature)
        maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens)
        maxCompletionTokens = try container.decodeIfPresent(Int.self, forKey: .maxCompletionTokens)
        topP = try container.decodeIfPresent(Double.self, forKey: .topP)
        topK = try container.decodeIfPresent(Int.self, forKey: .topK)
        seed = try container.decodeIfPresent(UInt64.self, forKey: .seed)
        frequencyPenalty = try container.decodeIfPresent(Double.self, forKey: .frequencyPenalty)
        presencePenalty = try container.decodeIfPresent(Double.self, forKey: .presencePenalty)
        logitBias = try container.decodeIfPresent([String: Double].self, forKey: .logitBias)
        stream = try container.decodeIfPresent(Bool.self, forKey: .stream)
        responseFormat = try container.decodeIfPresent(ResponseFormat.self, forKey: .responseFormat)
        tools = try container.decodeIfPresent([ToolDefinition].self, forKey: .tools)
        toolChoice = try container.decodeIfPresent(ToolChoice.self, forKey: .toolChoice)
        parallelToolCalls = try container.decodeIfPresent(Bool.self, forKey: .parallelToolCalls)
        raw = try container.decodeIfPresent(Bool.self, forKey: .raw)
        reasoningEffort = try container.decodeIfPresent(String.self, forKey: .reasoningEffort)
        returnTokenIds = try container.decodeIfPresent(Bool.self, forKey: .returnTokenIds)
        if container.contains(.streamOptions) {
            let options = try container.nestedContainer(keyedBy: StreamOptionsKeys.self, forKey: .streamOptions)
            includeUsage = try options.decodeIfPresent(Bool.self, forKey: .includeUsage) ?? false
        } else {
            includeUsage = nil
        }

        if let arr = try? container.decode([String].self, forKey: .stop) {
            stop = arr
        } else if let s = try? container.decode(String.self, forKey: .stop) {
            stop = [s]
        } else {
            stop = nil
        }

        let others = try decoder.container(keyedBy: AnyKey.self)
        // The server gives these fields only their default, which it honours without a warning. Any other
        // value, including one of the wrong type, is unsupported.
        func isDefault<T: Decodable & Equatable>(_ name: String, _ value: T) -> Bool {
            let key = AnyKey(stringValue: name)
            guard others.contains(key), (try? others.decodeNil(forKey: key)) != true else { return true }
            return (try? others.decode(T.self, forKey: key)) == value
        }
        if !isDefault("n", 1) {
            unsupported = "n: only one choice is generated"
        } else if !isDefault("logprobs", false) {
            unsupported = "logprobs: chat completions return no log-probabilities"
        } else if !isDefault("top_logprobs", 0) {
            unsupported = "top_logprobs: chat completions return no log-probabilities"
        } else {
            unsupported = nil
        }
        // An explicit null is a field the client did not set.
        let ignored = container.allKeys.compactMap { key -> String? in
            guard (try? container.decodeNil(forKey: key)) != true, case .ignored(let reason) = Self.support(key)
            else { return nil }
            return "\(key.stringValue): \(reason)"
        }
        let unknown = others.allKeys.filter {
            CodingKeys(stringValue: $0.stringValue) == nil && !Self.defaultOnlyFields.contains($0.stringValue)
                && (try? others.decodeNil(forKey: $0)) != true
        }
        .map { "\($0.stringValue): not used, ignored" }
        warnings = (ignored + unknown).sorted()
    }

    /// Fields served only at their default value (`n: 1`, `logprobs: false`, `top_logprobs: 0`); any other value
    /// makes the request ``unsupported``.
    static let defaultOnlyFields: Set<String> = ["n", "logprobs", "top_logprobs"]

    /// Any key of a JSON object, to find the fields `CodingKeys` does not list.
    private struct AnyKey: CodingKey {
        let stringValue: String
        init(stringValue: String) { self.stringValue = stringValue }
        var intValue: Int? { nil }
        init?(intValue: Int) { nil }
    }

    /// Whether any message has an `image_url` content part.
    public var hasImageInput: Bool {
        messages.contains { !$0.content.imageDataURLs.isEmpty }
    }
}

// MARK: - Response Format (Guided Generation)

public struct ResponseFormat: Decodable, Sendable {
    public let type: String
    public let jsonSchema: JSONSchemaSpec?

    enum CodingKeys: String, CodingKey {
        case type
        case jsonSchema = "json_schema"
    }

    public struct JSONSchemaSpec: Decodable, Sendable {
        public let name: String?
        public let schema: JSONValue
        /// The schema as the request wrote it, when the decoder had the request's text
        /// (``JSONSourceText``). It keeps the order of `properties`, which `schema` can't. The
        /// grammar session makes it strict JSON, whatever leniency `JSONDecoder` allowed. A key
        /// repeated inside the schema stays as written, and the grammar compiler keeps its last
        /// value where `schema` keeps the first.
        let schemaText: String?

        enum CodingKeys: String, CodingKey {
            case name, schema
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            name = try container.decodeIfPresent(String.self, forKey: .name)
            schema = try container.decode(JSONValue.self, forKey: .schema)
            schemaText = (decoder.userInfo[JSONSourceText.userInfoKey] as? Data)
                .flatMap { JSONSourceText.text(at: decoder.codingPath + [CodingKeys.schema], in: $0) }
        }
    }

    /// The schema to constrain generation with. A grammar generates an object's properties in the
    /// order its schema lists them, so this is the request's own text where the decoder had it.
    /// Otherwise it is `schema` re-encoded with sorted keys: a fixed order, though not the client's.
    public var extractedSchema: String? {
        switch type {
        case "json_schema":
            guard let spec = jsonSchema else { return nil }
            if let text = spec.schemaText { return text }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            if let data = try? encoder.encode(spec.schema),
                let str = String(data: data, encoding: .utf8)
            {
                return str
            }
            return nil
        case "json_object":
            return "{}"
        default:
            return nil
        }
    }
}

/// Generic JSON value for preserving arbitrary schema objects
public enum JSONValue: Codable, Sendable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: JSONValue])
    case array([JSONValue])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? container.decode(Double.self) {
            self = .number(n)
        } else if let obj = try? container.decode([String: JSONValue].self) {
            self = .object(obj)
        } else if let arr = try? container.decode([JSONValue].self) {
            self = .array(arr)
        } else if container.decodeNil() {
            self = .null
        } else {
            self = .null
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s): try container.encode(s)
        case .number(let n): try container.encode(n)
        case .bool(let b): try container.encode(b)
        case .object(let obj): try container.encode(obj)
        case .array(let arr): try container.encode(arr)
        case .null: try container.encodeNil()
        }
    }

    /// The value as a chat template takes it. Numbers decode as `Double`, which swift-jinja's
    /// `tojson` writes as `1.0`, so a whole number becomes an integer, as clients mostly write it
    /// (`"minimum": 1`); one written `1.0` becomes `1` too, as decoding cannot tell them apart.
    public var templateValue: any Sendable {
        switch self {
        case .string(let s): return s
        case .number(let n):
            if let int = Int(exactly: n) { return int }
            return n
        case .bool(let b): return b
        case .null: return Optional<String>.none as any Sendable
        case .object(let obj): return obj.mapValues(\.templateValue) as [String: any Sendable]
        case .array(let arr): return arr.map(\.templateValue) as [any Sendable]
        }
    }

    public func asJSONObject() -> Any {
        switch self {
        case .string(let s): return s
        case .number(let n): return n
        case .bool(let b): return b
        case .null: return NSNull()
        case .object(let obj): return obj.mapValues { $0.asJSONObject() }
        case .array(let arr): return arr.map { $0.asJSONObject() }
        }
    }
}

// MARK: - Chat Message

public struct ChatMessage: Decodable, Sendable {
    /// The roles a chat request may use; the server refuses any other.
    public static let roles: Set<String> = ["system", "developer", "user", "assistant", "tool"]

    public let role: String
    public let content: MessageContent
    public let toolCalls: [ToolCall]?
    public let toolCallId: String?
    public let name: String?

    enum CodingKeys: String, CodingKey {
        case role, content, name
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
    }

    /// The role a chat template sees, in lower case. `developer` renders as `system` unless
    /// `templateKnowsDeveloper`, for a template that handles `developer` itself.
    public func templateRole(templateKnowsDeveloper: Bool = false) -> String {
        let role = role.lowercased()
        return role == "developer" && !templateKnowsDeveloper ? "system" : role
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        role = try container.decode(String.self, forKey: .role)
        toolCalls = try container.decodeIfPresent([ToolCall].self, forKey: .toolCalls)
        toolCallId = try container.decodeIfPresent(String.self, forKey: .toolCallId)
        name = try container.decodeIfPresent(String.self, forKey: .name)

        if let text = try? container.decode(String.self, forKey: .content) {
            content = .text(text)
        } else if let parts = try? container.decode([ContentPart].self, forKey: .content) {
            content = .parts(parts)
        } else {
            content = .text("")
        }
    }
}

public enum MessageContent: Sendable, Equatable {
    case text(String)
    case parts([ContentPart])

    public var textContent: String {
        switch self {
        case .text(let s): return s
        case .parts(let parts):
            return parts.compactMap { part -> String? in
                switch part {
                case .text(let t): return t
                case .imageURL, .unsupported: return nil
                }
            }.joined(separator: " ")
        }
    }

    public var imageDataURLs: [String] {
        switch self {
        case .text: return []
        case .parts(let parts):
            return parts.compactMap { part -> String? in
                switch part {
                case .imageURL(let url): return url
                case .text, .unsupported: return nil
                }
            }
        }
    }
}

public enum ContentPart: Decodable, Sendable, Equatable {
    case text(String)
    case imageURL(String)
    case unsupported(type: String)

    enum CodingKeys: String, CodingKey {
        case type, text
        case imageURL = "image_url"
    }

    enum ImageURLKeys: String, CodingKey {
        case url
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)

        switch type {
        case "text":
            let text = try container.decode(String.self, forKey: .text)
            self = .text(text)
        case "image_url":
            if let url = try? container.decode(String.self, forKey: .imageURL) {
                self = .imageURL(url)
            } else {
                let imageContainer = try container.nestedContainer(keyedBy: ImageURLKeys.self, forKey: .imageURL)
                self = .imageURL(try imageContainer.decode(String.self, forKey: .url))
            }
        default:
            self = .unsupported(type: type)
        }
    }
}

// MARK: - Chat Completion Response

public struct ChatCompletionResponse: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]
    public let usage: Usage?
    public let systemFingerprint: String?
    /// The prompt's token IDs, for a request with `return_token_ids`; left out otherwise.
    public let promptTokenIds: [Int32]?
    /// The request's ``ChatCompletionRequest/warnings``; left out when there are none.
    public let warnings: [String]?

    public init(
        id: String, object: String = "chat.completion",
        created: Int = Int(Date().timeIntervalSince1970),
        model: String, choices: [Choice], usage: Usage? = nil,
        systemFingerprint: String? = nil, promptTokenIds: [Int32]? = nil, warnings: [String]? = nil
    ) {
        self.id = id
        self.object = object
        self.created = created
        self.model = model
        self.choices = choices
        self.usage = usage
        self.systemFingerprint = systemFingerprint
        self.promptTokenIds = promptTokenIds
        self.warnings = warnings
    }

    enum CodingKeys: String, CodingKey {
        case id, object, created, model, choices, usage, warnings
        case systemFingerprint = "system_fingerprint"
        case promptTokenIds = "prompt_token_ids"
    }

    public struct Choice: Encodable, Sendable {
        public let index: Int
        public let message: ResponseMessage
        public let finishReason: String?
        /// Every token the model generated for this choice, the one that ended it included, so as
        /// many as `usage.completion_tokens`. For a request with `return_token_ids`; left out otherwise.
        public let tokenIds: [Int32]?
        public init(index: Int, message: ResponseMessage, finishReason: String?, tokenIds: [Int32]? = nil) {
            self.index = index
            self.message = message
            self.finishReason = finishReason
            self.tokenIds = tokenIds
        }
        enum CodingKeys: String, CodingKey {
            case index, message
            case finishReason = "finish_reason"
            case tokenIds = "token_ids"
        }
    }

    public struct ResponseMessage: Encodable, Sendable {
        public let role: String
        public let content: String?
        public let reasoningContent: String?
        public let toolCalls: [ToolCall]?
        public init(role: String, content: String?, reasoningContent: String? = nil, toolCalls: [ToolCall]? = nil) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
            self.toolCalls = toolCalls
        }
        enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }
        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(role, forKey: .role)
            try container.encode(content, forKey: .content)
            try container.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
            try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
        }
    }

    public struct Usage: Encodable, Sendable {
        public let promptTokens: Int
        public let completionTokens: Int
        public let totalTokens: Int
        public init(promptTokens: Int, completionTokens: Int, totalTokens: Int) {
            self.promptTokens = promptTokens
            self.completionTokens = completionTokens
            self.totalTokens = totalTokens
        }
        enum CodingKeys: String, CodingKey {
            case promptTokens = "prompt_tokens"
            case completionTokens = "completion_tokens"
            case totalTokens = "total_tokens"
        }
    }
}

// MARK: - Streaming Chunk

public struct ChatCompletionChunk: Encodable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [ChunkChoice]
    public let systemFingerprint: String?
    /// The prompt's token IDs, on the first chunk of a request with `return_token_ids`.
    public let promptTokenIds: [Int32]?
    /// The request's usage, on the last chunk of a stream with `stream_options.include_usage`; left out
    /// otherwise.
    public let usage: ChatCompletionResponse.Usage?
    /// The request's ``ChatCompletionRequest/warnings``, on the first chunk only; left out when there
    /// are none.
    public let warnings: [String]?

    public init(
        id: String, object: String = "chat.completion.chunk",
        created: Int = Int(Date().timeIntervalSince1970),
        model: String, choices: [ChunkChoice],
        systemFingerprint: String? = nil, promptTokenIds: [Int32]? = nil,
        usage: ChatCompletionResponse.Usage? = nil, warnings: [String]? = nil
    ) {
        self.id = id
        self.object = object
        self.created = created
        self.model = model
        self.choices = choices
        self.systemFingerprint = systemFingerprint
        self.promptTokenIds = promptTokenIds
        self.usage = usage
        self.warnings = warnings
    }

    enum CodingKeys: String, CodingKey {
        case id, object, created, model, choices, warnings
        case systemFingerprint = "system_fingerprint"
        case promptTokenIds = "prompt_token_ids"
        case usage
    }

    public struct ChunkChoice: Encodable, Sendable {
        public let index: Int
        public let delta: Delta
        public let finishReason: String?
        /// The tokens generated since the previous chunk, for a request with `return_token_ids`:
        /// joined over the stream, every generated token, the one that ended it included (on the
        /// finish chunk). Left out otherwise.
        public let tokenIds: [Int32]?
        public init(index: Int, delta: Delta, finishReason: String?, tokenIds: [Int32]? = nil) {
            self.index = index
            self.delta = delta
            self.finishReason = finishReason
            self.tokenIds = tokenIds
        }
        enum CodingKeys: String, CodingKey {
            case index, delta
            case finishReason = "finish_reason"
            case tokenIds = "token_ids"
        }
    }

    public struct Delta: Encodable, Sendable {
        public let role: String?
        public let content: String?
        public let reasoningContent: String?
        public let toolCalls: [ToolCallDelta]?
        public init(
            role: String? = nil, content: String? = nil,
            reasoningContent: String? = nil,
            toolCalls: [ToolCallDelta]? = nil
        ) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
            self.toolCalls = toolCalls
        }
        enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }
        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encodeIfPresent(role, forKey: .role)
            try container.encode(content, forKey: .content)
            try container.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
            try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
        }
    }
}

// MARK: - Models List

public struct ModelsResponse: Encodable, Sendable {
    public let object: String
    public let data: [ModelInfo]

    public init(data: [ModelInfo]) {
        self.object = "list"
        self.data = data
    }

    public struct ModelInfo: Encodable, Sendable {
        public let id: String
        public let object: String
        public let created: Int
        public let ownedBy: String
        /// What the model can do, in Ollama's vocabulary: `completion`, plus `vision` when it accepts
        /// image input.
        public let capabilities: [String]

        public init(id: String, created: Int, ownedBy: String, capabilities: [String] = ["completion"]) {
            self.id = id
            self.object = "model"
            self.created = created
            self.ownedBy = ownedBy
            self.capabilities = capabilities
        }

        /// `["completion"]`, plus `"vision"` for a model that accepts image input.
        public static func capabilities(vision: Bool) -> [String] {
            vision ? ["completion", "vision"] : ["completion"]
        }

        enum CodingKeys: String, CodingKey {
            case id, object, created, capabilities
            case ownedBy = "owned_by"
        }
    }
}

// MARK: - Health

public struct HealthResponse: Encodable, Sendable {
    public let status: String
    public let modalities: Modalities

    public init(status: String, modalities: Modalities) {
        self.status = status
        self.modalities = modalities
    }
}

/// Input modalities the served model accepts besides text, in the shape of llama.cpp's `/props`.
public struct Modalities: Codable, Sendable, Equatable {
    /// Whether chat requests can carry `image_url` content parts.
    public let vision: Bool

    public init(vision: Bool) {
        self.vision = vision
    }
}

// MARK: - Error Response

public struct ErrorResponse: Encodable, Sendable {
    public let error: ErrorDetail

    public init(error: ErrorDetail) { self.error = error }

    public struct ErrorDetail: Encodable, Sendable {
        public let message: String
        public let type: String
        public let code: String?

        public init(message: String, type: String, code: String? = nil) {
            self.message = message
            self.type = type
            self.code = code
        }
    }
}

// MARK: - Tool Calling Types

public struct ToolDefinition: Codable, Sendable {
    public let type: String
    public let function: FunctionDefinition

    public init(type: String = "function", function: FunctionDefinition) {
        self.type = type
        self.function = function
    }
}

public struct FunctionDefinition: Codable, Sendable {
    public let name: String
    public let description: String?
    public let parameters: JSONValue?
    public let strict: Bool?

    public init(name: String, description: String? = nil, parameters: JSONValue? = nil, strict: Bool? = nil) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.strict = strict
    }
}

public enum ToolChoice: Sendable, Equatable {
    case auto
    case none
    case required
    case function(name: String)
}

extension ToolChoice: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let str = try? container.decode(String.self) {
            switch str {
            case "auto": self = .auto
            case "none": self = .none
            case "required": self = .required
            default:
                throw DecodingError.dataCorruptedError(
                    in: container,
                    debugDescription:
                        #"tool_choice must be "none", "auto", "required" or {"type": "function", "function": {"name": ...}}, got ""#
                        + str + #"""#)
            }
            return
        }
        let obj = try container.decode(ToolChoiceObjectInput.self)
        // `type` defaults to "function": it is the only kind, and some clients omit it.
        let type = obj.type ?? "function"
        guard type == "function" else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: #"tool_choice type ""# + type
                    + #"" is not supported; use {"type": "function", "function": {"name": ...}}"#)
        }
        guard let function = obj.function else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: #"tool_choice {"type": "function"} needs "function": {"name": ...}"#)
        }
        self = .function(name: function.name)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .auto: try container.encode("auto")
        case .none: try container.encode("none")
        case .required: try container.encode("required")
        case .function(let name):
            try container.encode(ToolChoiceObject(function: ToolChoiceFunctionName(name: name)))
        }
    }

    private struct ToolChoiceObject: Codable {
        let type: String
        let function: ToolChoiceFunctionName
        init(function: ToolChoiceFunctionName) {
            self.type = "function"
            self.function = function
        }
    }

    private struct ToolChoiceFunctionName: Codable {
        let name: String
    }

    private struct ToolChoiceObjectInput: Decodable {
        let type: String?
        let function: ToolChoiceFunctionName?
    }
}

public struct ToolCall: Codable, Sendable {
    public let id: String
    public let type: String
    public let function: ToolCallFunction

    public init(id: String, type: String = "function", function: ToolCallFunction) {
        self.id = id
        self.type = type
        self.function = function
    }
}

public struct ToolCallFunction: Codable, Sendable {
    public let name: String
    public let arguments: String

    public init(name: String, arguments: String) {
        self.name = name
        self.arguments = arguments
    }
}

public struct ToolCallDelta: Encodable, Sendable {
    public let index: Int
    public let id: String?
    public let type: String?
    public let function: ToolCallFunctionDelta?

    public init(index: Int, id: String? = nil, type: String? = nil, function: ToolCallFunctionDelta? = nil) {
        self.index = index
        self.id = id
        self.type = type
        self.function = function
    }
}

public struct ToolCallFunctionDelta: Encodable, Sendable {
    public let name: String?
    public let arguments: String?

    public init(name: String? = nil, arguments: String? = nil) {
        self.name = name
        self.arguments = arguments
    }
}

// MARK: - Stats Response

public struct ServerStatsResponse: Codable, Sendable {
    public let totalRequests: Int
    public let totalPromptTokens: Int
    public let totalGenTokens: Int
    public let avgPrefillTokPerSec: Double
    public let avgDecodeTokPerSec: Double
    public let prefixHitRate: Double
    public let prefixHits: Int
    public let prefixMisses: Int
    public let totalToolCalls: Int
    public let topTools: [ToolCallStat]?

    public init(
        totalRequests: Int, totalPromptTokens: Int, totalGenTokens: Int,
        avgPrefillTokPerSec: Double, avgDecodeTokPerSec: Double,
        prefixHitRate: Double, prefixHits: Int, prefixMisses: Int,
        totalToolCalls: Int = 0, topTools: [ToolCallStat]? = nil
    ) {
        self.totalRequests = totalRequests
        self.totalPromptTokens = totalPromptTokens
        self.totalGenTokens = totalGenTokens
        self.avgPrefillTokPerSec = avgPrefillTokPerSec
        self.avgDecodeTokPerSec = avgDecodeTokPerSec
        self.prefixHitRate = prefixHitRate
        self.prefixHits = prefixHits
        self.prefixMisses = prefixMisses
        self.totalToolCalls = totalToolCalls
        self.topTools = topTools
    }

    enum CodingKeys: String, CodingKey {
        case totalRequests = "total_requests"
        case totalPromptTokens = "total_prompt_tokens"
        case totalGenTokens = "total_gen_tokens"
        case avgPrefillTokPerSec = "avg_prefill_tok_per_sec"
        case avgDecodeTokPerSec = "avg_decode_tok_per_sec"
        case prefixHitRate = "prefix_hit_rate"
        case prefixHits = "prefix_hits"
        case prefixMisses = "prefix_misses"
        case totalToolCalls = "total_tool_calls"
        case topTools = "top_tools"
    }
}

public struct ToolCallStat: Codable, Sendable {
    public let name: String
    public let count: Int

    public init(name: String, count: Int) {
        self.name = name
        self.count = count
    }
}

// MARK: - Ready Response

public struct ReadyResponse: Codable, Sendable {
    public let status: String
    public let model: String
    public let maxContextLength: Int
    public let busy: Bool
    public let cache: CacheStatus
    public let toolCalling: Bool
    /// Input modalities the model accepts besides text.
    public let modalities: Modalities?
    /// Memory the server's sessions were sized for at load, computed from their arrays' shapes and
    /// element sizes. It does not follow the caches as they grow; ``deviceMemory`` does.
    public let estimatedMemory: EstimatedMemory?
    /// Memory measured at the time of the call: what Metal has allocated and what the kernel charges
    /// the process, against what the device recommends, and whether new requests are being refused.
    public let deviceMemory: DeviceMemoryStatus?
    /// Batch scheduler occupancy, present when the server decodes requests in batches.
    public let batching: BatchingStatus?

    public init(
        status: String, model: String, maxContextLength: Int,
        busy: Bool, cache: CacheStatus, toolCalling: Bool, modalities: Modalities? = nil,
        estimatedMemory: EstimatedMemory? = nil, deviceMemory: DeviceMemoryStatus? = nil,
        batching: BatchingStatus? = nil
    ) {
        self.status = status
        self.model = model
        self.maxContextLength = maxContextLength
        self.busy = busy
        self.cache = cache
        self.toolCalling = toolCalling
        self.modalities = modalities
        self.estimatedMemory = estimatedMemory
        self.deviceMemory = deviceMemory
        self.batching = batching
    }

    /// Device memory in megabytes, measured rather than estimated.
    public struct DeviceMemoryStatus: Codable, Sendable, Equatable {
        /// What Metal has allocated on the device: weights, sessions and the framework's scratch.
        public let metalAllocatedMB: Double
        /// What the device recommends this process stay under; zero when it gives no figure.
        public let recommendedMB: Double
        /// What the kernel charges this process, which leaves out clean file-backed pages.
        public let footprintMB: Double
        /// This process's resident memory-mapped file pages, such as the model's weights. Requests are
        /// refused while the footprint and these together reach the recommendation.
        public let mappedMB: Double
        /// Why new requests are being refused with 503 `out_of_memory`, or nil while they are not. It
        /// clears once the process is back under the line. While it is set, `/ready` answers 503 and
        /// `status` is `"refusing"`.
        public let refusing: String?

        public init(
            metalAllocatedMB: Double, recommendedMB: Double, footprintMB: Double, mappedMB: Double, refusing: String?
        ) {
            self.metalAllocatedMB = metalAllocatedMB
            self.recommendedMB = recommendedMB
            self.footprintMB = footprintMB
            self.mappedMB = mappedMB
            self.refusing = refusing
        }

        enum CodingKeys: String, CodingKey {
            case metalAllocatedMB = "metal_allocated_mb"
            case recommendedMB = "recommended_mb"
            case footprintMB = "footprint_mb"
            case mappedMB = "mapped_mb"
            case refusing
        }
    }

    /// Memory held by the server's sessions in megabytes, estimated from their arrays' shapes and
    /// element sizes.
    public struct EstimatedMemory: Codable, Sendable, Equatable {
        /// KV cache and persistent states of the single-request session.
        public let kvCacheMB: Double
        /// KV cache and persistent states of the batch session, for all its rows; nil without batching.
        public let batchKVCacheMB: Double?
        /// Logits buffers of both sessions.
        public let logitsScratchMB: Double

        public init(kvCacheMB: Double, batchKVCacheMB: Double?, logitsScratchMB: Double) {
            self.kvCacheMB = kvCacheMB
            self.batchKVCacheMB = batchKVCacheMB
            self.logitsScratchMB = logitsScratchMB
        }

        enum CodingKeys: String, CodingKey {
            case kvCacheMB = "kv_cache_mb"
            case batchKVCacheMB = "batch_kv_cache_mb"
            case logitsScratchMB = "logits_scratch_mb"
        }
    }

    /// Batch scheduler occupancy.
    public struct BatchingStatus: Codable, Sendable, Equatable {
        /// Requests the scheduler decodes together at most (`--concurrent-requests`).
        public let concurrentRequests: Int
        /// Requests decoding now.
        public let active: Int
        /// Requests waiting for a free row.
        public let queued: Int

        public init(concurrentRequests: Int, active: Int, queued: Int) {
            self.concurrentRequests = concurrentRequests
            self.active = active
            self.queued = queued
        }

        enum CodingKeys: String, CodingKey {
            case concurrentRequests = "concurrent_requests"
            case active, queued
        }
    }

    public struct CacheStatus: Codable, Sendable {
        public let usedTokens: Int
        public let maxTokens: Int
        public let utilization: Double

        public init(usedTokens: Int, maxTokens: Int, utilization: Double) {
            self.usedTokens = usedTokens
            self.maxTokens = maxTokens
            self.utilization = utilization
        }

        enum CodingKeys: String, CodingKey {
            case usedTokens = "used_tokens"
            case maxTokens = "max_tokens"
            case utilization
        }
    }

    enum CodingKeys: String, CodingKey {
        case status, model
        case maxContextLength = "max_context_length"
        case busy, cache
        case toolCalling = "tool_calling"
        case modalities
        case estimatedMemory = "estimated_memory"
        case deviceMemory = "device_memory"
        case batching
    }
}
