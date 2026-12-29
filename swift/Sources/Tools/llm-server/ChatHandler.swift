// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import CoreAIShared
import CoreGraphics
import Foundation
import HTTPTypes
import Hummingbird
import Jinja
import NIOCore
import NIOFoundationCompat
import Tokenizers

func startServer(state: ServerState, port: Int) async throws {
    let router = Router()

    router.get("/health") { _, _ in
        let data = try JSONEncoder().encode(HealthResponse(status: "ok", modalities: state.modalities))
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    router.get("/v1/models") { _, _ in
        let response = ModelsResponse(
            data: [
                ModelsResponse.ModelInfo(
                    id: state.config.modelName,
                    created: Int(Date().timeIntervalSince1970),
                    ownedBy: "coreai",
                    capabilities: ModelsResponse.ModelInfo.capabilities(vision: state.modalities.vision)
                )
            ]
        )
        let data = try JSONEncoder().encode(response)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    router.post("/v1/chat/completions") { request, _ in
        let sessionID =
            HTTPField.Name("X-Session-ID").flatMap { request.headers[$0] } ?? "default"
        return try await handleChatCompletionsRoute(request: request, state: state, sessionID: sessionID)
    }

    router.post("/v1") { request, _ in
        try await handleAutoRoute(request: request, state: state)
    }

    router.post("/v1/completions") { request, _ in
        try await handleCompletionsRoute(request: request, state: state)
    }

    router.get("/ready") { _, _ in
        let ready = state.readySnapshot()
        let data = try JSONEncoder().encode(ready)
        // 503 while refusing for memory, so a load balancer or supervisor stops routing here.
        return Response(
            status: ready.deviceMemory?.refusing == nil ? .ok : .serviceUnavailable,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    router.get("/v1/stats") { _, _ in
        let stats = state.statsSnapshot()
        let data = try JSONEncoder().encode(stats)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    let app = Application(
        router: router,
        configuration: .init(
            address: .hostname("127.0.0.1", port: port)
        ))

    // Process lifecycle is left to the supervising process. TODO: any in-process
    // idle-exit must first drain in-flight engine work (no drain hook today).
    try await app.run()
}

// MARK: - Auto-detect Route (lm-eval posts to base_url directly)

private func handleAutoRoute(request: Request, state: ServerState) async throws -> Response {
    let body = try await request.body.collect(upTo: 10 * 1024 * 1024)
    let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any]

    if json?["prompt"] != nil {
        return try await handleCompletionsFromBody(body: body, state: state)
    } else {
        return try await handleChatCompletionsFromBody(body: body, state: state)
    }
}

func handleChatCompletionsFromBody(body: ByteBuffer, state: ServerState, sessionID: String? = nil) async throws
    -> Response
{
    let chatRequest: ChatCompletionRequest
    do {
        // The body's own text goes with it, so a schema keeps its property order.
        chatRequest = try ChatCompletionRequest(json: Data(buffer: body))
    } catch {
        let err = ErrorResponse(error: .init(message: "\(error)", type: "invalid_request_error", code: nil))
        let data = try JSONEncoder().encode(err)
        return Response(
            status: .badRequest, headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data)))
    }
    return try await handleChatCompletion(chatRequest, state: state, sessionID: sessionID)
}

/// The response to a decoded chat request. Internal, not private, so tests can send a request through
/// the route's queueing.
func handleChatCompletion(_ chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil)
    async throws -> Response
{
    // Checks that need no engine run before the request waits for a slot, so they answer 400, not 429.
    let outputSchema: String?
    do {
        try checkMessageRoles(chatRequest)
        try checkContentParts(chatRequest)
        try ReasoningEffort.validateTemplateKwargs(
            reasoningEffort: chatRequest.reasoningEffort, chatTemplateKwargs: chatRequest.chatTemplateKwargs)
        outputSchema = replySchema(chatRequest, toolCallMode: try chatRequest.toolCallMode())
    } catch let error as ServerError {
        return try badRequestResponse(error.localizedDescription)
    }
    let lane = BatchServingRouter.lane(hasResponseSchema: outputSchema != nil, hasImages: chatRequest.hasImageInput)
    let access: RequestAccess
    do {
        access = try await state.acquireAccess(lane: lane)
    } catch let refusal as MemoryRefusal {
        return try outOfMemoryResponse(refusal.reason)
    } catch let error as ServerError {
        let err = ErrorResponse(
            error: .init(
                message: error.localizedDescription, type: "server_error", code: "queue_full"))
        let data = try JSONEncoder().encode(err)
        return Response(
            status: .tooManyRequests, headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data)))
    }
    // Queue time does not count: the limit bounds how long one request holds the engine.
    let deadline = state.config.requestTimeout.map { SuspendingClock().now + $0 }

    do {
        let shouldStream = chatRequest.stream ?? false
        if shouldStream {
            // Ownership of the access passes to the streaming body closure.
            return try await handleStreamingRequest(
                chatRequest: chatRequest, state: state, sessionID: sessionID, access: access, deadline: deadline)
        } else if state.config.padsSlowReplies {
            // The generation releases the access when it ends.
            return try await handlePaddedNonStreamingRequest(
                chatRequest: chatRequest, state: state, sessionID: sessionID, access: access, deadline: deadline)
        } else {
            let response = try await handleNonStreamingRequest(
                chatRequest: chatRequest, state: state, sessionID: sessionID, deadline: deadline)
            access.release()
            return response
        }
    } catch {
        access.release()
        return try chatErrorResponse(error)
    }
}

/// The response for a chat request that failed after its access was granted: 429 for a full batch
/// scheduler (`queueFull`, thrown on submit by both paths), 400 for a request the server or engine
/// refuses, 500 for anything else. See `chatErrorStatus`.
func chatErrorResponse(_ error: any Error) throws -> Response {
    let mapped = badRequestIfRefused(error)
    let data = try JSONEncoder().encode(chatErrorBody(mapped))
    return Response(
        status: chatErrorStatus(mapped), headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data)))
}

/// The body of `chatErrorResponse` for an already mapped `error`: a server error's `code`, and its
/// description as the message.
func chatErrorBody(_ error: any Error) -> ErrorResponse {
    if let error = error as? InferenceRuntimeError, error.isQueueFull {
        return ErrorResponse(
            error: .init(message: error.localizedDescription, type: "server_error", code: "queue_full"))
    }
    if let error = error as? ServerError {
        return ErrorResponse(
            error: .init(message: error.localizedDescription, type: "invalid_request_error", code: error.code))
    }
    return ErrorResponse(error: .init(message: errorMessage(error), type: "server_error", code: nil))
}

/// The HTTP status of a chat request that failed with `error` after its access was granted. An engine's
/// refusal is mapped first (see `badRequestIfRefused`), so it is a 400 wherever it is thrown: on the
/// decode start, or in the preflight (a zero-size client image).
func chatErrorStatus(_ error: any Error) -> HTTPResponse.Status {
    let error = badRequestIfRefused(error)
    if let error = error as? InferenceRuntimeError, error.isQueueFull { return .tooManyRequests }
    if let error = error as? ServerError, error.isBadRequest { return .badRequest }
    return .internalServerError
}

// MARK: - Route Handler

private func handleChatCompletionsRoute(request: Request, state: ServerState, sessionID: String? = nil) async throws
    -> Response
{
    let body = try await request.body.collect(upTo: 10 * 1024 * 1024)
    return try await handleChatCompletionsFromBody(body: body, state: state, sessionID: sessionID)
}

// MARK: - Non-Streaming

/// Instrumented outcome of a non-streaming chat generation.
struct ChatCompletionOutcome {
    let response: ChatCompletionResponse
    let prefixReuseTokens: Int
    let ttftSeconds: Double
    let totalSeconds: Double
    let genTokenCount: Int
    let promptTokenCount: Int
}

/// The full non-streaming chat generation core, shared by the HTTP handler and `--replay`.
/// Returns the assembled response plus per-request instrumentation.
func runChatCompletion(
    chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil,
    deadline: SuspendingClock.Instant? = nil
) async throws -> ChatCompletionOutcome {
    let prepared = try await prepareStreaming(
        chatRequest: chatRequest, state: state, sessionID: sessionID, streaming: false)
    let requestID = prepared.requestID
    let requestMaxTokens = prepared.requestMaxTokens
    let promptTokens = prepared.promptTokensInt32
    let prefixReused = prepared.prefixReuseTokens
    let created = Int(Date().timeIntervalSince1970)
    let started = try await startStreamingDecode(prepared: prepared, chatRequest: chatRequest, state: state)
    let t0 = started.start
    let stream = started.tokens

    var genTokenCount = 0
    var parts: [String] = []
    var promptSeconds: Double = 0
    var timedOut = false
    for try await result in stream {
        if genTokenCount == 0 {
            let ttft = SuspendingClock().now - t0
            promptSeconds = Double(ttft.components.seconds) + Double(ttft.components.attoseconds) / 1e18
        }
        parts.append(result.text)
        genTokenCount += 1
        // Leaving the loop drops the decode iterator, which ends generation between tokens (as a stop
        // sequence does).
        if let deadline, SuspendingClock().now >= deadline {
            timedOut = true
            break
        }
    }
    genTokenCount = reportedTokenCount(of: stream, results: genTokenCount)
    let generatedIds = try generatedTokenIds(
        of: stream, from: 0, requested: prepared.decoderOptions.recordTokenIds)
    let text = parts.joined()

    let elapsed = SuspendingClock().now - t0
    let totalSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
    let genSeconds = totalSeconds - promptSeconds

    // An early exit reports no stop reason, so it would otherwise read as `stop`.
    let reply = chatReply(
        text: text,
        finishReason: try timedOut
            ? "length" : reportedFinishReason(of: stream, generated: genTokenCount, maxTokens: requestMaxTokens),
        raw: chatRequest.raw == true, toolCallMode: prepared.toolCallMode,
        hasOutputSchema: prepared.outputSchema != nil, thinkingFormat: state.thinkingFormat,
        promptOpensReasoning: prepared.promptOpensReasoning,
        exitMarker: state.reasoningExitMarker(in: prepared.toolCallMode),
        toolCallParser: state.makeToolCallParser(in: prepared.toolCallMode))
    if let calls = reply.toolCalls { state.recordToolCalls(calls.map(\.function.name)) }

    let prefillTps = promptSeconds > 0 ? Double(promptTokens.count) / promptSeconds : 0
    let genTps = genSeconds > 0 ? Double(genTokenCount) / genSeconds : 0
    var logLine =
        "\(ts()) [\(requestID)] \(promptTokens.count)t prefill \(String(format: "%.1f", prefillTps)) t/s, \(genTokenCount)t gen \(String(format: "%.1f", genTps)) t/s (\(String(format: "%.2f", totalSeconds))s)"
    if let calls = reply.toolCalls {
        logLine += " → \(calls.count) tool call(s)"
        if CLILogger.level > 0 {
            logLine += ": \(calls.map(\.function.name).joined(separator: ", "))"
        }
    }
    if reply.unparsedToolCallBlocks > 0 {
        logLine += " [\(reply.unparsedToolCallBlocks) unread tool-call block(s), sent as content]"
    }
    if reply.droppedToolCalls > 0 {
        logLine += " [\(reply.droppedToolCalls) tool call(s) in a block dropped]"
    }
    if timedOut { logLine += " [timeout]" }
    logSummary(logLine)
    state.stats.record(
        promptTokens: promptTokens.count, genTokens: genTokenCount, promptSeconds: promptSeconds,
        genSeconds: genSeconds, totalSeconds: totalSeconds, toolCalls: reply.toolCalls?.count ?? 0)
    state.recordPromptTokens(promptTokens)
    state.recordImageEmbeddings(prepared.images?.byKey ?? [:], sessionID: sessionID)

    let response = ChatCompletionResponse(
        id: requestID,
        object: "chat.completion",
        created: created,
        model: state.config.modelName,
        choices: [
            .init(
                index: 0,
                message: .init(
                    role: "assistant", content: reply.content,
                    reasoningContent: reply.reasoningContent,
                    toolCalls: reply.toolCalls
                ),
                finishReason: reply.finishReason,
                tokenIds: generatedIds
            )
        ],
        usage: ChatCompletionResponse.Usage(
            promptTokens: promptTokens.count,
            completionTokens: genTokenCount,
            totalTokens: promptTokens.count + genTokenCount
        ),
        systemFingerprint: state.systemFingerprint,
        promptTokenIds: prepared.decoderOptions.recordTokenIds ? promptTokens : nil
    )

    return ChatCompletionOutcome(
        response: response,
        prefixReuseTokens: prefixReused,
        ttftSeconds: promptSeconds,
        totalSeconds: totalSeconds,
        genTokenCount: genTokenCount,
        promptTokenCount: promptTokens.count
    )
}

/// The assistant message of a finished chat generation.
struct ChatReply {
    var content: String?
    var reasoningContent: String?
    var toolCalls: [ToolCall]?
    var finishReason: String
    /// Tool-call blocks the parser could not read; they are in `content`, not in `toolCalls`.
    var unparsedToolCallBlocks = 0
    /// Calls dropped from a block the parser did read; they are in neither `content` nor `toolCalls`.
    var droppedToolCalls = 0
}

/// Splits `text` into content, reasoning and tool calls as `raw` and `toolCallMode` say, and makes
/// `finishReason` `tool_calls` when there are calls and it was not `length`.
func chatReply(
    text: String, finishReason: String, raw: Bool, toolCallMode: ToolCallMode, hasOutputSchema: Bool = false,
    thinkingFormat: ThinkTagParser.Format, promptOpensReasoning: Bool,
    exitMarker: ThinkTagParser.ExitMarker? = nil, toolCallParser: ToolCallParser?
) -> ChatReply {
    if raw { return ChatReply(content: text, reasoningContent: nil, toolCalls: nil, finishReason: finishReason) }
    switch toolCallMode {
    case .forced:
        let calls = forcedToolCalls(in: text)
        guard !calls.isEmpty else {
            return ChatReply(content: text, reasoningContent: nil, toolCalls: nil, finishReason: finishReason)
        }
        return ChatReply(
            content: nil, reasoningContent: nil, toolCalls: calls,
            finishReason: finishReason == "length" ? "length" : "tool_calls")
    case .noTools, .disabled, .auto:
        // A reply constrained to response_format's schema is that JSON, with nothing to split out of it.
        if hasOutputSchema {
            return ChatReply(content: text, reasoningContent: nil, toolCalls: nil, finishReason: finishReason)
        }
    }

    // Separate reasoning from text using the streaming parser on the full output
    var thinkParser = ThinkTagParser(
        format: thinkingFormat, startsInReasoning: promptOpensReasoning, exitMarker: exitMarker)
    let thinkEvents = thinkParser.consume(text) + thinkParser.flush()
    var textParts: [String] = []
    var reasoningParts: [String] = []
    for event in thinkEvents {
        switch event {
        case .text(let t):
            textParts.append(t)
        case .reasoning(let r):
            reasoningParts.append(r)
        }
    }
    let cleaned = textParts.joined()
    var reply = ChatReply(
        content: cleaned, reasoningContent: reasoningParts.isEmpty ? nil : reasoningParts.joined(),
        toolCalls: nil, finishReason: finishReason)

    if var parser = toolCallParser {
        let events = parser.consume(cleaned) + parser.flush()
        var textParts: [String] = []
        var toolCalls: [ToolCall] = []
        for event in events {
            switch event {
            case .text(let t):
                textParts.append(t)
            case .toolCall(let id, let name, let argsJSON):
                toolCalls.append(ToolCall(id: id, function: .init(name: name, arguments: argsJSON)))
            }
        }
        if !toolCallMode.allowsParallelCalls, toolCalls.count > 1 {
            CLILogger.log(
                "parallel_tool_calls false: dropped \(toolCalls.dropFirst().map(\.function.name).joined(separator: ", "))",
                component: "Server")
            toolCalls = [toolCalls[0]]
        }
        if !toolCalls.isEmpty {
            reply.toolCalls = toolCalls
            if finishReason != "length" {
                reply.finishReason = "tool_calls"
            }
            let remaining = textParts.joined().trimmingCharacters(in: .whitespacesAndNewlines)
            reply.content = remaining.isEmpty ? nil : remaining
        }
        reply.unparsedToolCallBlocks = parser.unparsedBlockCount
        reply.droppedToolCalls = parser.droppedCallCount
    }
    return reply
}

/// The tool calls a forced `tool_choice` reply holds, or none when it is not complete JSON.
func forcedToolCalls(in text: String) -> [ToolCall] {
    ToolCallParser.parseJSONToolCalls(from: text).compactMap { event in
        switch event {
        case .toolCall(let id, let name, let argsJSON):
            return ToolCall(id: id, function: .init(name: name, arguments: argsJSON))
        case .text:
            return nil
        }
    }
}

private func handleNonStreamingRequest(
    chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil,
    deadline: SuspendingClock.Instant? = nil
)
    async throws -> Response
{
    let outcome = try await runChatCompletion(
        chatRequest: chatRequest, state: state, sessionID: sessionID, deadline: deadline)
    let data = try JSONEncoder().encode(outcome.response)
    return Response(
        status: .ok,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data))
    )
}

/// With `--pad-slow-replies`, runs a non-streamed chat completion.
///
/// The server learns that a client hung up only when a write fails. So a reply that is not ready within
/// `nonStreamedGracePeriod` starts its 200 early and writes a space (valid leading JSON whitespace) every
/// `nonStreamedHeartbeat` until the JSON is ready:
///
///     ready in time:     ...wait... 200 {json}
///     slower:            ...wait... 200 ' ' ' ' ' ' {json}
///     client hangs up:   ...wait... 200 ' ' ' ' x  -> generation cancelled
///
/// The generation task releases `access` (the request slot) when it ends, so no other request starts
/// while the engine still runs, even if the response body never runs.
private func handlePaddedNonStreamingRequest(
    chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil, access: RequestAccess,
    deadline: SuspendingClock.Instant? = nil
) async throws -> Response {
    let generation = Task {
        defer { access.release() }
        return try await runChatCompletion(
            chatRequest: chatRequest, state: state, sessionID: sessionID, deadline: deadline)
    }
    let early: ChatCompletionOutcome?
    do {
        early = try await value(of: generation, within: nonStreamedGracePeriod)
    } catch {
        generation.cancel()
        _ = try? await generation.value
        throw error
    }
    if let early {
        return Response(
            status: .ok, headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: try JSONEncoder().encode(early.response))))
    }

    let body = ResponseBody { writer in
        do {
            let outcome = try await value(of: generation, heartbeatEvery: nonStreamedHeartbeat) {
                try await writer.write(ByteBuffer(string: " "))
            }
            try await writer.write(ByteBuffer(data: try JSONEncoder().encode(outcome.response)))
        } catch is ClientDisconnected {
            print("\(ts()) non-streamed request: client disconnected, generation cancelled")
        } catch {
            // The status is already sent, so the error goes in the body.
            let err = ErrorResponse(error: .init(message: "\(error)", type: "server_error", code: nil))
            if let data = try? JSONEncoder().encode(err) { try? await writer.write(ByteBuffer(data: data)) }
        }
        try? await writer.finish(nil)
    }
    return Response(status: .ok, headers: [.contentType: "application/json"], body: body)
}

// MARK: - Streaming (SSE)

/// Inputs prepared for a chat generation. Split out so bad-request guards throw before
/// any SSE framing is emitted (and reused by `--replay`).
struct PreparedStream {
    let requestID: String
    let sessionID: String?
    let promptTokenCount: Int
    let promptTokensInt32: [Int32]
    let input: Input
    /// Nil for a request without images.
    let images: PromptImages?
    let samplingConfig: SamplingConfiguration
    /// Stop sequences, and whether to record the generated token IDs (`return_token_ids`).
    let decoderOptions: DecoderOptions
    let requestMaxTokens: Int
    let prefixReuseTokens: Int
    /// The chat template ended the prompt inside a reasoning block.
    let promptOpensReasoning: Bool
    /// How the request's tools are handled.
    let toolCallMode: ToolCallMode
    /// The JSON schema the reply is constrained to (forced tool call or `response_format`), or nil.
    let outputSchema: String?
}

/// Instrumented outcome of a streaming chat generation.
struct StreamingOutcome {
    let prefixReuseTokens: Int
    let ttftSeconds: Double
    let totalSeconds: Double
    let genTokenCount: Int
    let promptTokenCount: Int
    let finishReason: String
    let systemFingerprint: String?
}

/// Preflight for a chat generation, streaming or not: tokenize, encode images, validate, and prime the
/// prefix cache. Throws `ServerError.badRequest` for oversized prompts, non-positive max_tokens,
/// out-of-range sampling values and unacceptable images so callers can map to HTTP 400 before
/// opening the stream.
func prepareStreaming(
    chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil, streaming: Bool = true
) async throws -> PreparedStream {
    let requestMaxTokens = chatRequest.maxCompletionTokens ?? chatRequest.maxTokens ?? state.config.defaultMaxTokens
    guard requestMaxTokens > 0 else {
        throw ServerError.badRequest("max_tokens must be positive")
    }
    if !streaming, chatRequest.includeUsage != nil {
        throw ServerError.badRequest("stream_options is only allowed when stream is true")
    }
    try checkMessageRoles(chatRequest)
    try checkContentParts(chatRequest)
    try ReasoningEffort.validateTemplateKwargs(
        reasoningEffort: chatRequest.reasoningEffort, chatTemplateKwargs: chatRequest.chatTemplateKwargs)
    let toolCallMode = try chatRequest.toolCallMode()
    let outputSchema = replySchema(chatRequest, toolCallMode: toolCallMode)
    let requestID = RequestID.next()

    let samplingConfig = try makeSamplingConfig(for: chatRequest, toolCallMode: toolCallMode, state: state)

    let requestedEffort = ReasoningEffort.resolve(
        request: chatRequest.reasoningEffort,
        default: state.config.defaultReasoningEffort,
        chatTemplateKwargs: chatRequest.chatTemplateKwargs)
    let reasoningEffort = promptReasoningEffort(requestedEffort, hasOutputSchema: outputSchema != nil)
    if let requestedEffort, reasoningEffort != requestedEffort {
        CLILogger.log(
            "[\(requestID)] constrained reply: reasoning_effort \(requestedEffort) ignored", component: "Server")
    }
    let chatTemplateKwargs: [String: JSONValue]?
    if outputSchema != nil, let kwargs = chatRequest.chatTemplateKwargs {
        // Strip canonical thinking overrides so `promptReasoningEffort` can keep `enable_thinking: false`
        // without triggering a validation conflict, while preserving disabling values and custom kwargs.
        let filtered = kwargs.filter { key, value in
            !(key == "enable_thinking" && value != .bool(false))
                && !(key == "reasoning_effort" && !isDisablingReasoningEffort(value))
        }
        if filtered.count != kwargs.count {
            CLILogger.log(
                "[\(requestID)] constrained reply: chat_template_kwargs thinking setting ignored",
                component: "Server")
        }
        chatTemplateKwargs = filtered
    } else {
        chatTemplateKwargs = chatRequest.chatTemplateKwargs
    }
    let prompt = try await makeChatPrompt(
        chatRequest, reasoningEffort: reasoningEffort, state: state, sessionID: sessionID,
        chatTemplateKwargs: chatTemplateKwargs)
    let promptTokens = prompt.tokens
    let stopSequences = buildStopSequences(
        stop: chatRequest.stop,
        tokenizer: state.tokenizer,
        additionalEosTokenIds: state.config.additionalEosTokenIds
    )
    try requireSchemaSupport(outputSchema, forTools: toolCallMode.forcedSchema != nil, state: state)
    let promptOpensReasoning = ThinkTagParser.promptOpensReasoning(
        promptTokens, tokenizer: state.tokenizer, format: state.thinkingFormat)
    // Constrained replies must emit JSON from token 0. If user-supplied `chat_template_kwargs`
    // (such as template-specific switches like `thinking: true`) caused the prompt to open a
    // reasoning block that would not open without those kwargs, refuse the request rather than
    // silently dropping arbitrary kwargs or priming the model to reason before a constrained token.
    // Templates that independently open reasoning by default stay accepted (relying on
    // `hasOutputSchema` / `isRaw` reply handling) so unrelated custom kwargs are not rejected.
    if outputSchema != nil, promptOpensReasoning, let kwargs = chatTemplateKwargs, !kwargs.isEmpty,
        try !promptOpensReasoningWithoutTemplateKwargs(chatRequest, reasoningEffort: reasoningEffort, state: state)
    {
        throw ServerError.badRequest(
            "chat_template_kwargs left the prompt inside a reasoning block, which is incompatible with "
                + "schema-constrained output; disable thinking in chat_template_kwargs")
    }
    let input: Input = .tokens(promptTokens)

    guard promptTokens.count < state.config.maxContextLength else {
        throw ServerError.contextLengthExceeded(
            promptTokens: promptTokens.count, maxContextLength: state.config.maxContextLength)
    }

    CLILogger.log(
        "[\(requestID)] \(streaming ? "stream, " : "")messages: \(chatRequest.messages.count), tokens: \(promptTokens.count), max_tokens: \(requestMaxTokens)",
        component: "Server")

    let promptTokensInt32 = promptTokens.map { Int32($0) }
    let prefixReused = await state.prepareForRequest(sessionID: sessionID, promptTokens: promptTokensInt32)
    if prefixReused > 0 {
        CLILogger.log("[\(requestID)] prefix reuse: \(prefixReused) tokens cached", component: "Server")
    }

    return PreparedStream(
        requestID: requestID, sessionID: sessionID, promptTokenCount: promptTokens.count,
        promptTokensInt32: promptTokensInt32, input: input, images: prompt.images, samplingConfig: samplingConfig,
        decoderOptions: DecoderOptions(
            stopSequences: stopSequences, recordTokenIds: chatRequest.returnTokenIds == true),
        requestMaxTokens: requestMaxTokens, prefixReuseTokens: prefixReused,
        promptOpensReasoning: promptOpensReasoning,
        toolCallMode: toolCallMode, outputSchema: outputSchema)
}

/// The reasoning effort a request's prompt renders with: `requested`, except that a reply constrained to a
/// schema is JSON from its first token and cannot reason, so its prompt turns thinking off instead of
/// opening a reasoning block the reply never closes.
func promptReasoningEffort(_ requested: String?, hasOutputSchema: Bool) -> String? {
    hasOutputSchema && !ReasoningEffort.disablesThinking(requested) ? ReasoningEffort.none : requested
}

private func isDisablingReasoningEffort(_ value: JSONValue) -> Bool {
    guard case .string(let effort) = value else { return false }
    return ReasoningEffort.disablesThinking(effort)
}

/// Whether rendering `chatRequest` without `chat_template_kwargs` already opens a reasoning block.
///
/// Used for schema-constrained replies so unrelated custom `chat_template_kwargs` are not blamed
/// when the template itself opens reasoning by default. Avoids re-encoding images on multimodal inputs.
private func promptOpensReasoningWithoutTemplateKwargs(
    _ chatRequest: ChatCompletionRequest, reasoningEffort: String?, state: ServerState
) throws -> Bool {
    func opens(_ images: ImagePartRendering) throws -> Bool? {
        let tokens = try tokenizeMessages(
            chatRequest.messages, tools: chatRequest.tools, reasoningEffort: reasoningEffort,
            chatTemplateKwargs: nil, tokenizer: state.tokenizer, toolCallDetection: state.toolCallDetection,
            images: images, templateKnowsDeveloperRole: state.templateKnowsDeveloperRole)
        if case .parts = images, tokens.isEmpty { return nil }
        return ThinkTagParser.promptOpensReasoning(
            tokens, tokenizer: state.tokenizer, format: state.thinkingFormat)
    }
    guard chatRequest.hasImageInput else {
        return try opens(.omitted) ?? false
    }
    if let opensForParts = try opens(.parts(infos: [])) {
        return opensForParts
    }
    let imageCount = chatRequest.messages.reduce(0) { $0 + $1.content.imageDataURLs.count }
    return try opens(.text(Array(repeating: "", count: imageCount))) ?? false
}

/// Token stream and start time of a streaming decode. On the batched lane the request is already in
/// the batch scheduler. Iterate `tokens` from one task only.
struct StartedDecode: @unchecked Sendable {
    let tokens: any AsyncSequence<GenerationResult, Error>
    let start: SuspendingClock.Instant
}

/// Starts decoding `prepared` on the engine for the request's lane, with constrained decoding when
/// `chatRequest` has a JSON schema. A prompt with images decodes with their embeddings on the
/// multimodal engine (the `.fallbackBatchOne` lane), which reuses the prefix in front of the first
/// image. Throws `InferenceRuntimeError.queueFull` when the batch scheduler is full, and
/// `ServerError.badRequest` when the strategy cannot honor the request's decoder options.
func startStreamingDecode(
    prepared: PreparedStream, chatRequest: ChatCompletionRequest, state: ServerState
) async throws -> StartedDecode {
    do {
        return try await startDecode(prepared: prepared, chatRequest: chatRequest, state: state)
    } catch XGrammarError.schemaCompilationFailed(let reason) {
        // The schema comes from the client (response_format, or a forced call's tool parameters), so a
        // schema that does not compile is a bad request.
        throw ServerError.badRequest("the reply's JSON schema does not compile: \(reason)")
    } catch {
        throw badRequestIfRefused(error)
    }
}

/// `error` as the client should see it. An engine or strategy that refuses what the client asked for
/// (`requestRefused`, such as a seed on the pipelined engine, or `unsupportedDecoderOption`) becomes
/// `ServerError.badRequest` (HTTP 400). `invalidArgument` and `invalidState` are internal or
/// configuration faults and stay 500. Any other error is returned as it is.
func badRequestIfRefused(_ error: any Error) -> any Error {
    guard let runtimeError = error as? InferenceRuntimeError else { return error }
    switch runtimeError {
    case .requestRefused(let reason), .unsupportedDecoderOption(let reason):
        return ServerError.badRequest(reason)
    case .functionNotFound, .modelNotFound, .modelLoadingFailed, .invalidState, .invalidArgument,
        .logitsExtractionFailed, .invalidInputType, .invalidOutputType, .unsupportedLogitsType,
        .unsupportedTokenType, .contextLengthExceeded, .unsupportedEngine, .unsupportedEngineVariant,
        .bufferAllocationFailed, .queueFull, .genericError:
        return error
    }
}

private func startDecode(
    prepared: PreparedStream, chatRequest: ChatCompletionRequest, state: ServerState
) async throws -> StartedDecode {
    let start = SuspendingClock().now
    if let images = prepared.images, let vision = state.vision {
        let tokens = try await VanillaDecodingStrategy().decode(
            embeddings: images.joined, tokens: prepared.promptTokensInt32, tokenizer: state.tokenizer,
            inferenceEngine: vision.engine, samplingConfiguration: prepared.samplingConfig,
            options: InferenceOptions(maxTokens: prepared.requestMaxTokens), decoderOptions: prepared.decoderOptions)
        return StartedDecode(tokens: tokens, start: start)
    }

    let strategy: any DecodingStrategy
    let schema = prepared.outputSchema
    if let schema {
        let source = prepared.toolCallMode.forcedSchema != nil ? "tool_choice" : "json_schema"
        CLILogger.log("[\(prepared.requestID)] constrained generation (\(source))", component: "Server")
        strategy = jsonSchemaStrategy(schema, state: state)
    } else {
        strategy = VanillaDecodingStrategy()
    }

    let lane = BatchServingRouter.lane(hasResponseSchema: schema != nil, hasImages: chatRequest.hasImageInput)
    let tokens = try await strategy.decode(
        from: prepared.input,
        tokenizer: state.tokenizer,
        inferenceEngine: state.engineForRequest(lane: lane),
        samplingConfiguration: prepared.samplingConfig,
        options: InferenceOptions(maxTokens: prepared.requestMaxTokens),
        decoderOptions: prepared.decoderOptions
    )
    return StartedDecode(tokens: tokens, start: start)
}

/// Iterates `started.tokens`, splits reasoning and tool calls out of the text unless the request is
/// raw, and passes each `Delta` to `emit`. Records the request in `state.stats` and returns its
/// timing, token counts and finish reason. Emits no role chunk, finish chunk or `[DONE]` frame.
func runStreamingLoop(
    started: StartedDecode, prepared: PreparedStream, chatRequest: ChatCompletionRequest,
    state: ServerState, deadline: SuspendingClock.Instant? = nil,
    emit: (ChatCompletionChunk.Delta) async throws -> Void
) async throws -> StreamingOutcome {
    let genStart = started.start
    let tokenStream = started.tokens

    var thinkParser = ThinkTagParser(
        format: state.thinkingFormat, startsInReasoning: prepared.promptOpensReasoning,
        exitMarker: state.reasoningExitMarker(in: prepared.toolCallMode))
    var toolParser = state.makeToolCallParser(in: prepared.toolCallMode)
    var tokenCount = 0
    var hasToolCalls = false
    var toolCallIndex = 0
    var toolCallNames: [String] = []
    var promptSeconds: Double = 0
    let isForced = prepared.toolCallMode.forcedSchema != nil
    // A reply constrained to response_format's schema streams as is, like a raw one: it is that JSON.
    let isRaw = chatRequest.raw == true || (prepared.outputSchema != nil && !isForced)
    var forcedText = ""
    var timedOut = false

    // Process tool parser events: emit text as content, tool calls as deltas
    func emitToolEvents(_ events: [ToolCallParser.Event]) async throws {
        for event in events {
            switch event {
            case .text(let t) where !t.isEmpty:
                try await emit(.init(role: nil, content: t))
            case .toolCall(let id, let name, let argsJSON):
                guard prepared.toolCallMode.allowsParallelCalls || toolCallIndex == 0 else {
                    CLILogger.log(
                        "[\(prepared.requestID)] parallel_tool_calls false: dropped tool call \(name)",
                        component: "Server")
                    continue
                }
                hasToolCalls = true
                toolCallNames.append(name)
                let tcDelta = ToolCallDelta(
                    index: toolCallIndex, id: id, type: "function",
                    function: .init(name: name, arguments: argsJSON))
                try await emit(.init(role: nil, content: nil, toolCalls: [tcDelta]))
                toolCallIndex += 1
            case .text:
                break
            }
        }
    }

    // Process text through the tool parser (or emit directly if no tool support)
    func emitText(_ text: String) async throws {
        guard !text.isEmpty else { return }
        if var tp = toolParser {
            let events = tp.consume(text)
            toolParser = tp
            try await emitToolEvents(events)
        } else {
            try await emit(.init(role: nil, content: text))
        }
    }

    for try await result in tokenStream {
        if tokenCount == 0 {
            let ttft = SuspendingClock().now - genStart
            promptSeconds = Double(ttft.components.seconds) + Double(ttft.components.attoseconds) / 1e18
        }
        tokenCount += 1
        if isRaw {
            try await emit(.init(role: nil, content: result.text))
        } else if isForced {
            forcedText += result.text
        } else {
            for event in thinkParser.consume(result.text) {
                switch event {
                case .text(let delta):
                    try await emitText(delta)
                case .reasoning(let delta) where !delta.isEmpty:
                    try await emit(.init(role: nil, content: nil, reasoningContent: delta))
                default:
                    break
                }
            }
        }
        // Leaving the loop drops the decode iterator, which ends generation between tokens (as a stop
        // sequence does).
        if let deadline, SuspendingClock().now >= deadline {
            timedOut = true
            break
        }
    }

    if isForced {
        // The whole reply is the JSON of one call or of an array of them: no content until it is complete,
        // and the text itself when it is not a call (cut off by max_tokens).
        let calls = ToolCallParser.parseJSONToolCalls(from: forcedText)
        try await emitToolEvents(calls.isEmpty ? [.text(forcedText)] : calls)
    } else if !isRaw {
        for event in thinkParser.flush() {
            switch event {
            case .text(let delta):
                try await emitText(delta)
            case .reasoning(let delta) where !delta.isEmpty:
                try await emit(.init(role: nil, content: nil, reasoningContent: delta))
            default:
                break
            }
        }

        if var tp = toolParser {
            try await emitToolEvents(tp.flush())
            toolParser = tp
        }
    }

    tokenCount = reportedTokenCount(of: tokenStream, results: tokenCount)
    let unreadBlocks = toolParser?.unparsedBlockCount ?? 0
    let ended =
        timedOut
        ? "length"
        : try reportedFinishReason(of: tokenStream, generated: tokenCount, maxTokens: prepared.requestMaxTokens)
    let finishReason = hasToolCalls && ended == "stop" ? "tool_calls" : ended

    let elapsed = SuspendingClock().now - genStart
    let totalSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
    let genSeconds = totalSeconds - promptSeconds
    let prefillTps = promptSeconds > 0 ? Double(prepared.promptTokenCount) / promptSeconds : 0
    let genTps = genSeconds > 0 ? Double(tokenCount) / genSeconds : 0
    var logLine =
        "\(ts()) [\(prepared.requestID)] stream: \(prepared.promptTokenCount)t prefill \(String(format: "%.1f", prefillTps)) t/s, \(tokenCount)t gen \(String(format: "%.1f", genTps)) t/s (\(String(format: "%.2f", totalSeconds))s) [\(finishReason)]"
    if !toolCallNames.isEmpty {
        logLine += " → \(toolCallNames.count) tool call(s)"
        if CLILogger.level > 0 {
            logLine += ": \(toolCallNames.joined(separator: ", "))"
        }
    }
    if unreadBlocks > 0 { logLine += " [\(unreadBlocks) unread tool-call block(s), sent as content]" }
    let droppedCalls = toolParser?.droppedCallCount ?? 0
    if droppedCalls > 0 { logLine += " [\(droppedCalls) tool call(s) in a block dropped]" }
    if timedOut { logLine += " [timeout]" }
    logSummary(logLine)
    state.stats.record(
        promptTokens: prepared.promptTokenCount, genTokens: tokenCount, promptSeconds: promptSeconds,
        genSeconds: genSeconds, totalSeconds: totalSeconds, toolCalls: toolCallNames.count)
    state.recordPromptTokens(prepared.promptTokensInt32)
    state.recordImageEmbeddings(prepared.images?.byKey ?? [:], sessionID: prepared.sessionID)
    if !toolCallNames.isEmpty {
        state.recordToolCalls(toolCallNames)
    }

    return StreamingOutcome(
        prefixReuseTokens: prepared.prefixReuseTokens,
        ttftSeconds: promptSeconds,
        totalSeconds: totalSeconds,
        genTokenCount: tokenCount,
        promptTokenCount: prepared.promptTokenCount,
        finishReason: finishReason,
        systemFingerprint: state.systemFingerprint
    )
}

/// Starts a streaming chat completion and returns its SSE response, which releases `access` when
/// the stream ends. On a throw the caller still owns `access`. Throws `ServerError.badRequest` for
/// a bad request and `InferenceRuntimeError.queueFull` when the batch scheduler is full.
private func handleStreamingRequest(
    chatRequest: ChatCompletionRequest, state: ServerState, sessionID: String? = nil, access: RequestAccess,
    deadline: SuspendingClock.Instant? = nil
)
    async throws -> Response
{
    let prepared = try await prepareStreaming(chatRequest: chatRequest, state: state, sessionID: sessionID)
    let started = try await startStreamingDecode(prepared: prepared, chatRequest: chatRequest, state: state)
    let created = Int(Date().timeIntervalSince1970)

    let responseBody = ResponseBody { writer in
        // If this closure never runs, the permit and lease release on deinit.
        defer { access.release() }
        do {
            let encoder = JSONEncoder()
            let returnTokenIds = prepared.decoderOptions.recordTokenIds
            var sentTokenIds = 0

            func writeDelta(_ delta: ChatCompletionChunk.Delta, finishReason: String? = nil) async throws {
                // The tokens since the previous chunk; the stream has every one up to the result just read.
                let tokenIds = try generatedTokenIds(
                    of: started.tokens, from: sentTokenIds, requested: returnTokenIds)
                sentTokenIds += tokenIds?.count ?? 0
                let chunk = ChatCompletionChunk(
                    id: prepared.requestID, object: "chat.completion.chunk", created: created,
                    model: state.config.modelName,
                    choices: [.init(index: 0, delta: delta, finishReason: finishReason, tokenIds: tokenIds)],
                    systemFingerprint: state.systemFingerprint,
                    promptTokenIds: returnTokenIds && delta.role != nil ? prepared.promptTokensInt32 : nil)
                if let data = try? encoder.encode(chunk), let json = String(data: data, encoding: .utf8) {
                    try await writer.write(ByteBuffer(string: "data: \(json)\n\n"))
                }
            }

            try await writeDelta(.init(role: "assistant", content: nil))

            let outcome = try await runStreamingLoop(
                started: started, prepared: prepared, chatRequest: chatRequest, state: state, deadline: deadline,
                emit: { try await writeDelta($0) })

            try await writeDelta(.init(role: nil, content: nil), finishReason: outcome.finishReason)
            if chatRequest.includeUsage == true {
                let chunk = usageChunk(
                    id: prepared.requestID, created: created, model: state.config.modelName, outcome: outcome)
                if let data = try? encoder.encode(chunk), let json = String(data: data, encoding: .utf8) {
                    try await writer.write(ByteBuffer(string: "data: \(json)\n\n"))
                }
            }
            try await writer.write(ByteBuffer(string: "data: [DONE]\n\n"))
            try await writer.finish(nil)
        } catch {
            print("\(ts()) [\(prepared.requestID)] stream error: \(error)")
            try? await writer.write(ByteBuffer(string: streamErrorFrame(error)))
            try? await writer.write(ByteBuffer(string: "data: [DONE]\n\n"))
            try? await writer.finish(nil)
        }
    }

    return Response(
        status: .ok,
        headers: [
            .contentType: "text/event-stream",
            .init("Cache-Control")!: "no-cache",
            .init("Connection")!: "keep-alive",
        ],
        body: responseBody
    )
}

// MARK: - Helpers

/// The JSON schema a chat request's reply is constrained to: a forced tool call's, else
/// `response_format`'s; nil when the reply is free.
func replySchema(_ chatRequest: ChatCompletionRequest, toolCallMode: ToolCallMode) -> String? {
    toolCallMode.forcedSchema ?? chatRequest.responseFormat?.extractedSchema
}

/// Throws `ServerError.badRequest` for a message whose role, in any case, is not one of
/// `ChatMessage.roles`. The HTTP route checks before the request takes a slot; `prepareStreaming`
/// checks again for --replay and other callers.
func checkMessageRoles(_ chatRequest: ChatCompletionRequest) throws {
    if let message = chatRequest.messages.first(where: { !ChatMessage.roles.contains($0.role.lowercased()) }) {
        throw ServerError.badRequest(
            "unsupported message role '\(message.role)'; expected one of: "
                + ChatMessage.roles.sorted().joined(separator: ", "))
    }
}

/// Throws `ServerError.badRequest` when any message has a content part whose `type` is not `text`
/// or `image_url`. The HTTP route checks before the request takes a slot; `prepareStreaming` checks
/// again for `--replay` and other callers.
func checkContentParts(_ chatRequest: ChatCompletionRequest) throws {
    for (index, message) in chatRequest.messages.enumerated() {
        guard case .parts(let parts) = message.content else { continue }
        for part in parts {
            switch part {
            case .text, .imageURL:
                break
            case .unsupported(let type):
                throw ServerError.badRequest(
                    "messages[\(index)]: unsupported content part type '\(type)'; expected 'text' or 'image_url'"
                )
            }
        }
    }
}

/// A 400 `invalid_request_error` response with `message` and an optional error `code`.
func badRequestResponse(_ message: String, code: String? = nil) throws -> Response {
    let err = ErrorResponse(error: .init(message: message, type: "invalid_request_error", code: code))
    return Response(
        status: .badRequest, headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: try JSONEncoder().encode(err))))
}

/// A chat request's prompt tokens and the images in them.
struct ChatPrompt {
    let tokens: [Int]
    /// Nil for a request without images.
    let images: PromptImages?
}

/// The embeddings of a prompt's images.
struct PromptImages {
    /// The embeddings of every image placeholder in the prompt, in order.
    let joined: InputEmbeddings
    /// The embeddings of each image of the prompt.
    let byKey: [ImageKey: InputEmbeddings]
}

/// Renders `chatRequest` through the chat template. For a request with images, encodes each image
/// that `sessionID` has not cached and expands its placeholder to the image's tokens. Throws
/// `ServerError.badRequest` for images the model does not accept or the server cannot read, and for a
/// request the chat template refuses.
func makeChatPrompt(
    _ chatRequest: ChatCompletionRequest, reasoningEffort: String?, state: ServerState, sessionID: String?,
    chatTemplateKwargs: [String: JSONValue]? = nil
) async throws -> ChatPrompt {
    let effectiveKwargs = chatTemplateKwargs ?? chatRequest.chatTemplateKwargs
    func render(_ images: ImagePartRendering) throws -> [Int] {
        try tokenizeMessages(
            chatRequest.messages, tools: chatRequest.tools, reasoningEffort: reasoningEffort,
            chatTemplateKwargs: effectiveKwargs, tokenizer: state.tokenizer,
            toolCallDetection: state.toolCallDetection, images: images,
            templateKnowsDeveloperRole: state.templateKnowsDeveloperRole)
    }
    if let vision = state.vision {
        let placeholder = ImagePlaceholders.text(imageTokenId: vision.config.imageTokenId, tokenizer: state.tokenizer)
        guard !chatRequest.messages.contains(where: { $0.content.textContent.contains(placeholder) }) else {
            throw ServerError.badRequest("message text must not contain the image token \(placeholder)")
        }
    }
    guard chatRequest.hasImageInput else { return ChatPrompt(tokens: try render(.omitted), images: nil) }
    guard let vision = state.vision else {
        throw ServerError.badRequest("model \(state.config.modelName) does not accept image input")
    }
    guard chatRequest.responseFormat?.extractedSchema == nil else {
        throw ServerError.badRequest("response_format json_schema is not supported with image input")
    }
    let imageTokenId = vision.config.imageTokenId
    let placeholder = ImagePlaceholders.text(imageTokenId: imageTokenId, tokenizer: state.tokenizer)

    let images = try ImageInput.images(in: chatRequest.messages)
    var embeddings = state.cachedImageEmbeddings(sessionID: sessionID).filter { key, _ in
        images.contains { $0.key == key }
    }
    for image in images where embeddings[image.key] == nil {
        embeddings[image.key] = try await vision.engine.encodeImage(cgImage: image.image)
    }
    let ordered = images.compactMap { embeddings[$0.key] }

    let infos = images.map {
        vision.config.includeImageInfo
            ? ImagePlaceholders.imageInfoText(width: $0.image.width, height: $0.image.height) : ""
    }
    // The template's own image parts first, then the image token in the message text.
    let renderings: [ImagePartRendering] = [.parts(infos: infos), .text(infos.map { placeholder + "\n" + $0 })]
    var expanded: [Int32]?
    for rendering in renderings where expanded == nil {
        expanded = ImagePlaceholders.expand(
            try render(rendering).map { Int32($0) }, imageTokenId: imageTokenId, tokenCounts: ordered.map(\.tokenCount))
    }
    guard let expanded else {
        throw InferenceRuntimeError.invalidState("The chat template did not place one \(placeholder) per image")
    }
    return ChatPrompt(
        tokens: expanded.map { Int($0) },
        images: PromptImages(joined: try InputEmbeddings.concatenating(ordered), byKey: embeddings))
}

/// How `tokenizeMessages` passes image content parts to the chat template.
enum ImagePartRendering {
    /// Image parts are left out.
    case omitted
    /// Every message's content is a list of `{"type": "text", "text": ...}` and `{"type": "image"}`
    /// parts, as vision-language chat templates take it, with `infos[i]` as a text part after the
    /// i-th image when not empty.
    case parts(infos: [String])
    /// The i-th image part is replaced by `texts[i]` in the message text.
    case text([String])
}

/// A chat request's messages and tools rendered through the model's chat template, as tokens, with
/// image parts passed as `images` says. A `developer` message goes to the template as `system` unless
/// `templateKnowsDeveloperRole`; either way it is the system message for tools that go in the system
/// message.
///
/// Throws `ServerError.badRequest` with the template's message when the template refuses the request
/// with `raise_exception`, rather than sending the model a prompt it was not trained on.
///
/// Internal, not private, so tests can render a request through a real template.
func tokenizeMessages(
    _ messages: [ChatMessage], tools: [ToolDefinition]? = nil,
    reasoningEffort: String? = nil, chatTemplateKwargs: [String: JSONValue]? = nil,
    tokenizer: any Tokenizer, toolCallDetection: ToolCallDetection?,
    images: ImagePartRendering = .omitted, templateKnowsDeveloperRole: Bool = false
) throws -> [Int] {
    var imageIndex = 0
    /// The template value of `content`.
    func render(_ content: MessageContent) -> any Sendable {
        guard case .parts(let parts) = content else {
            if case .parts = images { return [["type": "text", "text": content.textContent]] }
            return content.textContent
        }
        switch images {
        case .omitted:
            return content.textContent
        case .parts(let infos):
            var rendered: [[String: any Sendable]] = []
            for part in parts {
                switch part {
                case .text(let text):
                    rendered.append(["type": "text", "text": text])
                case .imageURL:
                    rendered.append(["type": "image"])
                    if imageIndex < infos.count, !infos[imageIndex].isEmpty {
                        rendered.append(["type": "text", "text": infos[imageIndex]])
                    }
                    imageIndex += 1
                // Unsupported content parts are rejected by checkContentParts(_:) before tokenization.
                case .unsupported:
                    break
                }
            }
            return rendered
        case .text(let texts):
            var text = ""
            var previousIsText = false
            for part in parts {
                switch part {
                case .text(let t):
                    text += (previousIsText ? " " : "") + t
                    previousIsText = true
                case .imageURL:
                    if imageIndex < texts.count {
                        text += (previousIsText ? "\n" : "") + texts[imageIndex]
                        imageIndex += 1
                        previousIsText = false
                    }
                // Unsupported content parts are rejected by checkContentParts(_:) before tokenization.
                case .unsupported:
                    break
                }
            }
            return text
        }
    }

    // `reasoning_effort` reaches the template only as context (`enable_thinking`, `reasoning_effort`),
    // as Python's `apply_chat_template(enable_thinking=False)` does; the messages stay as sent.
    var templateMessages: [[String: any Sendable]] = []
    for msg in messages {
        let role = msg.templateRole(templateKnowsDeveloper: templateKnowsDeveloperRole)
        var templateMessage: [String: any Sendable] = ["role": role]

        if role == "tool" {
            templateMessage["content"] = render(msg.content)
            if let id = msg.toolCallId {
                templateMessage["tool_call_id"] = toolCallDetection?.templateCallId(id) ?? id
            }
        } else if role == "assistant", let calls = msg.toolCalls, !calls.isEmpty {
            templateMessage["tool_calls"] = calls.map { call in
                TemplateValues.toolCall(
                    id: toolCallDetection?.templateCallId(call.id) ?? call.id, name: call.function.name,
                    arguments: call.function.arguments)
            }
            templateMessage["content"] = render(msg.content)
        } else {
            templateMessage["content"] = render(msg.content)
        }
        templateMessages.append(templateMessage)
    }

    let toolSpecs: [[String: any Sendable]]? = tools?.map { tool in
        var funcDict: [String: any Sendable] = [
            "name": tool.function.name,
            "description": tool.function.description ?? "",
        ]
        if let params = tool.function.parameters {
            funcDict["parameters"] = params.templateValue
        }
        let spec: [String: any Sendable] = [
            "type": tool.type,
            "function": funcDict,
        ]
        return spec
    }

    // Phi-family templates read tools from a system message's `tools` key, not the top-level
    // `tools` variable. Attach the specs there (and synthesize a system message if none exists)
    // only for that dialect, so top-level-`tools` families (e.g. Qwen3) are not perturbed.
    templateMessages = injectToolsIntoSystemMessageIfNeeded(
        templateMessages, toolSpecs: toolSpecs, detection: toolCallDetection)

    let additionalContext = try ReasoningEffort.mergedTemplateContext(
        reasoningEffort: reasoningEffort, chatTemplateKwargs: chatTemplateKwargs)
    do {
        let tokens = try tokenizer.applyChatTemplate(
            messages: templateMessages, tools: toolSpecs,
            additionalContext: additionalContext.isEmpty ? nil : additionalContext)
        return tokens
    } catch let error as TemplateException {
        // `makeChatPrompt` renders the request again with the image token in the text.
        if case .parts = images { return [] }
        // The template refused the request (`raise_exception`), e.g. a reasoning_effort it does not
        // know. A plain-text prompt would not be what the model was trained on, so the client gets a
        // 400 with the template's message.
        let message = Mirror(reflecting: error).descendant("message") as? String ?? "raise_exception"
        CLILogger.warnOnce(
            "chat template: \(message)",
            "Warning: the chat template refused the request (\(message))",
            component: "Server")
        throw ServerError.badRequest("the chat template refused the request: \(message)")
    } catch {
        // `makeChatPrompt` renders the request again with the image token in the text.
        if case .parts = images { return [] }
        // Shown without --verbose, once per kind of failure: the plain-text prompt below is not what
        // the model was trained on.
        CLILogger.warnOnce(
            "chat template: \(error)",
            "Warning: the chat template failed (\(error)); using a plain-text prompt instead",
            component: "Server")
    }

    let text = templateMessages.map { "\($0["role"] ?? "user"): \($0["content"] ?? "")" }
        .joined(separator: "\n")
    return tokenizer.encode(text: text)
}

/// 503 `out_of_memory` for a request refused because the process is past the device's memory
/// recommendation, rather than a server fault. `Retry-After` because the refusal clears once the
/// running requests finish and the process is back under the line.
func outOfMemoryResponse(_ reason: String) throws -> Response {
    let err = ErrorResponse(
        error: .init(
            message: reason + "; try again once running requests finish", type: "server_error",
            code: "out_of_memory"))
    let data = try JSONEncoder().encode(err)
    return Response(
        status: .serviceUnavailable,
        headers: [.contentType: "application/json", .retryAfter: outOfMemoryRetryAfterSeconds],
        body: .init(byteBuffer: ByteBuffer(data: data)))
}

/// Seconds a client refused for memory is told to wait, long enough for a running request to finish
/// a few hundred tokens.
let outOfMemoryRetryAfterSeconds = "5"

/// `usage.completion_tokens` for a stream that has ended, given the `results` it yielded.
///
/// The stream's own count when it reports one: it includes the tokens that added no text and so
/// yielded no result, and the token that ended the reply. A stream that doesn't is counted a result
/// at a time.
func reportedTokenCount(of stream: any AsyncSequence<GenerationResult, Error>, results: Int) -> Int {
    guard let count = (stream as? any DecodeOutcomeReporting)?.tokensGenerated, count > 0 else { return results }
    return count
}

/// The token IDs `stream` generated from index `start` on, for a request with `return_token_ids`;
/// nil for one without. Throws when the request asked for them and the stream recorded none: a
/// strategy that cannot record them must refuse in `decode`.
func generatedTokenIds(
    of stream: any AsyncSequence<GenerationResult, Error>, from start: Int, requested: Bool
) throws -> [Int32]? {
    guard requested else { return nil }
    guard let ids = (stream as? any DecodeOutcomeReporting)?.generatedTokenIds(from: start) else {
        throw InferenceRuntimeError.invalidState("return_token_ids: the decoding strategy recorded no token IDs")
    }
    return ids
}

/// `finish_reason` for a stream that has ended.
///
/// Taken from the stream's stop reason when it reports one, so a reply that ended on a stop sequence
/// or the end of sequence says `stop` and one cut off by the limit says `length`, whatever the count.
/// A stream that ended on an error or was cancelled without throwing throws here, rather than
/// passing a truncated reply off as finished. A stream that reports nothing falls back to the count.
func reportedFinishReason(
    of stream: any AsyncSequence<GenerationResult, Error>, generated: Int, maxTokens: Int
) throws -> String {
    switch (stream as? any DecodeOutcomeReporting)?.stopReason {
    case .maxTokens:
        return "length"
    case .eos, .stopSequence:
        return "stop"
    case .error:
        throw InferenceRuntimeError.invalidState("generation ended on an error after \(generated) token(s)")
    case .cancelled:
        throw InferenceRuntimeError.invalidState("generation was cancelled after \(generated) token(s)")
    case nil:
        return generated >= maxTokens ? "length" : "stop"
    }
}

/// The strategy for a `json_schema` request. An engine that masks the logits on the GPU itself (the
/// pipelined engine) gets its own path; any other engine returns each step's logits for the strategy
/// to mask.
func jsonSchemaStrategy(_ schema: String, state: ServerState) -> any DecodingStrategy {
    if state.engineForRequest(lane: .fallbackBatchOne) is any ConstrainedGenerationCapable {
        return PipelinedConstrainedDecodingStrategy(jsonSchema: schema, vocabSize: state.config.vocabSize)
    }
    return ConstrainedDecodingStrategy(jsonSchema: schema, vocabSize: state.config.vocabSize)
}

/// Throws a 400 for a `json_schema` the engine can't serve: one that neither returns logits nor masks
/// them on the GPU. Checked before any generation, so a streaming request is refused before its
/// response starts rather than after.
func requireSchemaSupport(_ schema: String?, forTools: Bool, state: ServerState) throws {
    guard schema != nil,
        !state.engineForRequest(lane: .fallbackBatchOne).supportsGuidedGeneration
    else { return }
    let source = forTools ? #"tool_choice "required" or a named function"# : "response_format json_schema"
    throw ServerError.badRequest(
        "\(source) needs an engine that returns logits or masks them on the GPU, and this "
            + "server's does neither; serve the model with --variant coreai-sequential for guided generation")
}

/// The last chunk before `[DONE]` of a stream with `stream_options.include_usage`: no choices, and the
/// usage the non-streamed reply would report.
func usageChunk(id: String, created: Int, model: String, outcome: StreamingOutcome) -> ChatCompletionChunk {
    ChatCompletionChunk(
        id: id, created: created, model: model, choices: [], systemFingerprint: outcome.systemFingerprint,
        usage: .init(
            promptTokens: outcome.promptTokenCount, completionTokens: outcome.genTokenCount,
            totalTokens: outcome.promptTokenCount + outcome.genTokenCount))
}

/// An SSE frame carrying `error`, for a stream that fails after its response has started, so the
/// client sees the failure instead of a reply that just stops.
func streamErrorFrame(_ error: any Error) -> String {
    let err = ErrorResponse(
        error: .init(message: errorMessage(error), type: "server_error", code: (error as? ServerError)?.code))
    let json = (try? JSONEncoder().encode(err)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
    return "data: \(json)\n\n"
}

/// The text a client sees for `error`: its `errorDescription` when it has one, not Swift's dump of the
/// value.
func errorMessage(_ error: any Error) -> String {
    (error as? LocalizedError)?.errorDescription ?? "\(error)"
}

/// Encodes the request's `stop` strings without special tokens, as llm-runner does: with them,
/// a tokenizer that adds a BOS puts it in front of every stop sequence, and the stop never matches.
func buildStopSequences(
    stop: [String]?,
    tokenizer: any Tokenizer,
    additionalEosTokenIds: Set<Int32>
) -> StopSequences {
    var additionalSequences: [[Int32]] = []
    for s in stop ?? [] {
        let tokens = tokenizer.encode(text: s, addSpecialTokens: false).map { Int32($0) }
        if !tokens.isEmpty {
            additionalSequences.append(tokens)
        }
    }
    return StopSequences(
        for: tokenizer,
        additionalSequences: additionalSequences,
        additionalEosTokenIds: additionalEosTokenIds
    )
}

// MARK: - Sampling options

/// Builds the sampling configuration from a chat request, validating the additive-penalty and
/// logit-bias parameters and mapping logit-bias string keys to token ids.
func makeSamplingConfig(
    for chatRequest: ChatCompletionRequest, toolCallMode: ToolCallMode, state: ServerState
) throws -> SamplingConfiguration {
    var logitBias = try parseLogitBias(chatRequest.logitBias, vocabSize: state.config.vocabSize)
    if toolCallMode.suppressesToolCallMarker, let marker = state.toolCallOpenMarkerTokenId {
        // tool_choice "none": the model cannot start a tool call (-100 is OpenAI's ban).
        logitBias = (logitBias ?? [:]).merging([marker: -100]) { _, ban in ban }
    }
    return try state.makeSamplingConfig(
        temperature: chatRequest.temperature,
        topP: chatRequest.topP,
        topK: chatRequest.topK,
        minP: nil,
        seed: chatRequest.seed,
        frequencyPenalty: chatRequest.frequencyPenalty,
        presencePenalty: chatRequest.presencePenalty,
        logitBias: logitBias
    )
}

/// Parses the request's logit-bias object (token-id string → bias) into `[Int32: Float]`,
/// validating the token ids against the vocabulary and the bias values against [-100, 100].
private func parseLogitBias(_ raw: [String: Double]?, vocabSize: Int?) throws -> [Int32: Float]? {
    guard let raw, !raw.isEmpty else { return nil }
    var result = [Int32: Float](minimumCapacity: raw.count)
    for (key, value) in raw {
        guard let tokenID = Int32(key) else {
            throw ServerError.badRequest("logit_bias keys must be integer token ids, got '\(key)'")
        }
        guard tokenID >= 0 else {
            throw ServerError.badRequest("logit_bias token id must be non-negative, got \(tokenID)")
        }
        if let vocabSize, Int(tokenID) >= vocabSize {
            throw ServerError.badRequest(
                "logit_bias token id \(tokenID) out of range (vocab size \(vocabSize))")
        }
        guard value >= -100 && value <= 100 else {
            throw ServerError.badRequest(
                "logit_bias values must be in [-100, 100], got \(value) for token \(tokenID)")
        }
        result[tokenID] = Float(value)
    }
    return result
}

// Per-request diagnostics go to stderr so a `--replay` stdout redirect captures clean JSONL.
private func logSummary(_ line: String) {
    FileHandle.standardError.write(Data((line + "\n").utf8))
}

private func ts() -> String {
    let now = Date()
    let calendar = Calendar.current
    let h = calendar.component(.hour, from: now)
    let m = calendar.component(.minute, from: now)
    let s = calendar.component(.second, from: now)
    return String(format: "%02d:%02d:%02d", h, m, s)
}
