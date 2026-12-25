// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

// Foundation Models protocol implementation for VLM bundles.

import CoreAI
import CoreGraphics
import Foundation
import FoundationModels
import Tokenizers

// MARK: - CoreAIVisionLanguageModel

/// Foundation Models adapter for VLM bundles.
///
/// ```swift
/// let model = try await CoreAIVisionLanguageModel(resourcesAt: vlmBundleURL)
/// let session = LanguageModelSession(model: model)
/// let response = try await session.respond {
///     Prompt {
///         Attachment(image)
///         "What is in this image?"
///     }
/// }
/// ```
public struct CoreAIVisionLanguageModel: LanguageModel {
    public typealias Executor = CoreAIVLMExecutor

    public var capabilities: LanguageModelCapabilities {
        LanguageModelCapabilities([.vision])
    }

    public var executorConfiguration: CoreAIVLMExecutor.Configuration

    /// A set of optional overrides for sampling options.
    public let samplingOverrides = SamplingOverrides()

    /// Loads a VLM bundle and builds the backing engine.
    ///
    /// - Parameter url: URL to the bundle directory (`kind=vlm`).
    public init(resourcesAt url: URL) async throws {
        let bundle = try LanguageModelBundle(at: url)
        guard bundle.modelBundle.kind == .vlm else {
            throw InferenceRuntimeError.invalidArgument(
                "CoreAIVisionLanguageModel requires a VLM bundle (kind=vlm)")
        }
        guard let visionConfig = bundle.visionConfig else {
            throw InferenceRuntimeError.invalidArgument(
                "VLM bundle missing 'vision' config in metadata.json")
        }

        // Load the tokenizer while the factory prepares the engine's components.
        async let tokenizerResult = bundle.loadTokenizer()

        let engine = try await EngineFactory.createEngine(
            bundle: bundle,
            options: EngineOptions(
                prefillChunkSize: bundle.language.prefillChunkSize,
                prefillChunkThreshold: bundle.language.prefillChunkThreshold
            )
        )
        guard let vlmEngine = engine as? any MultimodalInferenceEngine, vlmEngine.acceptsMultimodalInput else {
            throw InferenceRuntimeError.invalidArgument(
                "The \(type(of: engine)) built for this VLM bundle does not accept image input")
        }

        let tokenizer = try await tokenizerResult

        let additionalStopTokenIds = bundle.additionalStopTokenIds(tokenizer: tokenizer)

        self.executorConfiguration = CoreAIVLMExecutor.Configuration(
            bundleURL: url,
            engine: vlmEngine,
            tokenizer: tokenizer,
            visionConfig: visionConfig,
            additionalStopTokenIds: additionalStopTokenIds
        )
    }

    /// A model that runs on an executor configuration built elsewhere.
    init(executorConfiguration: CoreAIVLMExecutor.Configuration) {
        self.executorConfiguration = executorConfiguration
    }
}

// MARK: - CoreAIVLMExecutor

public struct CoreAIVLMExecutor: LanguageModelExecutor {
    public typealias Model = CoreAIVisionLanguageModel

    public struct Configuration: Hashable, Sendable {
        let bundleURL: URL
        let engine: any MultimodalInferenceEngine
        let tokenizer: any Tokenizer
        let visionConfig: VisionConfig
        let additionalStopTokenIds: Set<Int32>

        public static func == (lhs: Configuration, rhs: Configuration) -> Bool {
            lhs.bundleURL == rhs.bundleURL
        }
        public func hash(into hasher: inout Hasher) {
            hasher.combine(bundleURL)
        }
    }

    /// The sampling used when a request sets none.
    static let defaultSampling = SamplingConfiguration(temperature: 1.0, topK: 1)

    private let engine: any MultimodalInferenceEngine
    private let tokenizer: any Tokenizer
    private let visionConfig: VisionConfig
    private let additionalStopTokenIds: Set<Int32>

    public init(configuration: Configuration) throws {
        self.engine = configuration.engine
        self.tokenizer = configuration.tokenizer
        self.visionConfig = configuration.visionConfig
        self.additionalStopTokenIds = configuration.additionalStopTokenIds
    }

    public nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest,
        model: CoreAIVisionLanguageModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        try Self.refuseUnsupported(request)

        let entries = Array(request.transcript)
        guard let image = try Self.promptImage(in: entries) else {
            throw LanguageModelError.unsupportedTranscriptContent(
                .init(
                    unsupportedContent: entries,
                    debugDescription:
                        "CoreAIVisionLanguageModel requires an image attachment in the prompt."
                ))
        }

        try await engine.reset()
        let embeddedInput = try await engine.encodeImage(cgImage: image.cgImage)

        let promptTokens = try Self.buildPromptTokens(
            entries: entries,
            image: image,
            imageTokenCount: embeddedInput.tokenCount,
            imageTokenId: visionConfig.imageTokenId,
            tokenizer: tokenizer
        )
        try CoreAILanguageModel.CoreAIExecutor.checkContextFits(
            promptTokenCount: promptTokens.count, maxContextLength: engine.config.maxContextLength)

        let maxTokens = request.generationOptions.maximumResponseTokens ?? 512
        let samplingConfiguration = try SamplingConfiguration.resolving(
            request.generationOptions, base: Self.defaultSampling, overrides: model.samplingOverrides)
        let stopTokens = tokenizer.runtimeStopTokens(additional: additionalStopTokenIds)

        let stream = try await engine.generate(
            with: embeddedInput,
            tokens: promptTokens,
            samplingConfiguration: samplingConfiguration,
            inferenceOptions: .extend(maxTokens: maxTokens)
        )

        var generatedCount = 0
        var textDecoder = StreamingTextDecoder(tokenizer: tokenizer)
        for try await output in stream {
            if stopTokens.contains(output.tokenId) { break }
            generatedCount += 1

            if let delta = textDecoder.append(output.tokenId), !delta.isEmpty {
                await channel.send(.response(action: .appendText(delta, tokenCount: 1)))
            }
        }
        let tail = textDecoder.flush()
        if !tail.isEmpty {
            await channel.send(.response(action: .appendText(tail, tokenCount: 1)))
        }

        await channel.send(
            .response(
                action: .updateUsage(
                    input: .init(totalTokenCount: promptTokens.count, cachedTokenCount: 0),
                    output: .init(totalTokenCount: generatedCount, reasoningTokenCount: 0)
                )))
    }

    // MARK: - Request Checks

    /// Throws for what this model cannot serve: a schema, tools, a required tool call, and tool
    /// calls or tool output in the transcript.
    private static func refuseUnsupported(
        _ request: LanguageModelExecutorGenerationRequest
    ) throws(LanguageModelError) {
        if request.schema != nil {
            throw .unsupportedCapability(
                .init(
                    capability: .guidedGeneration,
                    debugDescription: "CoreAIVisionLanguageModel does not support guided generation."))
        }
        if !request.enabledToolDefinitions.isEmpty || request.generationOptions.toolCallingMode == .required {
            throw .unsupportedCapability(
                .init(capability: .toolCalling, debugDescription: "CoreAIVisionLanguageModel does not support tools."))
        }
        let toolEntries = Array(request.transcript).filter { entry in
            switch entry {
            case .toolCalls, .toolOutput: true
            default: false
            }
        }
        if !toolEntries.isEmpty {
            throw .unsupportedTranscriptContent(
                .init(
                    unsupportedContent: toolEntries,
                    debugDescription:
                        "CoreAIVisionLanguageModel does not support tool calls or tool output in the transcript."))
        }
    }

    // MARK: - Prompt Construction

    /// The image a request is about, and where it is in the transcript.
    private struct PromptImage {
        let entryIndex: Int
        let cgImage: CGImage
    }

    /// The one image attachment of the prompts in `entries`, or nil when there is none. The model
    /// encodes a single image, so a second one, in the same prompt or a later turn, is refused with
    /// `unsupportedTranscriptContent` naming the prompts that carry the extra images, rather than ignored.
    private static func promptImage(in entries: [Transcript.Entry]) throws(LanguageModelError) -> PromptImage? {
        var images: [PromptImage] = []
        for (index, entry) in entries.enumerated() {
            guard case .prompt(let prompt) = entry else { continue }
            for segment in prompt.segments {
                if case .attachment(let attachment) = segment, case .image(let image) = attachment.content {
                    images.append(PromptImage(entryIndex: index, cgImage: image.cgImage))
                }
            }
        }
        guard images.count > 1 else { return images.first }
        let extraEntries = Set(images.dropFirst().map(\.entryIndex)).sorted().map { entries[$0] }
        throw .unsupportedTranscriptContent(
            .init(
                unsupportedContent: extraEntries,
                debugDescription:
                    "CoreAIVisionLanguageModel reads one image per conversation; this one has \(images.count)."))
    }

    /// `entry` without the attachments of a prompt, which this model reads itself.
    private static func withoutPromptAttachments(_ entry: Transcript.Entry) -> Transcript.Entry {
        guard case .prompt(var prompt) = entry else { return entry }
        prompt.segments.removeAll { segment in
            if case .attachment = segment { true } else { false }
        }
        return .prompt(prompt)
    }

    // AGENT NOTE: this path renders no tool-history rewrite. To add one, use messagesAndPastCalls(from:)
    // and offset the second slice's indices by the first slice's count + 1 (the image turn).
    /// The chat-template messages for `entries`, built as the text model builds them, with
    /// `imagePrefix` in front of the text of the prompt that carries the image. That prompt has a
    /// turn even when it has no text.
    private static func messages(
        _ entries: [Transcript.Entry], image: PromptImage, imagePrefix: String
    ) throws(LanguageModelError) -> [Message] {
        typealias TextExecutor = CoreAILanguageModel.CoreAIExecutor
        let textEntries = entries.map(withoutPromptAttachments)
        var imageText = ""
        if case .prompt(let prompt) = textEntries[image.entryIndex] {
            imageText = try TextExecutor.textContent(of: prompt.segments, in: entries[image.entryIndex])
        }
        return try TextExecutor.makeMessages(from: Array(textEntries[..<image.entryIndex]))
            + [["role": "user", "content": imagePrefix + imageText]]
            + TextExecutor.makeMessages(from: Array(textEntries[(image.entryIndex + 1)...]))
    }

    /// Builds the token sequence for the transcript, with the image in the turn of the prompt that
    /// carries it.
    private static func buildPromptTokens(
        entries: [Transcript.Entry],
        image: PromptImage,
        imageTokenCount: Int,
        imageTokenId: Int32,
        tokenizer: any Tokenizer
    ) throws(LanguageModelError) -> [Int32] {
        let imageToken = ImagePlaceholders.text(imageTokenId: imageTokenId, tokenizer: tokenizer)
        let templateMessages = try messages(entries, image: image, imagePrefix: "\(imageToken)\n")
        if let templated = try? tokenizer.applyChatTemplate(messages: templateMessages),
            let expanded = ImagePlaceholders.expand(
                templated.map { Int32($0) }, imageTokenId: imageTokenId, tokenCounts: [imageTokenCount])
        {
            return expanded
        }

        // Fallback for tokenizers without a multimodal chat template. Uses the
        // Qwen3-VL ChatML format.
        let placeholder = String(repeating: "<|image_pad|>", count: imageTokenCount)
        var turns = try messages(
            entries, image: image, imagePrefix: "<|vision_start|>\(placeholder)<|vision_end|>\n")
        if turns.first?["role"] as? String != "system" {
            turns.insert(["role": "system", "content": "You are a helpful assistant."], at: 0)
        }
        let chatText =
            turns.map { turn in
                "<|im_start|>\(turn["role"] as? String ?? "")\n\(turn["content"] as? String ?? "")<|im_end|>\n"
            }.joined() + "<|im_start|>assistant\n"
        return tokenizer.encode(text: chatText).map { Int32($0) }
    }
}
