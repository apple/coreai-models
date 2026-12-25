// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreGraphics
import Foundation
import FoundationModels
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

@Suite("FM executor: prompts past the context")
struct ContextSizeExceededTests {
    @Test(
        "A prompt that leaves no room for a reply is refused with contextSizeExceeded",
        arguments: [(promptTokenCount: 4096, maxContextLength: 4096), (5000, 4096), (1, 1)])
    func refusesPromptPastContext(promptTokenCount: Int, maxContextLength: Int) {
        do {
            try CoreAILanguageModel.CoreAIExecutor.checkContextFits(
                promptTokenCount: promptTokenCount, maxContextLength: maxContextLength)
            Issue.record("expected contextSizeExceeded for \(promptTokenCount) tokens in \(maxContextLength)")
        } catch {
            guard case .contextSizeExceeded(let exceeded) = error else {
                Issue.record("expected contextSizeExceeded, got \(error)")
                return
            }
            #expect(exceeded.contextSize == maxContextLength)
            #expect(exceeded.tokenCount == promptTokenCount)
            #expect(exceeded.debugDescription.contains("\(promptTokenCount) tokens"))
        }
    }

    @Test(
        "A prompt with room for at least one generated token is accepted",
        arguments: [(promptTokenCount: 4095, maxContextLength: 4096), (1, 4096), (0, 1)])
    func acceptsPromptWithinContext(promptTokenCount: Int, maxContextLength: Int) throws {
        try CoreAILanguageModel.CoreAIExecutor.checkContextFits(
            promptTokenCount: promptTokenCount, maxContextLength: maxContextLength)
    }
}

/// A `CoreAILanguageModel` on a `MockEngine` with a `maxContextLength`-token context and a byte-level
/// tokenizer, so a prompt of N characters is N tokens.
private struct MockTextModel {
    let engine: MockEngine
    /// Held here because the shared-resources registry holds it weakly.
    let resources: ModelResources
    let model: CoreAILanguageModel

    init(maxContextLength: Int) async throws {
        let root = FileManager.default.temporaryDirectory.appending(
            path: "ContextSizeExceededTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let bundleDirectory = root.appending(path: "m")
        try FileManager.default.createDirectory(at: bundleDirectory, withIntermediateDirectories: true)
        try """
        {"metadata_version": "0.2", "kind": "llm", "name": "m", "assets": {"main": "model.aimodel"},
         "language": {"tokenizer": "x/y", "vocab_size": 300, "max_context_length": \(maxContextLength)}}
        """.write(to: bundleDirectory.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        let bundle = try LanguageModelBundle(at: bundleDirectory)
        let tokenizerDirectory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: "{%- for m in messages %}{{ m.content }}{% endfor -%}")
        defer { try? FileManager.default.removeItem(at: tokenizerDirectory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerDirectory)
        let eos = try #require(tokenizer.eosTokenId)

        let engine = MockEngine(
            tokens: tokenizer.encode(text: "ok", addSpecialTokens: false).map(Int32.init) + [Int32(eos)],
            maxContextLength: maxContextLength, vocabSize: 300)
        let configuration = CoreAILanguageModel.CoreAIExecutor.Configuration(
            url: bundleDirectory, variant: nil, kvCacheStrategy: .auto, modelIdentifier: bundle.name,
            samplingConfig: .greedy, vocabSize: bundle.vocabSize, prefillChunkSize: nil, prefillChunkThreshold: nil)
        let resources = ModelResources(loader: { engine })
        ModelResources.register(resources, for: configuration)
        self.engine = engine
        self.resources = resources
        self.model = CoreAILanguageModel(
            configuration: configuration, bundle: bundle, tokenizer: tokenizer, resources: resources,
            maxWhitespaceCount: nil)
    }
}

/// A `MockEngine` that takes an image, which encodes to `imageTokenCount` tokens; records each
/// multimodal prompt it is asked to generate from.
private final class MockContextVisionEngine: MockEngine, MultimodalInferenceEngine {
    let imageTokenCount = 3
    private(set) var prompts: [[Int32]] = []

    var acceptsMultimodalInput: Bool { true }

    private func embeddings() throws -> InputEmbeddings {
        try InputEmbeddings(
            embeddings: NDArray(shape: [1, imageTokenCount, 2], scalarType: .float16),
            embeddingPositions: 0..<imageTokenCount)
    }

    func encodeImage(at url: URL) async throws -> InputEmbeddings { try embeddings() }

    func encodeImage(cgImage: CGImage) async throws -> InputEmbeddings { try embeddings() }

    func encodeVideo(_ video: VideoInput) async throws -> InputEmbeddings { try embeddings() }

    func generate(
        with input: InputEmbeddings, tokens: [Int32], samplingConfiguration: SamplingConfiguration,
        inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        prompts.append(tokens)
        return try await generate(
            with: tokens, samplingConfiguration: samplingConfiguration, inferenceOptions: inferenceOptions)
    }
}

/// The executors' `respond`, through a `LanguageModelSession`: a prompt that fills the context is
/// refused with `contextSizeExceeded` before the engine generates, on every path.
@Suite("FM adapters: a prompt that fills the context, end to end")
struct ContextSizeExceededSessionTests {
    static let contextLength = 64
    static let longPrompt = String(repeating: "a", count: 200)

    /// Checks `error` is `contextSizeExceeded` for a `contextLength`-token context.
    private func expectContextSizeExceeded(_ error: any Error) {
        guard let error = error as? LanguageModelError, case .contextSizeExceeded(let exceeded) = error else {
            Issue.record("expected contextSizeExceeded, got \(error)")
            return
        }
        #expect(exceeded.contextSize == Self.contextLength)
        #expect(exceeded.tokenCount > Self.contextLength)
    }

    @Test("The text model refuses a prompt that fills the context before generating")
    func textModelRefusesLongPrompt() async throws {
        let fixture = try await MockTextModel(maxContextLength: Self.contextLength)
        do {
            _ = try await LanguageModelSession(model: fixture.model).respond(to: Self.longPrompt)
            Issue.record("expected contextSizeExceeded")
        } catch {
            expectContextSizeExceeded(error)
        }
        #expect(fixture.engine.inferenceCallCount == 0)
    }

    @Test("The text model refuses a guided-generation prompt that fills the context before generating")
    func textModelRefusesLongGuidedPrompt() async throws {
        let fixture = try await MockTextModel(maxContextLength: Self.contextLength)
        do {
            _ = try await LanguageModelSession(model: fixture.model).respond(to: Self.longPrompt, generating: Int.self)
            Issue.record("expected contextSizeExceeded")
        } catch {
            expectContextSizeExceeded(error)
        }
        #expect(fixture.engine.inferenceCallCount == 0)
    }

    @Test("The text model answers a prompt that fits")
    func textModelAnswersShortPrompt() async throws {
        let fixture = try await MockTextModel(maxContextLength: Self.contextLength)
        let response = try await LanguageModelSession(model: fixture.model).respond(to: "hi")
        #expect(response.content == "ok")
        #expect(fixture.engine.inferenceCallCount > 0)
    }

    private func visionModel() async throws -> (MockContextVisionEngine, CoreAIVisionLanguageModel) {
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: """
                {%- for m in messages %}<|im_start|>{{ m.role }}
                {{ m.content }}<|im_end|>
                {% endfor -%}
                {%- if add_generation_prompt %}<|im_start|>assistant
                {% endif -%}
                """,
            additionalSpecialTokens: [
                "<|image_pad|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
            ])
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let eos = try #require(tokenizer.eosTokenId)
        let engine = MockContextVisionEngine(
            tokens: tokenizer.encode(text: "ok", addSpecialTokens: false).map(Int32.init) + [Int32(eos)],
            maxContextLength: Self.contextLength, vocabSize: 300)
        let imageTokenId = ByteLevelTokenizerFixture.firstAdditionalTokenId
        let visionConfig = try JSONDecoder().decode(
            VisionConfig.self,
            from: Data(
                #"{"image_size": 8, "patch_size": 4, "image_token_count": 3, "image_token_id": \#(imageTokenId)}"#.utf8)
        )
        let configuration = CoreAIVLMExecutor.Configuration(
            bundleURL: URL(fileURLWithPath: "/mock-vlm/\(UUID().uuidString)"), engine: engine, tokenizer: tokenizer,
            visionConfig: visionConfig, additionalStopTokenIds: [])
        return (engine, CoreAIVisionLanguageModel(executorConfiguration: configuration))
    }

    private func image() throws -> CGImage {
        let context = try #require(
            CGContext(
                data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 0, green: 0, blue: 1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
        return try #require(context.makeImage())
    }

    @Test("The vision model refuses an image prompt that fills the context before generating")
    func visionModelRefusesLongPrompt() async throws {
        let (engine, model) = try await visionModel()
        let image = try image()
        do {
            _ = try await LanguageModelSession(model: model).respond {
                Self.longPrompt
                Attachment(image)
            }
            Issue.record("expected contextSizeExceeded")
        } catch {
            expectContextSizeExceeded(error)
        }
        #expect(engine.prompts.isEmpty)
    }

    @Test("The vision model answers an image prompt that fits")
    func visionModelAnswersShortPrompt() async throws {
        let (engine, model) = try await visionModel()
        let image = try image()
        let response = try await LanguageModelSession(model: model).respond {
            "Color?"
            Attachment(image)
        }
        #expect(response.content == "ok")
        #expect(engine.prompts.count == 1)
    }
}
