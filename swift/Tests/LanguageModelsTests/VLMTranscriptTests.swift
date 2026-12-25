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

/// A `MockEngine` that also takes an image: every image encodes to `imageTokenCount` tokens, and each
/// multimodal request's prompt tokens are recorded.
private final class MockVisionEngine: MockEngine, MultimodalInferenceEngine {
    let imageTokenCount: Int
    private(set) var prompts: [[Int32]] = []

    var acceptsMultimodalInput: Bool { true }

    init(reply: [Int32], imageTokenCount: Int = 3) {
        self.imageTokenCount = imageTokenCount
        super.init(tokens: reply)
    }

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

/// A tool the tests offer; the VLM refuses tools, so it never runs.
private struct LookupTool: Tool {
    var name: String { "lookup" }
    var description: String { "Looks things up." }

    func call(arguments: GeneratedContent) async throws -> String { "" }
}

/// A `CoreAIVisionLanguageModel` on a `MockVisionEngine` that replies `reply` to every request.
private struct MockVisionFixture {
    let engine: MockVisionEngine
    let tokenizer: any Tokenizer
    let imageTokenId: Int32
    let model: CoreAIVisionLanguageModel

    init(tokenizer: any Tokenizer, imageTokenId: Int32, imageTokenCount: Int = 3, reply: String) throws {
        let eos = try #require(tokenizer.eosTokenId)
        engine = MockVisionEngine(
            reply: tokenizer.encode(text: reply, addSpecialTokens: false).map(Int32.init) + [Int32(eos)],
            imageTokenCount: imageTokenCount)
        self.tokenizer = tokenizer
        self.imageTokenId = imageTokenId
        let visionConfig = try JSONDecoder().decode(
            VisionConfig.self,
            from: Data(
                #"{"image_size": 8, "patch_size": 4, "image_token_count": \#(imageTokenCount), "image_token_id": \#(imageTokenId)}"#
                    .utf8))
        // The executor configuration is keyed on the bundle URL, so each fixture gets its own.
        let configuration = CoreAIVLMExecutor.Configuration(
            bundleURL: URL(fileURLWithPath: "/mock-vlm/\(UUID().uuidString)"), engine: engine, tokenizer: tokenizer,
            visionConfig: visionConfig, additionalStopTokenIds: [])
        model = CoreAIVisionLanguageModel(executorConfiguration: configuration)
    }

    /// The prompt the adapter built before it rendered the whole transcript: the text of every prompt
    /// entry after the image token, as one user turn. A copy of that code, so tests can pin
    /// single-turn requests to it.
    func singleTurnReference(_ transcript: Transcript) -> [Int32] {
        var userText = ""
        for entry in transcript {
            guard case .prompt(let prompt) = entry else { continue }
            for segment in prompt.segments {
                if case .text(let text) = segment { userText += text.content }
            }
        }
        let imageTokenCount = engine.imageTokenCount
        let imageToken = ImagePlaceholders.text(imageTokenId: imageTokenId, tokenizer: tokenizer)
        if let templated = try? PromptUtils.maybeApplyTokenizerChatTemplate(
            .prompt("\(imageToken)\n\(userText)"), tokenizer: tokenizer),
            let expanded = ImagePlaceholders.expand(
                templated.map { Int32($0) }, imageTokenId: imageTokenId, tokenCounts: [imageTokenCount])
        {
            return expanded
        }
        let placeholder = String(repeating: "<|image_pad|>", count: imageTokenCount)
        let chatText =
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            + "<|im_start|>user\n<|vision_start|>\(placeholder)<|vision_end|>\n"
            + "\(userText)<|im_end|>\n<|im_start|>assistant\n"
        return tokenizer.encode(text: chatText).map { Int32($0) }
    }

    func text(_ tokens: [Int32]) -> String {
        tokenizer.decode(tokens: tokens.map(Int.init))
    }
}

/// A solid blue 8x8 image.
private func blueImage() throws -> CGImage {
    let context = try #require(
        CGContext(
            data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
    context.setFillColor(red: 0, green: 0, blue: 1, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
    return try #require(context.makeImage())
}

/// How `CoreAIVisionLanguageModel` renders a Foundation Models transcript for a vision-language
/// model, on a mock engine and a byte-level tokenizer with a ChatML template.
@Suite("CoreAIVisionLanguageModel transcript rendering")
struct VLMTranscriptTests {
    static let specialTokens = ["<|image_pad|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>"]
    static let imageTokenId = Int32(ByteLevelTokenizerFixture.firstAdditionalTokenId)
    /// ChatML, as the Qwen family's templates render a text-content message.
    static let chatML = """
        {%- for m in messages %}<|im_start|>{{ m.role }}
        {{ m.content }}<|im_end|>
        {% endfor -%}
        {%- if add_generation_prompt %}<|im_start|>assistant
        {% endif -%}
        """
    /// A template that leaves the message text out, so the image token never reaches the prompt.
    static let roleOnlyTemplate = "{%- for m in messages %}[{{ m.role }}]{% endfor -%}"
    static let reply = "Blue."

    private typealias Fixture = MockVisionFixture

    private func makeFixture(template: String = chatML) async throws -> Fixture {
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: template, additionalSpecialTokens: Self.specialTokens)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try Fixture(
            tokenizer: try await AutoTokenizer.from(modelFolder: directory), imageTokenId: Self.imageTokenId,
            reply: Self.reply)
    }

    private func image() throws -> CGImage { try blueImage() }

    private func imagePrompt(_ text: String) throws -> Transcript.Prompt {
        Transcript.Prompt(segments: [
            .attachment(.init(content: .image(.init(try image())))), .text(.init(content: text)),
        ])
    }

    private func textPrompt(_ text: String) -> Transcript.Prompt {
        Transcript.Prompt(segments: [.text(.init(content: text))])
    }

    private func response(_ text: String) -> Transcript.Response {
        Transcript.Response(assetIDs: [], segments: [.text(.init(content: text))])
    }

    private var imagePads: String { String(repeating: "<|image_pad|>", count: 3) }

    // MARK: - Single-turn requests keep their tokens

    @Test("A single-turn image and text prompt yields the tokens it did before", arguments: [chatML, roleOnlyTemplate])
    func singleTurnIsUnchanged(template: String) async throws {
        let fixture = try await makeFixture(template: template)
        let session = LanguageModelSession(model: fixture.model)
        let answer = try await session.respond {
            Attachment(try image())
            "What color is this image?"
        }
        #expect(answer.content == Self.reply)
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(prompt == fixture.singleTurnReference(session.transcript))
        if template == Self.chatML {
            #expect(
                fixture.text(prompt)
                    == "<|im_start|>user\n\(imagePads)\nWhat color is this image?<|im_end|>\n<|im_start|>assistant\n")
        }
    }

    @Test("A prompt with text on both sides of the image yields the tokens it did before")
    func splitTextIsUnchanged() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        _ = try await session.respond {
            "Look at this. "
            Attachment(try image())
            "What color is it?"
        }
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(prompt == fixture.singleTurnReference(session.transcript))
    }

    @Test("An image with no text yields the tokens it did before")
    func imageOnlyIsUnchanged() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        _ = try await session.respond { Attachment(try image()) }
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(prompt == fixture.singleTurnReference(session.transcript))
    }

    // MARK: - The whole transcript is rendered

    @Test("Instructions are the system message")
    func instructionsAreTheSystemMessage() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model, instructions: "Answer in one word.")
        _ = try await session.respond {
            Attachment(try image())
            "What color is this image?"
        }
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(
            fixture.text(prompt)
                == "<|im_start|>system\nAnswer in one word.<|im_end|>\n"
                + "<|im_start|>user\n\(imagePads)\nWhat color is this image?<|im_end|>\n<|im_start|>assistant\n")
    }

    @Test("A follow-up turn sees the earlier prompt and reply, with the image in the first turn")
    func followUpSeesHistory() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        _ = try await session.respond {
            Attachment(try image())
            "What color is this image?"
        }
        _ = try await session.respond(to: "Is it dark?")
        #expect(fixture.engine.prompts.count == 2)
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(
            fixture.text(prompt)
                == "<|im_start|>user\n\(imagePads)\nWhat color is this image?<|im_end|>\n"
                + "<|im_start|>assistant\nBlue.<|im_end|>\n"
                + "<|im_start|>user\nIs it dark?<|im_end|>\n<|im_start|>assistant\n")
        #expect(prompt.count(where: { $0 == Self.imageTokenId }) == fixture.engine.imageTokenCount)
    }

    @Test("The image placeholder goes in the turn that carries the image")
    func imageInALaterTurn() async throws {
        let fixture = try await makeFixture()
        let history = Transcript(entries: [
            .instructions(.init(segments: [.text(.init(content: "Be brief."))], toolDefinitions: [])),
            .prompt(textPrompt("Hi.")), .response(response("Hello.")),
        ])
        let session = LanguageModelSession(model: fixture.model, transcript: history)
        _ = try await session.respond {
            Attachment(try image())
            "And this?"
        }
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(
            fixture.text(prompt)
                == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n"
                + "<|im_start|>assistant\nHello.<|im_end|>\n"
                + "<|im_start|>user\n\(imagePads)\nAnd this?<|im_end|>\n<|im_start|>assistant\n")
    }

    @Test("Without a template that places the image token, the ChatML fallback carries the history too")
    func fallbackCarriesHistory() async throws {
        let fixture = try await makeFixture(template: Self.roleOnlyTemplate)
        let session = LanguageModelSession(model: fixture.model, instructions: "Be brief.")
        _ = try await session.respond {
            Attachment(try image())
            "What color?"
        }
        _ = try await session.respond(to: "Is it dark?")
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(
            fixture.text(prompt)
                == "<|im_start|>system\nBe brief.<|im_end|>\n"
                + "<|im_start|>user\n<|vision_start|>\(imagePads)<|vision_end|>\nWhat color?<|im_end|>\n"
                + "<|im_start|>assistant\nBlue.<|im_end|>\n"
                + "<|im_start|>user\nIs it dark?<|im_end|>\n<|im_start|>assistant\n")
    }

    // MARK: - Requests the model cannot serve are refused

    /// Runs `body` and returns the `LanguageModelError` it throws, recording an issue for any other
    /// outcome.
    private func languageModelError(_ body: () async throws -> Void) async -> LanguageModelError? {
        do {
            try await body()
            Issue.record("expected a LanguageModelError, but the request succeeded")
        } catch let error as LanguageModelError {
            return error
        } catch {
            Issue.record("expected a LanguageModelError, got \(error)")
        }
        return nil
    }

    private func refusedCapability(_ error: LanguageModelError?) -> LanguageModelCapabilities.Capability? {
        guard case .unsupportedCapability(let refusal)? = error else { return nil }
        return refusal.capability
    }

    /// Sends `request` straight to the executor, as a caller that bypasses the session's own checks of
    /// the model's capabilities would, and returns the `LanguageModelError` it throws.
    private func executorError(
        _ request: LanguageModelExecutorGenerationRequest, fixture: Fixture
    ) async throws -> LanguageModelError? {
        let executor = try CoreAIVLMExecutor(configuration: fixture.model.executorConfiguration)
        let channel = LanguageModelExecutorGenerationChannel()
        let drain = Task { for try await _ in channel {} }
        defer { drain.cancel() }
        return await languageModelError {
            try await executor.respond(to: request, model: fixture.model, streamingInto: channel)
        }
    }

    private func request(
        tools: [Transcript.ToolDefinition] = [], schema: GenerationSchema? = nil
    ) throws -> LanguageModelExecutorGenerationRequest {
        LanguageModelExecutorGenerationRequest(
            id: UUID(), transcript: Transcript(entries: [.prompt(try imagePrompt("What color is this image?"))]),
            enabledTools: tools, schema: schema, generationOptions: GenerationOptions(),
            contextOptions: ContextOptions(), metadata: [:])
    }

    private func colorSchema() throws -> GenerationSchema {
        try GenerationSchema(
            root: DynamicGenerationSchema(
                name: "Color", properties: [.init(name: "name", schema: DynamicGenerationSchema(type: String.self))]),
            dependencies: [])
    }

    @Test("The executor refuses a schema as guided generation", .timeLimit(.minutes(1)))
    func executorRefusesSchema() async throws {
        let fixture = try await makeFixture()
        let error = try await executorError(try request(schema: try colorSchema()), fixture: fixture)
        #expect(refusedCapability(error) == .guidedGeneration, "\(String(describing: error))")
        #expect(fixture.engine.prompts.isEmpty)
    }

    @Test("The executor refuses tools as tool calling", .timeLimit(.minutes(1)))
    func executorRefusesTools() async throws {
        let fixture = try await makeFixture()
        let tool = Transcript.ToolDefinition(
            name: "lookup", description: "Looks things up.",
            parameters: try GenerationSchema(
                root: DynamicGenerationSchema(name: "args", properties: []), dependencies: []))
        let error = try await executorError(try request(tools: [tool]), fixture: fixture)
        #expect(refusedCapability(error) == .toolCalling, "\(String(describing: error))")
        #expect(fixture.engine.prompts.isEmpty)
    }

    @Test("A session refuses a schema as guided generation")
    func schemaIsRefused() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        let schema = try colorSchema()
        let error = await languageModelError {
            _ = try await session.respond(schema: schema) {
                Attachment(try image())
                "What color is this image?"
            }
        }
        #expect(refusedCapability(error) == .guidedGeneration, "\(String(describing: error))")
        #expect(fixture.engine.prompts.isEmpty)
    }

    @Test("A session refuses tools as tool calling")
    func toolsAreRefused() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model, tools: [LookupTool()])
        let error = await languageModelError {
            _ = try await session.respond {
                Attachment(try image())
                "What color is this image?"
            }
        }
        #expect(refusedCapability(error) == .toolCalling, "\(String(describing: error))")
        #expect(fixture.engine.prompts.isEmpty)
    }

    @Test("A required tool call is refused as tool calling")
    func requiredToolCallIsRefused() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        let error = await languageModelError {
            _ = try await session.respond(options: GenerationOptions(toolCallingMode: .required)) {
                Attachment(try image())
                "What color is this image?"
            }
        }
        #expect(refusedCapability(error) == .toolCalling, "\(String(describing: error))")
        #expect(fixture.engine.prompts.isEmpty)
    }

    @Test("Tool calls and tool output in the transcript are refused as transcript content")
    func toolEntriesAreRefused() async throws {
        let fixture = try await makeFixture()
        let call = Transcript.ToolCall(id: "c1", toolName: "lookup", arguments: try GeneratedContent(json: "{}"))
        let toolCalls = Transcript.Entry.toolCalls(Transcript.ToolCalls([call]))
        let toolOutput = Transcript.Entry.toolOutput(
            Transcript.ToolOutput(id: "c1", toolName: "lookup", segments: [.text(.init(content: "blue"))]))
        let history = Transcript(entries: [
            .prompt(try imagePrompt("What color is this image?")), toolCalls, toolOutput, .response(response("Blue.")),
        ])
        let session = LanguageModelSession(model: fixture.model, transcript: history)
        let error = await languageModelError { _ = try await session.respond(to: "Is it dark?") }
        guard case .unsupportedTranscriptContent(let refusal)? = error else {
            Issue.record("expected unsupportedTranscriptContent, got \(String(describing: error))")
            return
        }
        #expect(refusal.unsupportedContent.map(\.id) == [toolCalls.id, toolOutput.id])
        #expect(fixture.engine.prompts.isEmpty)
    }

    /// Whether `entry` is a prompt with an image attachment.
    private func hasImage(_ entry: Transcript.Entry) -> Bool {
        guard case .prompt(let prompt) = entry else { return false }
        return prompt.segments.contains { segment in
            if case .attachment(let attachment) = segment, case .image = attachment.content { true } else { false }
        }
    }

    @Test("A second image in a later turn is refused, not answered with the first image")
    func secondImageInALaterTurnIsRefused() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        _ = try await session.respond {
            Attachment(try image())
            "What color is this image?"
        }
        let error = await languageModelError {
            _ = try await session.respond {
                Attachment(try image())
                "What about this one?"
            }
        }
        guard case .unsupportedTranscriptContent(let refusal)? = error else {
            Issue.record("expected unsupportedTranscriptContent, got \(String(describing: error))")
            return
        }
        // Names the later prompt only: the first image's prompt is the one the model reads.
        #expect(refusal.unsupportedContent.count == 1)
        #expect(refusal.unsupportedContent.allSatisfy(hasImage))
        #expect(refusal.unsupportedContent.first?.id != session.transcript.first(where: hasImage)?.id)
        #expect(fixture.engine.prompts.count == 1)
    }

    @Test("Two images in one prompt are refused")
    func twoImagesInOnePromptAreRefused() async throws {
        let fixture = try await makeFixture()
        let session = LanguageModelSession(model: fixture.model)
        let error = await languageModelError {
            _ = try await session.respond {
                Attachment(try image())
                Attachment(try image())
                "Which is darker?"
            }
        }
        guard case .unsupportedTranscriptContent(let refusal)? = error else {
            Issue.record("expected unsupportedTranscriptContent, got \(String(describing: error))")
            return
        }
        #expect(refusal.unsupportedContent.count == 1)
        #expect(refusal.unsupportedContent.allSatisfy(hasImage))
        #expect(fixture.engine.prompts.isEmpty)
    }
}

// MARK: - On a VLM bundle

private let vlmBundlePath = ProcessInfo.processInfo.environment["COREAI_TEST_VLM_BUNDLE"]

/// Transcript rendering on the VLM bundle named by `COREAI_TEST_VLM_BUNDLE` (an export made with
/// `coreai.vlm.export qwen3-vl`), with the bundle's own chat template and model. Skipped without it.
/// Replies and prompt sizes are printed (`VLM_E2E` lines) so runs can be compared.
@Suite(
    "CoreAIVisionLanguageModel transcript rendering on a VLM bundle", .serialized,
    .enabled(if: vlmBundlePath != nil))
struct VLMBundleTranscriptTests {
    private var bundleURL: URL { URL(fileURLWithPath: vlmBundlePath ?? "") }
    private let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: 32)

    @Test("With the bundle's chat template, a single-turn prompt yields the tokens it did before")
    func singleTurnTokensAreUnchanged() async throws {
        let bundle = try LanguageModelBundle(at: bundleURL)
        let vision = try #require(bundle.visionConfig)
        let fixture = try MockVisionFixture(
            tokenizer: try await bundle.loadTokenizer(), imageTokenId: vision.imageTokenId, imageTokenCount: 64,
            reply: "Blue.")
        let session = LanguageModelSession(model: fixture.model)
        _ = try await session.respond {
            Attachment(try blueImage())
            "What color is this image?"
        }
        let prompt = try #require(fixture.engine.prompts.last)
        #expect(prompt == fixture.singleTurnReference(session.transcript))

        // With instructions, the system turn now comes first and the rest is unchanged.
        let instructed = LanguageModelSession(model: fixture.model, instructions: "Answer in one word.")
        _ = try await instructed.respond {
            Attachment(try blueImage())
            "What color is this image?"
        }
        let withInstructions = try #require(fixture.engine.prompts.last)
        print("VLM_E2E without instructions: \(fixture.text(prompt).debugDescription)")
        print("VLM_E2E with instructions:    \(fixture.text(withInstructions).debugDescription)")
        #expect(Array(withInstructions.suffix(prompt.count)) == prompt)
        #expect(
            fixture.text(Array(withInstructions.dropLast(prompt.count)))
                == "<|im_start|>system\nAnswer in one word.<|im_end|>\n")
    }

    @Test("A single-turn image and text prompt gets a reply")
    func singleTurnReply() async throws {
        let model = try await CoreAIVisionLanguageModel(resourcesAt: bundleURL)
        let session = LanguageModelSession(model: model)
        let response = try await session.respond(options: options) {
            Attachment(try blueImage())
            "What color is this image? Answer in one word."
        }
        print("VLM_E2E single-turn reply: \(response.content.debugDescription)")
        print("VLM_E2E single-turn prompt tokens: \(response.usage.input.totalTokenCount)")
        #expect(response.content.lowercased().contains("blue"), "reply: \(response.content)")
    }

    @Test("A follow-up turn sees the first turn's prompt and reply")
    func followUpSeesTheFirstTurn() async throws {
        let model = try await CoreAIVisionLanguageModel(resourcesAt: bundleURL)
        let session = LanguageModelSession(model: model)
        let first = try await session.respond(options: options) {
            Attachment(try blueImage())
            "What color is this image? Answer in one word."
        }
        let second = try await session.respond(
            to: "Repeat your previous answer exactly, with nothing else.", options: options)
        print(
            "VLM_E2E turn 1 reply: \(first.content.debugDescription), prompt tokens \(first.usage.input.totalTokenCount)"
        )
        print(
            "VLM_E2E turn 2 reply: \(second.content.debugDescription), prompt tokens \(second.usage.input.totalTokenCount)"
        )
        // The second prompt holds the first prompt and the first reply.
        #expect(
            second.usage.input.totalTokenCount
                > first.usage.input.totalTokenCount + first.usage.output.totalTokenCount)
        #expect(
            second.content.lowercased().contains(
                first.content.lowercased().trimmingCharacters(in: .punctuationCharacters)),
            "turn 1: \(first.content), turn 2: \(second.content)")
    }

    @Test("A follow-up turn answers from what only the earlier reply said")
    func followUpReadsTheEarlierReply() async throws {
        let model = try await CoreAIVisionLanguageModel(resourcesAt: bundleURL)
        let history = Transcript(entries: [
            .prompt(
                Transcript.Prompt(segments: [
                    .attachment(.init(content: .image(.init(try blueImage())))),
                    .text(.init(content: "What color is this image, and what is your name?")),
                ])),
            .response(
                Transcript.Response(
                    assetIDs: [], segments: [.text(.init(content: "The image is blue. My name is Zorblax."))])),
        ])
        let session = LanguageModelSession(model: model, transcript: history)
        let response = try await session.respond(to: "What is your name? Answer in one word.", options: options)
        print("VLM_E2E name reply: \(response.content.debugDescription)")
        #expect(response.content.contains("Zorblax"), "reply: \(response.content)")
    }
}
