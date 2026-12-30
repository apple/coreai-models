// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreGraphics
import Foundation
import FoundationModels
import Synchronization
import TestUtilities
import Testing

@testable import CoreAILanguageModels

/// A vision-capable model that records the transcript FoundationModels hands its executor and
/// replies "ok", so a test can obtain a transcript that holds an image attachment.
private struct RecordingVisionModel: LanguageModel {
    typealias Executor = RecordingVisionExecutor
    var capabilities: LanguageModelCapabilities { LanguageModelCapabilities([.vision]) }
    var executorConfiguration: RecordingVisionExecutor.Configuration { .init() }
}

private let recordedTranscript = Mutex<[Transcript.Entry]>([])

private struct RecordingVisionExecutor: LanguageModelExecutor {
    typealias Model = RecordingVisionModel
    struct Configuration: Hashable, Sendable {}

    init(configuration: Configuration) throws {}

    func prewarm(model: RecordingVisionModel, transcript: Transcript) {}

    nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest,
        model: RecordingVisionModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        recordedTranscript.withLock { $0 = Array(request.transcript) }
        await channel.send(.response(action: .appendText("ok", tokenCount: 1)))
    }
}

@Suite("FM executor: transcript content the text model cannot read", .serialized)
struct UnsupportedAttachmentTests {
    private static func solidImage() -> CGImage {
        let context = CGContext(
            data: nil, width: 4, height: 4, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 4, height: 4))
        return context.makeImage()!
    }

    /// The transcript FoundationModels builds for a prompt of an image followed by `text`.
    private static func transcriptWithImage(_ text: String) async throws -> [Transcript.Entry] {
        let session = LanguageModelSession(model: RecordingVisionModel())
        _ = try await session.respond {
            Attachment(solidImage())
            text
        }
        return recordedTranscript.withLock { $0 }
    }

    @Test("An image attachment in the prompt is refused, not dropped")
    func refusesImageAttachment() async throws {
        let entries = try await Self.transcriptWithImage("What is in this image?")
        let prompt = try #require(entries.last)
        guard case .prompt(let promptEntry) = prompt,
            promptEntry.segments.contains(where: { if case .attachment = $0 { true } else { false } })
        else {
            Issue.record("expected a prompt entry holding an attachment, got \(entries)")
            return
        }

        do {
            let tokens = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
                from: entries, using: MockTokenizer(), toolHistory: .template)
            Issue.record("expected unsupportedTranscriptContent, got \(tokens.count) tokens")
        } catch {
            guard case .unsupportedTranscriptContent(let unsupported) = error else {
                Issue.record("expected unsupportedTranscriptContent, got \(error)")
                return
            }
            #expect(unsupported.unsupportedContent == [prompt])
            #expect(unsupported.debugDescription.contains("attachment"))
        }
    }

    @Test("An image a tool returns is refused, not read as an empty tool output")
    func refusesImageToolOutput() async throws {
        let entries = try await Self.transcriptWithImage("Look.")
        guard case .prompt(let promptEntry) = try #require(entries.last),
            let attachment = promptEntry.segments.first(where: { if case .attachment = $0 { true } else { false } })
        else {
            Issue.record("expected a prompt entry holding an attachment, got \(entries)")
            return
        }
        let prompt = Transcript.Entry.prompt(
            Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: "Hi"))]))
        let toolOutput = Transcript.Entry.toolOutput(
            Transcript.ToolOutput(id: "call-1", toolName: "camera", segments: [attachment]))

        do {
            _ = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
                from: [prompt, toolOutput], using: MockTokenizer(), toolHistory: .template)
            Issue.record("expected unsupportedTranscriptContent")
        } catch {
            guard case .unsupportedTranscriptContent(let unsupported) = error else {
                Issue.record("expected unsupportedTranscriptContent, got \(error)")
                return
            }
            #expect(unsupported.unsupportedContent == [toolOutput])
        }
    }

    @Test("A text-only transcript produces the same tokens as before")
    func textOnlyTranscriptIsUnchanged() throws {
        let entries: [Transcript.Entry] = [
            .instructions(
                Transcript.Instructions(
                    segments: [
                        .text(Transcript.TextSegment(content: "Be brief.")),
                        .text(Transcript.TextSegment(content: "Answer in English.")),
                    ],
                    toolDefinitions: [])),
            .prompt(Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: "Hi"))])),
            .response(
                Transcript.Response(assetIDs: [], segments: [.text(Transcript.TextSegment(content: "Hello."))])),
            .prompt(
                Transcript.Prompt(segments: [
                    .text(Transcript.TextSegment(content: "Name a ")),
                    .text(Transcript.TextSegment(content: "color.")),
                ])),
        ]

        let tokens = try CoreAILanguageModel.CoreAIExecutor.makeTokens(
            from: entries, using: MockTokenizer(), toolHistory: .template)

        // MockTokenizer joins the message contents with a space and encodes them as UTF-8 bytes:
        // instruction segments are joined with "\n", the segments of every other entry with "".
        #expect(tokens == Array("Be brief.\nAnswer in English. Hi Hello. Name a color.".utf8).map(Int.init))
    }
}
