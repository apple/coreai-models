// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import CoreGraphics
import TestUtilities
import Testing

@testable import CoreAIImageSegmenter

@Suite("ImageSegmenter")
struct ImageSegmenterTests {
    /// Finds three segments in any image. Every pixel is foreground with a probability of 0.73.
    private final class FakeEngine: SegmentationEngine {
        let supportsTextQuery: Bool
        var supportsPointQuery: Bool { !supportsTextQuery }
        /// What each call asked for.
        private(set) var maxSegments: [Int] = []
        private(set) var tokenCounts: [Int] = []

        init(supportsTextQuery: Bool) { self.supportsTextQuery = supportsTextQuery }

        func warmup() async throws {}

        func segment(image: CGImage, textQuery: TextQuery, parameters: SegmentationParameters) async throws
            -> SegmentationOutput
        {
            maxSegments.append(parameters.maxSegments)
            if case .tokens(let batch) = textQuery { tokenCounts += batch.map(\.count) }
            return output
        }

        func segment(image: CGImage, pointQuery: PointQuery, parameters: SegmentationParameters) async throws
            -> SegmentationOutput
        {
            maxSegments.append(parameters.maxSegments)
            return output
        }

        private var output: SegmentationOutput {
            SegmentationOutput(
                predictedMasks: [1, 1, 1], masksShape: [1, 3, 1, 1], predictedBoxes: [], predictedLogits: [],
                predictedScores: [0.9, 0.8, 0.7], presenceLogits: [], semanticSegment: [], semanticSegmentShape: [])
        }
    }

    @Test("Point queries use the parameters from init, unless the call passes its own")
    func pointQueryParameters() async throws {
        let image = try #require(makeSolidCGImage(r: 0, g: 0, b: 0, side: 2))
        let engine = FakeEngine(supportsTextQuery: false)
        let segmenter = try ImageSegmenter(
            engine: engine, tokenizer: nil,
            parameters: SegmentationParameters(maskThreshold: 0.9, maxSegments: 1))
        #expect(segmenter.parameters.maxSegments == 1)

        let fromInit = try await segmenter.segment(image: image)
        #expect(fromInit.segments.count == 1)
        #expect(fromInit.segments[0].mask.allSatisfy { !$0 })

        let fromCall = try await segmenter.segment(image: image, parameters: SegmentationParameters(maxSegments: 2))
        #expect(fromCall.segments.count == 2)
        #expect(fromCall.segments[0].mask.allSatisfy { $0 })
        #expect(engine.maxSegments == [1, 2])
    }

    @Test("Text queries use the parameters from init, unless the call passes its own")
    func textQueryParameters() async throws {
        let image = try #require(makeSolidCGImage(r: 0, g: 0, b: 0, side: 2))
        let engine = FakeEngine(supportsTextQuery: true)
        let segmenter = try ImageSegmenter(
            engine: engine,
            tokenizer: CLIPTokenizer(
                vocab: ["<|startoftext|>": 49406, "<|endoftext|>": 49407, "a</w>": 320], merges: []),
            parameters: SegmentationParameters(maxSegments: 1, tokenizerContextLength: 8))
        let own = SegmentationParameters(maxSegments: 2, tokenizerContextLength: 4)

        var counts: [Int] = []
        counts.append(try await segmenter.segment(image: image, prompt: "a").segments.count)
        counts.append(try await segmenter.segment(image: image, textQuery: .prompt("a")).segments.count)
        counts.append(try await segmenter.segment(image: image, prompt: "a", parameters: own).segments.count)
        #expect(counts == [1, 1, 2])
        #expect(engine.maxSegments == [1, 1, 2])
        #expect(engine.tokenCounts == [8, 8, 4])
    }
}
