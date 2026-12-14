// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import Foundation
import Testing

@testable import llm_runner

/// `TrajectoryReplay`'s decisions on a small hand-written reference.
@Suite("Trajectory replay")
struct LatentReasoningReplayTests {
    private struct Codec: LatentReasoningTextCodec {
        func decode(_ tokens: [Int32]) -> String { tokens.map { "<\($0)>" }.joined() }
        func encode(_ text: String) -> [Int32] { [] }
    }

    private static let config = LatentReasoningConfig(
        latentOpenTokenId: 10, latentCloseTokenId: 11, thinkOpenTokenId: 12, thinkCloseTokenId: 13, eosTokenIds: [0])

    /// A reference that writes ids 5 and 6, then ends at the tool cap.
    private func reference(endToolTag: String?) throws -> String {
        let tag = endToolTag.map { #","end_tool_tag":"\#($0)""# } ?? ""
        let url = FileManager.default.temporaryDirectory.appending(path: "replay-\(UUID().uuidString).json")
        try """
        {"output":"","generated_ids":[5,6],"latent_span_steps":[],"latent_span_exits":[],"prompt_len":1,
         "prompt_ids":[1],"observations":[],"end_reason":"tool_cap"\(tag)}
        """.write(to: url, atomically: true, encoding: .utf8)
        return url.path
    }

    @Test("a tool_cap reference needs end_tool_tag")
    func toolCapNeedsTag() throws {
        let path = try reference(endToolTag: nil)
        #expect(throws: InferenceRuntimeError.self) {
            _ = try TrajectoryReplay(path: path, config: Self.config, codec: Codec(), ourPrompt: [1])
        }
    }

    @Test("text steps feed the reference's ids; the final stop tag is the reference's, checked against ours")
    func textAndToolCap() throws {
        let replay = try TrajectoryReplay(
            path: try reference(endToolTag: "</python>"), config: Self.config, codec: Codec(), ourPrompt: [1])
        let logits = [LogitsScalarType](repeating: 0, count: 16)
        #expect(replay.textToken(ours: 5, logits: logits, rawLogits: logits) == 5)
        #expect(replay.textToken(ours: 7, logits: logits, rawLogits: logits) == 6)
        // Our detector found no tag where the reference stopped at </python>: fed, and a disagreement.
        #expect(replay.toolStopTag(ours: nil) == "</python>")

        let result = try JSONDecoder().decode(
            LatentReasoningResult.self,
            from: Data(
                #"""
                {"output":"","end_reason":"tool_cap","text_tokens":2,"latent_steps":0,"latent_spans":0,
                 "anchor_exits":0,"forced_exits":0,"python_calls":0,"search_calls":0,"tool_requests":1,
                 "generation_steps":2,"turns":1,"wall_time_s":0,"decode_steps_per_s":0,"seed":0,
                 "latent_span_steps":[],"latent_span_exits":[],"latent_dump":null}
                """#.utf8))
        let report = replay.report(result: result)
        #expect(report.text.steps == 2 && report.text.agree == 1)
        #expect(report.text.disagreements.map(\.pos) == [1])
        #expect(report.tools.count == 1)
        #expect(report.tools.first?.ourStopTag == nil)
        #expect(report.tools.first?.refStopTag == "</python>")
        #expect(report.tools.first?.agree == false)
        #expect(report.endAgree && report.consumedIds == 2 && report.prompt.equal)
    }
}
