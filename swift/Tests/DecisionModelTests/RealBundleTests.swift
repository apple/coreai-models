// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAIDecisionModels

/// The 25 requests of `models/gliner2_5_decide/README.md`'s accuracy table with the `gliner2`
/// package's token rows and float32 probabilities (`Resources/gliner2_5_decide_reference.json`).
struct Reference: Decodable {
    struct Request: Decodable {
        let text: String
        let inputIds: [Int]
        let labelPositions: [Int]
        let droppedWords: Int
        let tasks: [Task]

        enum CodingKeys: String, CodingKey {
            case text, tasks
            case inputIds = "input_ids"
            case labelPositions = "label_positions"
            case droppedWords = "dropped_words"
        }
    }

    struct Task: Decodable {
        let task: DecisionTask
        let probabilities: [Double]
        let selected: [String]
    }

    let requests: [Request]

    static func load() throws -> Reference {
        let url = try #require(Bundle.module.url(forResource: "gliner2_5_decide_reference", withExtension: "json"))
        return try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
    }
}

/// Opt-in: runs exported bundles. `COREAI_TEST_DECISION_BUNDLES=<dir>` holds bundle directories
/// named as the exporter names them (`gliner2.5-decide`, `gliner2.5-decide-ios`); missing ones are
/// skipped.
@Suite(
    "Real decision bundles (opt-in)",
    .enabled(if: ProcessInfo.processInfo.environment["COREAI_TEST_DECISION_BUNDLES"] != nil),
    .serialized
)
struct RealBundleTests {
    static let root = ProcessInfo.processInfo.environment["COREAI_TEST_DECISION_BUNDLES"].map {
        URL(fileURLWithPath: $0)
    }

    static func url(_ name: String) -> URL? {
        guard let url = root?.appending(path: name), FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        return url
    }

    /// An opted-in run with no bundle under the directory fails instead of passing with no checks.
    @Test func atLeastOneBundleIsPresent() throws {
        let names = ["gliner2.5-decide", "gliner2.5-decide-ios"]
        #expect(names.contains { Self.url($0) != nil }, "no \(names) under \(Self.root?.path ?? "nil")")
    }

    /// The bundled tokenizer and the encoder write the `gliner2` package's rows and label positions.
    @Test(arguments: ["gliner2.5-decide", "gliner2.5-decide-ios"])
    func tokenRowsMatchTheReference(_ name: String) throws {
        guard let url = Self.url(name) else { return }
        let bundle = try DecisionBundle(at: url)
        let (tokenizer, addedTokens) = try DecisionTokenizer.load(from: bundle.tokenizerURL)
        let encoder = try RequestEncoder(block: bundle.block, addedTokens: addedTokens) {
            tokenizer.encode(text: $0, addSpecialTokens: false)
        }
        // Added tokens inside a piece take their ids, as the `gliner2` package's tokenizer gives them.
        #expect(encoder.ids("fill the [MASK] slot") == [2173, 262, 128000, 4088])
        #expect(encoder.ids("[C]x[E]") == [128004, 1204, 128005])
        // `[UNK]` is a normalized added token, which a task may not hold.
        #expect(throws: DecisionError.self) {
            try encoder.encode(text: "x", tasks: [try DecisionTask(name: "is [UNK] here", labels: ["a", "b"])])
        }
        for request in try Reference.load().requests {
            let encoded = try encoder.encode(text: request.text, tasks: request.tasks.map(\.task))
            #expect(encoded.inputIds == request.inputIds, "\(request.text.prefix(40))")
            #expect(encoded.labelPositions == request.labelPositions)
            #expect(encoded.droppedWords == request.droppedWords)
        }
    }

    /// Probabilities within `tolerance` of the `gliner2` package's float32 ones, and the same
    /// selections. Measured: 2.1e-3 (float16 GPU), 8.3e-3 (Neural Engine).
    @Test(arguments: [
        ("gliner2.5-decide", DecisionComputeUnit.gpu, 5e-3),
        ("gliner2.5-decide-ios", DecisionComputeUnit.neuralEngine, 1.5e-2),
    ])
    func classifiesLikeTheReference(_ name: String, _ unit: DecisionComputeUnit, _ tolerance: Double) async throws {
        guard let url = Self.url(name) else { return }
        let model = try await CoreAIDecisionModel(resourcesAt: url, computeUnit: unit)
        #expect(model.computeUnit == unit)
        var worst = 0.0
        for request in try Reference.load().requests {
            let result = try await model.classify(request.text, tasks: request.tasks.map(\.task))
            #expect(result.droppedWords == request.droppedWords)
            #expect(result.tasks.count == request.tasks.count)
            for (got, want) in zip(result.tasks, request.tasks) {
                #expect(got.probabilities.count == want.probabilities.count)
                #expect(got.task == want.task.name)
                #expect(got.selected == want.selected, "\(name) \(want.task.name): \(request.text.prefix(40))")
                #expect(got.probabilities.map(\.label) == want.task.labels)
                for (p, q) in zip(got.probabilities.map(\.probability), want.probabilities) {
                    worst = max(worst, abs(p - q))
                }
            }
        }
        #expect(worst <= tolerance, "\(name) max |dp| \(worst)")
        print("\(name) on \(unit.rawValue): max |dp| vs gliner2 float32 \(worst)")
    }

    /// A text past the longest function drops trailing words and reports them.
    @Test func longTextsReportDroppedWords() async throws {
        guard let url = Self.url("gliner2.5-decide") else { return }
        let model = try await CoreAIDecisionModel(resourcesAt: url)
        let text = Array(repeating: "The parcel arrived late and the box was damaged.", count: 80).joined(
            separator: " ")
        let tasks = [try DecisionTask(name: "sentiment", labels: ["positive", "negative", "neutral"])]
        let result = try await model.classify(text, tasks: tasks)
        let encoded = try model.encode(text, tasks: tasks)
        #expect(encoded.inputIds.count <= model.maxTokens && encoded.inputIds.count > model.maxTokens - 16)
        #expect(result.droppedWords == encoded.droppedWords && result.droppedWords > 0)
        #expect(abs(result.tasks[0].probabilities.map(\.probability).reduce(0, +) - 1) < 1e-9)
    }
}
