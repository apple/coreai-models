// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import Testing

@testable import CoreAIDecisionModels

/// A GLiNER2.5-Decide `decision` block, as the exporter writes it, with `changes` applied.
func metadata(_ changes: (inout [String: Any]) -> Void = { _ in }) throws -> Data {
    var block: [String: Any] = [
        "format": "gliner2",
        "compute_precision": "float16",
        "compute_units": ["gpu"],
        "inputs": ["input_ids": "int32[1,L]", "attention_mask": "int32[1,L]", "label_positions": "int32[1,K]"],
        "outputs": ["logits": "float32[1,K]"],
        "functions": [
            ["function": "len256", "length": 256, "labels": 64],
            ["function": "len128", "length": 128, "labels": 64],
            ["function": "len512", "length": 512, "labels": 64],
        ],
        "text": [
            "embedded_tokenizer": true, "pad_token_id": 0, "append_period": true, "lowercase_words": true,
            "word_pattern":
                #"(?:https?://[^\s]+|www\.[^\s]+)|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+|[\w\p{M}\u200c\u200d]+(?:[-_][\w\p{M}\u200c\u200d]+)*|\S"#,
        ],
        "markers": [
            "prompt": ["text": "[P]", "id": 128003],
            "label": ["text": "[L]", "id": 128007],
            "description": ["text": "[DESCRIPTION]", "id": 128010],
            "sep_struct": ["text": "[SEP_STRUCT]", "id": 128001],
            "sep_text": ["text": "[SEP_TEXT]", "id": 128002],
        ],
        "activation": ["single_label": "softmax", "multi_label": "sigmoid"],
        "default_threshold": 0.5,
    ]
    changes(&block)
    let root: [String: Any] = [
        "metadata_version": "0.2", "kind": "decision", "name": "gliner2.5-decide",
        "assets": ["model": "model.aimodel"], "decision": block,
    ]
    return try JSONSerialization.data(withJSONObject: root)
}

func block(_ changes: (inout [String: Any]) -> Void = { _ in }) throws -> DecisionBlock {
    try DecisionBlock(metadata: metadata(changes))
}

/// One id per Unicode scalar (its code point), well below the marker ids (128001+), so rows are
/// easy to read: "ab" -> [97, 98].
let characterTokenizer: RequestEncoder.Tokenize = { text in text.unicodeScalars.map { Int($0.value) } }

/// One id per whitespace-separated word.
let wordTokenizer: RequestEncoder.Tokenize = { text in text.split(separator: " ").map { _ in 7 } }

@Suite("Decision bundle contract")
struct ContractTests {
    @Test func decodesTheExportedBlock() throws {
        let b = try block()
        #expect(b.functions.map(\.length) == [128, 256, 512])
        #expect(b.maxTokens == 512 && b.maxLabels == 64)
        #expect(b.computeUnits == [.gpu])
        #expect(b.markerId("label") == 128007)
        #expect(b.activation.singleLabel == .softmax && b.activation.multiLabel == .sigmoid)
        #expect(b.function(tokens: 129, labels: 3)?.function == "len256")
        #expect(b.function(tokens: 513, labels: 3) == nil)
        #expect(b.function(tokens: 10, labels: 65) == nil)
    }

    @Test func iosBundleRunsOnTheNeuralEngine() throws {
        #expect(try block { $0["compute_units"] = ["neural_engine"] }.computeUnits == [.neuralEngine])
    }

    @Test(arguments: [
        ("format", "unknown format"),
        ("activation", "activation.multi_label"),
        ("compute_units", "compute_units"),
        ("neural_engine_float32", "computes in float16"),
        ("functions", "non-empty"),
        ("labels", "0 < labels <= length"),
        ("markers", "markers lacks"),
        ("threshold", "default_threshold"),
        ("inputs", "inputs lacks"),
        ("pad", "not a valid int32 token id"),
        ("empty_marker", "empty text"),
        ("shared_marker", "share a text"),
    ])
    func rejects(_ change: String, _ message: String) throws {
        let edit: (inout [String: Any]) -> Void = { b in
            switch change {
            case "format": b["format"] = "kev"
            case "activation": b["activation"] = ["single_label": "softmax", "multi_label": "relu"]
            case "compute_units": b["compute_units"] = ["tpu"]
            case "neural_engine_float32":
                b["compute_units"] = ["neural_engine"]
                b["compute_precision"] = "float32"
            case "functions": b["functions"] = [[String: Any]]()
            case "labels": b["functions"] = [["function": "len8", "length": 8, "labels": 9]]
            case "markers": b["markers"] = ["prompt": ["text": "[P]", "id": 1]]
            case "threshold": b["default_threshold"] = 1.5
            case "inputs": b["inputs"] = ["input_ids": "int32[1,L]"]
            case "empty_marker":
                var markers = b["markers"] as! [String: Any]
                markers["prompt"] = ["text": "", "id": 128003]
                b["markers"] = markers
            case "shared_marker":
                var markers = b["markers"] as! [String: Any]
                markers["prompt"] = ["text": "[L]", "id": 128003]
                b["markers"] = markers
            case "pad":
                b["text"] = [
                    "pad_token_id": 1 << 40, "append_period": true, "lowercase_words": true, "word_pattern": #"\S+"#,
                ]
            default: Issue.record("unknown change \(change)")
            }
        }
        do {
            _ = try block(edit)
            Issue.record("accepted \(change)")
        } catch let DecisionError.invalidMetadata(text) {
            #expect(text.contains(message), "\(text)")
        }
    }

    /// Writes `metadata.json` with `changes` applied to a bundle directory and reads it.
    func readBundle(_ changes: (inout [String: Any]) -> Void) throws -> DecisionBundle {
        var root = try JSONSerialization.jsonObject(with: metadata()) as! [String: Any]
        changes(&root)
        let dir = FileManager.default.temporaryDirectory.appending(path: "decision-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try JSONSerialization.data(withJSONObject: root).write(to: dir.appending(path: "metadata.json"))
        return try DecisionBundle(at: dir)
    }

    @Test func readsADecisionBundle() throws {
        #expect(try readBundle { _ in }.bundle.name == "gliner2.5-decide")
    }

    @Test func refusesAnotherKind() throws {
        #expect {
            try readBundle { $0["kind"] = "llm" }
        } throws: { error in
            guard case ModelBundle.BundleError.kindMismatch(expected: .decision, got: .llm) = error else {
                return false
            }
            return true
        }
    }

    @Test func refusesABundleWithoutTheModelAsset() throws {
        #expect(throws: DecisionError.invalidMetadata("assets has no 'model'")) {
            try readBundle { $0["assets"] = ["other": "other.aimodel"] }
        }
    }

    @Test func refusesAMissingBlock() throws {
        var root = try JSONSerialization.jsonObject(with: metadata()) as! [String: Any]
        root.removeValue(forKey: "decision")
        #expect(throws: DecisionError.invalidMetadata("metadata.json has no 'decision' block")) {
            try DecisionBlock(metadata: JSONSerialization.data(withJSONObject: root))
        }
    }

    @Test func computeUnitMustBeOneTheBundleLists() throws {
        let gpu = try block()
        #expect(try gpu.computeUnit(nil) == .gpu)
        #expect(try gpu.computeUnit(.gpu) == .gpu)
        #expect(throws: DecisionError.self) { try gpu.computeUnit(.neuralEngine) }
        let ios = try block { $0["compute_units"] = ["neural_engine"] }
        #expect(try ios.computeUnit(nil) == .neuralEngine)
        #expect(throws: DecisionError.self) { try ios.computeUnit(.gpu) }
    }
}

@Suite("Decision tasks")
struct TaskTests {
    @Test func rejectsMalformedTasks() {
        #expect(throws: DecisionError.self) { try DecisionTask(name: "t", labels: []) }
        #expect(throws: DecisionError.self, "one label has a fixed answer") {
            try DecisionTask(name: "t", labels: ["spam"])
        }
        #expect(throws: DecisionError.self) { try DecisionTask(name: "t", labels: ["a", "a"]) }
        #expect(throws: DecisionError.self) {
            try DecisionTask(name: "t", labels: ["a", "b"], multiLabel: true, threshold: 1.2)
        }
        #expect(throws: DecisionError.self, "a threshold on a single-label task") {
            try DecisionTask(name: "t", labels: ["a", "b"], threshold: 0.9)
        }
        #expect(throws: DecisionError.self, "a description of an unknown label") {
            try DecisionTask(name: "t", labels: ["spam", "ham"], descriptions: ["Spam": "unwanted mail"])
        }
    }

    @Test func decodesTheJSONForm() throws {
        let json = """
            [{"name": "sentiment", "labels": ["positive", "negative"]},
             {"name": "topics", "labels": ["billing", "shipping"], "multi_label": true, "threshold": 0.4,
              "prompt": "Which topics?", "descriptions": {"billing": "charges"}}]
            """
        let tasks = try JSONDecoder().decode([DecisionTask].self, from: Data(json.utf8))
        #expect(tasks[0] == (try DecisionTask(name: "sentiment", labels: ["positive", "negative"])))
        #expect(
            tasks[1]
                == (try DecisionTask(
                    name: "topics", labels: ["billing", "shipping"], multiLabel: true, prompt: "Which topics?",
                    descriptions: ["billing": "charges"], threshold: 0.4)))
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode([DecisionTask].self, from: Data(#"[{"name": "t", "labels": []}]"#.utf8))
        }
        #expect(throws: DecodingError.self, "an unknown key is refused, not ignored") {
            try JSONDecoder().decode(
                [DecisionTask].self, from: Data(#"[{"name": "t", "labels": ["a"], "cls_threshold": 0.3}]"#.utf8))
        }
    }

    @Test func probabilitiesAndSelections() throws {
        let activation = try block().activation
        let single = try DecisionTask(name: "s", labels: ["a", "b", "c"])
        let p = single.probabilities([0, log(3), 0], activation: activation)
        #expect(zip(p, [0.2, 0.6, 0.2]).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(single.selected(p, defaultThreshold: 0.5) == ["b"])

        let multi = try DecisionTask(name: "m", labels: ["a", "b", "c"], multiLabel: true)
        let q = multi.probabilities([2, -2, 0.5], activation: activation)
        #expect(abs(q[0] - 1 / (1 + exp(-2))) < 1e-9 && abs(q[1] - 1 / (1 + exp(2))) < 1e-9)
        #expect(multi.selected(q, defaultThreshold: 0.5) == ["a", "c"])
        #expect(multi.selected(q, defaultThreshold: 0.9) == ["a"])
        let strict = try DecisionTask(name: "m", labels: ["a", "b", "c"], multiLabel: true, threshold: 0.99)
        #expect(strict.selected(q, defaultThreshold: 0.5) == ["a"], "none passes: the most probable")
    }

    @Test func sigmoidIsStableForLargeLogits() throws {
        let multi = try DecisionTask(name: "m", labels: ["a", "b"], multiLabel: true)
        let q = multi.probabilities([1000, -1000], activation: try block().activation)
        #expect(q == [1, 0])
    }
}

@Suite("Request encoding")
struct EncodingTests {
    func encoder(_ tokenize: @escaping RequestEncoder.Tokenize = characterTokenizer) throws -> RequestEncoder {
        try RequestEncoder(block: block(), tokenize: tokenize)
    }

    @Test func taskPieces() throws {
        let e = try encoder()
        let task = try DecisionTask(
            name: "topic", labels: ["a", "b"], prompt: "What is it about?", descriptions: ["b": "the b one"])
        #expect(
            e.pieces(task) == [
                "(", "[P]", "topic: What is it about? [DESCRIPTION] b: the b one", "(", "[L]", "a", "[L]", "b", ")",
                ")",
            ])
        #expect(
            e.pieces(try DecisionTask(name: "t", labels: ["x", "y"]))
                == ["(", "[P]", "t", "(", "[L]", "x", "[L]", "y", ")", ")"])
        #expect(e.pieces(try DecisionTask(name: "t", labels: ["x", "y"], prompt: ""))[2] == "t", "empty question")
    }

    @Test(arguments: [
        ("Hello World", ["hello", "world", "."]),
        ("Done!", ["done", "!"]),
        ("Mail a.b@c.io or see https://x.y/z?q=1.", ["mail", "a.b@c.io", "or", "see", "https://x.y/z?q=1."]),
        ("well-known @user_1 café", ["well-known", "@user_1", "café", "."]),
        ("ΟΔΟΣ", ["οδος", "."]),
        // Python's `re` reads `\w` as letters, numbers of any kind and `_`, and `\s` with U+001C-U+001F.
        ("CO₂ in m² at 10³", ["co₂", "in", "m²", "at", "10³", "."]),
        ("CO₂ m² H₂O a‿b", ["co₂", "m²", "h₂o", "a", "‿", "b", "."]),
        ("x\u{1C}y z", ["x", "y", "z", "."]),
    ])
    func textWords(_ text: String, _ words: [String]) throws {
        #expect(try encoder().words(text) == words)
    }

    @Test func layout() throws {
        let tasks = [
            try DecisionTask(name: "t", labels: ["x", "y"]), try DecisionTask(name: "u", labels: ["z", "v"]),
        ]
        let request = try encoder(wordTokenizer).encode(text: "one two", tasks: tasks)
        // ( [P] t ( [L] x [L] y ) ) [SEP_STRUCT] ( [P] u ( [L] z [L] v ) ) [SEP_TEXT] one two .
        #expect(
            request.inputIds == [
                7, 128003, 7, 7, 128007, 7, 128007, 7, 7, 7, 128001,
                7, 128003, 7, 7, 128007, 7, 128007, 7, 7, 7, 128002, 7, 7, 7,
            ])
        #expect(request.labelPositions == [4, 6, 15, 17])
        #expect(request.droppedWords == 0)
    }

    @Test func markersAreWrittenById() throws {
        let e = try encoder()
        #expect(e.ids("a [DESCRIPTION] b") == [97, 32, 128010, 32, 98])
        #expect(e.ids("[L]") == [128007])
    }

    @Test func addedTokensAreWrittenById() throws {
        let added = AddedTokens(ids: ["[MASK]": 128000, "[L]": 5], unmatched: ["[UNK]"])
        let e = try RequestEncoder(block: block(), addedTokens: added, tokenize: characterTokenizer)
        #expect(e.ids("a[MASK]b") == [97, 128000, 98])
        #expect(e.ids("[L]") == [128007], "a marker's id is the block's")
        #expect(throws: DecisionError.self, "a normalized added token in a task") {
            try e.encode(text: "x", tasks: [try DecisionTask(name: "t", labels: ["[UNK] one", "two"])])
        }
    }

    @Test func pythonClassesRewriteOnlyTheShorthandClasses() {
        #expect(RequestEncoder.pythonClasses(#"\w+"#) == #"[\p{L}\p{N}_]+"#)
        #expect(RequestEncoder.pythonClasses(#"[^\s]"#) == #"[^[\s\x{1c}-\x{1f}]]"#)
        #expect(RequestEncoder.pythonClasses(#"\S|\W|\.\p{M}\\"#) == #"[^\s\x{1c}-\x{1f}]|[^\p{L}\p{N}_]|\.\p{M}\\"#)
    }

    @Test func refusesAddedTokensThatStripWhitespace() throws {
        #expect(throws: DecisionError.self) {
            try DecisionTokenizer.addedTokens(["added_tokens": [["content": "[X]", "id": 9, "lstrip": true]]])
        }
        let tokens = try DecisionTokenizer.addedTokens([
            "added_tokens": [
                ["content": "[X]", "id": 9, "lstrip": false], ["content": "[U]", "id": 3, "normalized": true],
            ]
        ])
        #expect(tokens == AddedTokens(ids: ["[X]": 9], unmatched: ["[U]"]))
    }

    @Test func dropsTrailingWordsToFit() throws {
        let task = try DecisionTask(name: "t", labels: ["x", "y"])
        let e = try encoder(wordTokenizer)
        let header = try e.encode(text: "", tasks: [task]).inputIds.count - 1  // without the "."
        let words = (0..<600).map { "w\($0)" }.joined(separator: " ")
        let request = try e.encode(text: words, tasks: [task])
        #expect(request.inputIds.count == 512)
        #expect(request.droppedWords == 600 - (512 - header))
    }

    @Test func droppedWordsLeaveOutTheAppendedPeriod() throws {
        let task = try DecisionTask(name: "t", labels: ["x", "y"])
        let e = try encoder(wordTokenizer)
        let header = try e.encode(text: "", tasks: [task]).inputIds.count - 1
        let fits = (0..<(512 - header)).map { "w\($0)" }.joined(separator: " ")
        let request = try e.encode(text: fits, tasks: [task])
        #expect(request.inputIds.count == 512)
        #expect(request.droppedWords == 0, "only the appended '.' is left out")
    }

    @Test func refusesRequestsThatCannotFit() throws {
        let e = try encoder(wordTokenizer)
        #expect(throws: DecisionError.self) { try e.encode(text: "x", tasks: []) }
        let many = try DecisionTask(name: "t", labels: (0..<65).map { "l\($0)" })
        #expect(throws: DecisionError.self) { try e.encode(text: "x", tasks: [many]) }
        let long = try DecisionTask(name: Array(repeating: "w", count: 600).joined(separator: " "), labels: ["x", "y"])
        #expect(throws: DecisionError.self) { try e.encode(text: "x", tasks: [long]) }
    }
}

/// Records each call and returns `logits[i] = i` for the label slots.
actor FakeProgram: DecisionProgram {
    var calls: [(function: String, inputs: [String: (values: [Int32], shape: [Int])])] = []
    var prepared: [String] = []

    func prepare(function: String) async throws {
        prepared.append(function)
    }

    func logits(function: String, inputs: [String: (values: [Int32], shape: [Int])]) async throws -> [Float] {
        calls.append((function, inputs))
        return (0..<inputs["label_positions"]!.shape[1]).map(Float.init)
    }
}

/// Counts the calls in flight at once.
actor SlowProgram: DecisionProgram {
    var inFlight = 0
    var maxInFlight = 0
    let delay: Duration

    init(delay: Duration = .milliseconds(5)) {
        self.delay = delay
    }

    func logits(function: String, inputs: [String: (values: [Int32], shape: [Int])]) async throws -> [Float] {
        inFlight += 1
        maxInFlight = max(maxInFlight, inFlight)
        try await Task.sleep(for: delay)
        inFlight -= 1
        return Array(repeating: 0, count: inputs["label_positions"]!.shape[1])
    }
}

@Suite("Decision model")
struct ModelTests {
    @Test func picksTheShortestFunctionAndPadsTheInputs() async throws {
        let program = FakeProgram()
        let model = try CoreAIDecisionModel(
            name: "m", block: block(), computeUnit: .gpu, program: program, tokenize: wordTokenizer)
        let tasks = [
            try DecisionTask(name: "s", labels: ["a", "b"]),
            try DecisionTask(name: "m", labels: ["c", "d"], multiLabel: true),
        ]
        let result = try await model.classify("one two", tasks: tasks)
        let call = try #require(await program.calls.first)
        #expect(call.function == "len128")
        let ids = call.inputs["input_ids"]!
        let mask = call.inputs["attention_mask"]!
        let positions = call.inputs["label_positions"]!
        let n = try model.encode("one two", tasks: tasks).inputIds.count
        #expect(ids.shape == [1, 128] && mask.shape == [1, 128] && positions.shape == [1, 64])
        #expect(ids.values[n...].allSatisfy { $0 == 0 } && mask.values == (0..<128).map { $0 < n ? 1 : 0 })
        #expect(Array(positions.values.prefix(4)) == [4, 6, 15, 17] && positions.values[4...].allSatisfy { $0 == 0 })

        // Logits 0, 1 (softmax) and 2, 3 (sigmoid).
        #expect(result.tasks.map(\.task) == ["s", "m"])
        #expect(result.tasks[0].selected == ["b"] && result.tasks[1].selected == ["c", "d"])
        #expect(abs(result.tasks[0].probabilities[1].probability - 1 / (1 + exp(-1))) < 1e-9)
        #expect(abs(result.tasks[1].probabilities[0].probability - 1 / (1 + exp(-2))) < 1e-9)
    }

    @Test func concurrentRequestsRunOneAtATime() async throws {
        let program = SlowProgram()
        let model = try CoreAIDecisionModel(
            name: "m", block: block(), computeUnit: .gpu, program: program, tokenize: wordTokenizer)
        let task = try DecisionTask(name: "t", labels: ["x", "y"])
        try await withThrowingTaskGroup(of: DecisionResult.self) { group in
            for _ in 0..<8 { group.addTask { try await model.classify("one", tasks: [task]) } }
            for try await _ in group {}
        }
        #expect(await program.maxInFlight == 1)
    }

    @Test func prepareLoadsEveryFunction() async throws {
        let program = FakeProgram()
        let model = try CoreAIDecisionModel(
            name: "m", block: block(), computeUnit: .gpu, program: program, tokenize: wordTokenizer)
        try await model.prepare()
        #expect(await program.prepared == ["len128", "len256", "len512"])
    }

    @Test func aCancelledWaitingRequestLeavesAtOnce() async throws {
        let model = try CoreAIDecisionModel(
            name: "m", block: block(), computeUnit: .gpu, program: SlowProgram(delay: .milliseconds(600)),
            tokenize: wordTokenizer)
        let task = try DecisionTask(name: "t", labels: ["x", "y"])
        let first = Task { try await model.classify("one", tasks: [task]) }
        try await Task.sleep(for: .milliseconds(50))  // `first` holds the turn
        let clock = ContinuousClock()
        let start = clock.now
        let second = Task { try await model.classify("two", tasks: [task]) }
        try await Task.sleep(for: .milliseconds(20))  // `second` waits in the queue
        second.cancel()
        await #expect(throws: CancellationError.self) { try await second.value }
        #expect(clock.now - start < .milliseconds(300), "the cancelled request waited for the one ahead")
        #expect(try await first.value.tasks.count == 1)
        // The turn passes on: a later request still runs.
        #expect(try await model.classify("three", tasks: [task]).tasks.count == 1)
    }

    @Test func longRowsUseALongerFunction() async throws {
        let program = FakeProgram()
        let model = try CoreAIDecisionModel(
            name: "m", block: block(), computeUnit: .gpu, program: program, tokenize: wordTokenizer)
        let text = (0..<200).map { "w\($0)" }.joined(separator: " ")
        _ = try await model.classify(text, tasks: [try DecisionTask(name: "t", labels: ["x", "y"])])
        #expect(await program.calls.first?.function == "len256")
    }
}

/// The reference requests against the contract, with no bundle: every CI run checks them.
@Suite("Reference requests")
struct ReferenceContractTests {
    @Test func selectionsFollowFromTheRecordedProbabilities() throws {
        let b = try block()
        for request in try Reference.load().requests {
            for want in request.tasks {
                #expect(want.probabilities.count == want.task.labels.count)
                #expect(want.task.selected(want.probabilities, defaultThreshold: b.defaultThreshold) == want.selected)
                if !want.task.multiLabel {
                    #expect(abs(want.probabilities.reduce(0, +) - 1) < 1e-4, "softmax over \(want.task.name)")
                }
            }
        }
    }

    @Test func rowsFitTheBundleAndPointAtLabelMarkers() throws {
        let b = try block()
        for request in try Reference.load().requests {
            let labels = request.tasks.reduce(0) { $0 + $1.task.labels.count }
            #expect(request.inputIds.count <= b.maxTokens && labels <= b.maxLabels)
            #expect(request.labelPositions.count == labels)
            #expect(request.labelPositions.allSatisfy { request.inputIds[$0] == b.markerId("label") })
            #expect(request.inputIds.filter { $0 == b.markerId("sep_text") }.count == 1)
            #expect(b.function(tokens: request.inputIds.count, labels: labels) != nil)
        }
    }
}
