// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation
import Tokenizers

/// Runs a `kind: "decision"` bundle (GLiNER2.5-Decide): a text and named tasks in, a probability
/// for every label out, in one model call.
///
/// The model loads in `init`; each function (token length) loads on the first request that needs
/// it. Requests run one at a time, in the order they are made.
public actor CoreAIDecisionModel {
    /// The bundle's `name`.
    public nonisolated let name: String
    /// The compute unit the model runs on.
    public nonisolated let computeUnit: DecisionComputeUnit
    /// The most tokens one request can take; longer texts drop trailing words.
    public nonisolated let maxTokens: Int
    /// The most labels one request can have, over all its tasks.
    public nonisolated let maxLabels: Int

    private let block: DecisionBlock
    private let encoder: RequestEncoder
    private let program: any DecisionProgram
    /// The last request made; the next one waits for it.
    private var lastRequest: Task<Void, Never>?

    /// Reads and checks the bundle at `url`, loads its tokenizer and loads the model.
    ///
    /// - Parameter computeUnit: The compute unit, one of the bundle's `compute_units`; the default
    ///   is the first (`gpu` for a macOS bundle, `neural_engine` for an iOS bundle).
    /// - Throws: `ModelBundle.BundleError` for a missing or invalid bundle, `DecisionError` for a
    ///   `decision` block that breaks the contract, a compute unit the bundle does not list, or a
    ///   tokenizer or a model that fails to load.
    public init(resourcesAt url: URL, computeUnit: DecisionComputeUnit? = nil) async throws {
        let bundle = try DecisionBundle(at: url)
        try bundle.bundle.validateModelAssets()
        let (tokenizer, addedTokens) = try DecisionTokenizer.load(from: bundle.tokenizerURL)
        let unit = try bundle.block.computeUnit(computeUnit)
        let program = try await CoreAIDecisionProgram(url: bundle.modelURL, unit: unit)
        try self.init(
            name: bundle.bundle.name, block: bundle.block, computeUnit: unit, program: program,
            addedTokens: addedTokens, tokenize: { tokenizer.encode(text: $0, addSpecialTokens: false) })
    }

    /// A model over `block` with logits from `program` and token ids from `tokenize`.
    init(
        name: String, block: DecisionBlock, computeUnit: DecisionComputeUnit, program: any DecisionProgram,
        addedTokens: AddedTokens = AddedTokens(), tokenize: @escaping RequestEncoder.Tokenize
    ) throws {
        self.name = name
        self.computeUnit = computeUnit
        self.maxTokens = block.maxTokens
        self.maxLabels = block.maxLabels
        self.block = block
        self.encoder = try RequestEncoder(block: block, addedTokens: addedTokens, tokenize: tokenize)
        self.program = program
    }

    /// Loads every function now, so no request pays for loading one.
    public func prepare() async throws {
        for function in block.functions { try await program.prepare(function: function.function) }
    }

    /// Runs one request: every task's label probabilities and selected labels, in task order.
    ///
    /// A text too long for the longest function drops trailing words; `droppedWords` counts them.
    ///
    /// - Throws: `DecisionError.requestTooLarge` for no tasks, more labels than the bundle holds,
    ///   or tasks that alone take more than `maxTokens`; `DecisionError.programFailed`.
    public func classify(_ text: String, tasks: [DecisionTask]) async throws -> DecisionResult {
        // An actor runs another call while one awaits the model, so chain the requests.
        let previous = lastRequest
        let request = Task { () async throws -> DecisionResult in
            await previous?.value
            try Task.checkCancellation()
            return try await self.run(text, tasks: tasks)
        }
        lastRequest = Task { _ = try? await request.value }
        return try await withTaskCancellationHandler {
            try await request.value
        } onCancel: {
            request.cancel()
        }
    }

    /// The body of `classify(_:tasks:)`.
    private func run(_ text: String, tasks: [DecisionTask]) async throws -> DecisionResult {
        let request = try encoder.encode(text: text, tasks: tasks)
        let logits = try await self.logits(request)
        var results: [DecisionTaskResult] = []
        var start = 0
        for task in tasks {
            let slice = logits[start..<start + task.labels.count]
            start += task.labels.count
            guard slice.allSatisfy(\.isFinite) else {
                throw DecisionError.programFailed("non-finite logits for task '\(task.name)'")
            }
            let probabilities = task.probabilities(slice, activation: block.activation)
            results.append(
                DecisionTaskResult(
                    task: task.name,
                    selected: task.selected(probabilities, defaultThreshold: block.defaultThreshold),
                    probabilities: Array(zip(task.labels, probabilities)).map { ($0.0, $0.1) }))
        }
        return DecisionResult(tasks: results, droppedWords: request.droppedWords)
    }

    /// The label logits of an encoded request, in request order (C3).
    func logits(_ request: EncodedRequest) async throws -> [Float] {
        let n = request.inputIds.count
        let k = request.labelPositions.count
        guard let function = block.function(tokens: n, labels: k) else {
            throw DecisionError.requestTooLarge("\(n) tokens and \(k) labels fit no function")
        }
        let length = function.length
        let pad = Int32(block.text.padTokenId)
        let ids = request.inputIds.map(Int32.init) + Array(repeating: pad, count: length - n)
        let mask = Array(repeating: Int32(1), count: n) + Array(repeating: 0, count: length - n)
        let positions = request.labelPositions.map(Int32.init) + Array(repeating: 0, count: function.labels - k)
        let logits = try await program.logits(
            function: function.function,
            inputs: [
                "input_ids": (ids, [1, length]),
                "attention_mask": (mask, [1, length]),
                "label_positions": (positions, [1, function.labels]),
            ])
        guard logits.count >= k else {
            throw DecisionError.programFailed("\(function.function) returned \(logits.count) logits for \(k) labels")
        }
        return Array(logits.prefix(k))
    }

    /// The token row and label positions of a request, for inspection.
    public nonisolated func encode(_ text: String, tasks: [DecisionTask]) throws -> (
        inputIds: [Int], labelPositions: [Int], droppedWords: Int
    ) {
        let request = try encoder.encode(text: text, tasks: tasks)
        return (request.inputIds, request.labelPositions, request.droppedWords)
    }
}
