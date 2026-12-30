// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// One decision: a name, its labels and how they are scored.
///
/// A single-label task picks its most probable label (softmax across the labels). A multi-label
/// task scores each label on its own (sigmoid) and selects every label at or above `threshold`,
/// or its most probable label when none is.
public struct DecisionTask: Sendable, Equatable, Hashable {
    /// The task name; it is part of the prompt the model reads.
    public private(set) var name: String
    /// The labels, in the order their probabilities are returned.
    public private(set) var labels: [String]
    public private(set) var multiLabel: Bool
    /// An optional question; the prompt becomes `"<name>: <prompt>"`.
    public private(set) var prompt: String?
    /// Optional label descriptions, written in label order.
    public private(set) var descriptions: [String: String]
    /// The selection threshold of a multi-label task; `nil` uses the bundle's default.
    public private(set) var threshold: Double?

    /// - Throws: `DecisionError.invalidTask` for fewer than two labels, a repeated label, a description of a
    ///   label the task does not have, a threshold on a single-label task, or a threshold outside
    ///   [0, 1].
    public init(
        name: String,
        labels: [String],
        multiLabel: Bool = false,
        prompt: String? = nil,
        descriptions: [String: String] = [:],
        threshold: Double? = nil
    ) throws {
        // One label has a fixed answer: softmax gives it 1, and a multi-label task selects it anyway.
        guard labels.count >= 2 else { throw DecisionError.invalidTask("task '\(name)' needs at least two labels") }
        guard Set(labels).count == labels.count else {
            throw DecisionError.invalidTask("task '\(name)' repeats a label")
        }
        let unknown = Set(descriptions.keys).subtracting(labels)
        guard unknown.isEmpty else {
            throw DecisionError.invalidTask("task '\(name)' describes unknown labels \(unknown.sorted())")
        }
        if threshold != nil && !multiLabel {
            throw DecisionError.invalidTask(
                "task '\(name)' sets a threshold but is single-label; thresholds apply to multi-label tasks")
        }
        if let threshold, !(0...1).contains(threshold) {
            throw DecisionError.invalidTask("task '\(name)' threshold \(threshold) is not in [0, 1]")
        }
        self.name = name
        self.labels = labels
        self.multiLabel = multiLabel
        self.prompt = prompt
        self.descriptions = descriptions
        self.threshold = threshold
    }
}

/// A task's selected labels and the probability of each of its labels.
public struct DecisionTaskResult: Sendable, Equatable {
    public var task: String
    /// The selected labels, in label order.
    public var selected: [String]
    /// The probability of each label, in label order.
    public var probabilities: [(label: String, probability: Double)]

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.task == rhs.task && lhs.selected == rhs.selected
            && lhs.probabilities.elementsEqual(rhs.probabilities) { $0 == $1 }
    }
}

/// One request's results, in task order.
public struct DecisionResult: Sendable, Equatable {
    public var tasks: [DecisionTaskResult]
    /// Trailing text words left out so the request fits the longest function.
    public var droppedWords: Int
}

// MARK: - Probabilities (C4)

extension DecisionTask {
    /// Per-label probabilities from this task's logits.
    func probabilities(_ logits: ArraySlice<Float>, activation: DecisionBlock.Activations) -> [Double] {
        let values = logits.map(Double.init)
        switch multiLabel ? activation.multiLabel : activation.singleLabel {
        case .softmax:
            let top = values.max()!
            let exps = values.map { exp($0 - top) }
            let sum = exps.reduce(0, +)
            return exps.map { $0 / sum }
        case .sigmoid:
            return values.map { $0 >= 0 ? 1 / (1 + exp(-$0)) : exp($0) / (1 + exp($0)) }
        }
    }

    /// The selected labels for `probabilities` (C4).
    func selected(_ probabilities: [Double], defaultThreshold: Double) -> [String] {
        let best = probabilities.indices.max { probabilities[$0] < probabilities[$1] }!
        guard multiLabel else { return [labels[best]] }
        let threshold = self.threshold ?? defaultThreshold
        let chosen = zip(labels, probabilities).filter { $0.1 >= threshold }.map(\.0)
        return chosen.isEmpty ? [labels[best]] : chosen
    }
}

// MARK: - JSON

extension DecisionTask: Decodable {
    enum CodingKeys: String, CodingKey {
        case name, labels, prompt, descriptions, threshold
        case multiLabel = "multi_label"
    }

    private struct AnyKey: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    /// Decodes `{"name", "labels", "multi_label"?, "prompt"?, "descriptions"?, "threshold"?}`;
    /// any other key is refused.
    public init(from decoder: Decoder) throws {
        let known = Set(["name", "labels", "multi_label", "prompt", "descriptions", "threshold"])
        let unknown = try decoder.container(keyedBy: AnyKey.self).allKeys.map(\.stringValue)
            .filter { !known.contains($0) }
        guard unknown.isEmpty else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: decoder.codingPath,
                    debugDescription: "unsupported task keys \(unknown.sorted()); known: \(known.sorted())"))
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        do {
            try self.init(
                name: c.decode(String.self, forKey: .name),
                labels: c.decode([String].self, forKey: .labels),
                multiLabel: c.decodeIfPresent(Bool.self, forKey: .multiLabel) ?? false,
                prompt: c.decodeIfPresent(String.self, forKey: .prompt),
                descriptions: c.decodeIfPresent([String: String].self, forKey: .descriptions) ?? [:],
                threshold: c.decodeIfPresent(Double.self, forKey: .threshold))
        } catch let error as DecisionError {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }
}
