// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAIShared
import Foundation

// The reader for `kind: "decision"` bundles: `python/src/coreai_models/decision/contract.py`
// C1-C6. Keys this runtime does not read are ignored; a `format`, activation or compute unit it
// does not know is refused (C6).

/// A `kind: "decision"` bundle: the common `ModelBundle` plus the decoded `decision` block.
struct DecisionBundle: Sendable {
    let bundle: ModelBundle
    let block: DecisionBlock

    /// Reads `metadata.json` from the bundle directory at `url`.
    ///
    /// - Throws: `ModelBundle.BundleError` for a missing or malformed `metadata.json` or another
    ///   kind, `DecisionError.invalidMetadata` when the `decision` block breaks the contract.
    init(at url: URL) throws {
        try self.init(bundle: ModelBundle(at: url))
    }

    init(bundle: ModelBundle) throws {
        guard bundle.kind == .decision else {
            throw ModelBundle.BundleError.kindMismatch(expected: .decision, got: bundle.kind)
        }
        guard bundle.assets[DecisionBlock.modelAsset] != nil else {
            throw DecisionError.invalidMetadata("assets has no '\(DecisionBlock.modelAsset)'")
        }
        self.bundle = bundle
        self.block = try DecisionBlock(metadata: bundle.raw)
    }

    /// The bundled tokenizer folder.
    var tokenizerURL: URL { bundle.bundlePath.appending(path: "tokenizer") }

    /// The model asset.
    var modelURL: URL { get throws { try bundle.requireModelURL(for: DecisionBlock.modelAsset) } }
}

/// The compute units a bundle names (C2).
public enum DecisionComputeUnit: String, Sendable, CaseIterable, Decodable {
    case gpu
    case neuralEngine = "neural_engine"
}

/// The probability function applied to a task's logits (C4).
enum Activation: String, Sendable, Decodable {
    case softmax
    case sigmoid
}

/// The `decision` block (C2).
struct DecisionBlock: Sendable, Equatable {
    /// A batch-1 function: `length` tokens and `labels` label slots.
    struct Function: Sendable, Equatable, Decodable {
        var function: String
        var length: Int
        var labels: Int
    }

    /// The `text` rules (C5).
    struct Text: Sendable, Equatable, Decodable {
        var padTokenId: Int
        var appendPeriod: Bool
        var lowercaseWords: Bool
        var wordPattern: String

        enum CodingKeys: String, CodingKey {
            case padTokenId = "pad_token_id"
            case appendPeriod = "append_period"
            case lowercaseWords = "lowercase_words"
            case wordPattern = "word_pattern"
        }
    }

    /// A marker token: its text and its id.
    struct Marker: Sendable, Equatable, Decodable {
        var text: String
        var id: Int
    }

    /// The activation of single-label and multi-label tasks (`activation.single_label`,
    /// `activation.multi_label`); `init(raw:)` reads and checks the keys.
    struct Activations: Sendable, Equatable {
        var singleLabel: Activation
        var multiLabel: Activation
    }

    static let modelAsset = "model"
    static let format = "gliner2"
    static let inputNames = ["input_ids", "attention_mask", "label_positions"]
    static let outputName = "logits"
    static let markerRoles = ["prompt", "label", "description", "sep_struct", "sep_text"]

    var computePrecision: String
    var computeUnits: [DecisionComputeUnit]
    /// Sorted by `length`, shortest first.
    var functions: [Function]
    var text: Text
    /// Marker by role (`prompt`, `label`, `description`, `sep_struct`, `sep_text`).
    var markers: [String: Marker]
    var activation: Activations
    var defaultThreshold: Double

    /// The longest function's token length.
    var maxTokens: Int { functions.last!.length }
    /// The most label slots any function has.
    var maxLabels: Int { functions.map(\.labels).max()! }

    /// The id of the marker with `role`; the block is validated to have every role.
    func markerId(_ role: String) -> Int { markers[role]!.id }

    /// Decodes and validates the `decision` block of `metadata`.
    init(metadata: Data) throws {
        struct Envelope: Decodable { let decision: Raw? }
        let raw: Raw?
        do {
            raw = try JSONDecoder().decode(Envelope.self, from: metadata).decision
        } catch let error as DecisionError {
            throw error
        } catch {
            throw DecisionError.invalidMetadata("malformed decision block: \(error)")
        }
        guard let raw else { throw DecisionError.invalidMetadata("metadata.json has no 'decision' block") }
        try self.init(raw: raw)
    }

    /// The block as written, before validation.
    struct Raw: Decodable {
        var format: String
        var computePrecision: String
        var computeUnits: [String]
        var inputs: [String: String]
        var outputs: [String: String]
        var functions: [Function]
        var text: Text
        var markers: [String: Marker]
        var activation: [String: String]
        var defaultThreshold: Double

        enum CodingKeys: String, CodingKey {
            case format, inputs, outputs, functions, text, markers, activation
            case computePrecision = "compute_precision"
            case computeUnits = "compute_units"
            case defaultThreshold = "default_threshold"
        }
    }

    init(raw: Raw) throws {
        var problems: [String] = []
        if raw.format != Self.format { problems.append("unknown format '\(raw.format)'") }
        let units = raw.computeUnits.compactMap(DecisionComputeUnit.init(rawValue:))
        if units.isEmpty || units.count != raw.computeUnits.count {
            problems.append("compute_units \(raw.computeUnits) must be a non-empty list of gpu, neural_engine")
        }
        if !["float16", "float32"].contains(raw.computePrecision) {
            problems.append("compute_precision '\(raw.computePrecision)' is not float16 or float32")
        }
        if units.contains(.neuralEngine) && raw.computePrecision != "float16" {
            problems.append("a neural_engine bundle computes in float16, not \(raw.computePrecision)")
        }
        let missingInputs = Self.inputNames.filter { raw.inputs[$0] == nil }
        if !missingInputs.isEmpty { problems.append("inputs lacks \(missingInputs)") }
        if raw.outputs[Self.outputName] == nil { problems.append("outputs lacks '\(Self.outputName)'") }
        if raw.functions.isEmpty { problems.append("functions must be a non-empty array") }
        if Set(raw.functions.map(\.function)).count != raw.functions.count {
            problems.append("duplicate function names \(raw.functions.map(\.function))")
        }
        for f in raw.functions where !(0 < f.labels && f.labels <= f.length) {
            problems.append("function \(f.function) needs 0 < labels <= length")
        }
        let ids =
            [("text.pad_token_id", raw.text.padTokenId)] + raw.markers.map { ("markers.\($0.key).id", $0.value.id) }
        for (key, id) in ids where !(0...Int(Int32.max)).contains(id) {
            problems.append("\(key) \(id) is not a valid int32 token id")
        }
        let markerTexts = raw.markers.values.map(\.text)
        if markerTexts.contains("") { problems.append("a marker has empty text") }
        if Set(markerTexts).count != markerTexts.count {
            problems.append("two markers share a text: \(markerTexts.sorted())")
        }
        let missingMarkers = Self.markerRoles.filter { raw.markers[$0] == nil }
        if !missingMarkers.isEmpty { problems.append("markers lacks \(missingMarkers)") }
        var activations: [String: Activation] = [:]
        for key in ["single_label", "multi_label"] {
            if let value = raw.activation[key].flatMap(Activation.init(rawValue:)) {
                activations[key] = value
            } else {
                problems.append("activation.\(key) '\(raw.activation[key] ?? "nil")' is not softmax or sigmoid")
            }
        }
        if !(0...1).contains(raw.defaultThreshold) {
            problems.append("default_threshold \(raw.defaultThreshold) is not in [0, 1]")
        }
        do {
            _ = try NSRegularExpression(pattern: raw.text.wordPattern, options: [.caseInsensitive])
        } catch {
            problems.append("text.word_pattern is not a valid regular expression")
        }
        guard problems.isEmpty else {
            throw DecisionError.invalidMetadata(problems.joined(separator: "; "))
        }
        computePrecision = raw.computePrecision
        computeUnits = units
        functions = raw.functions.sorted { $0.length < $1.length }
        text = raw.text
        markers = raw.markers
        activation = Activations(singleLabel: activations["single_label"]!, multiLabel: activations["multi_label"]!)
        defaultThreshold = raw.defaultThreshold
    }

    /// `requested`, or the bundle's first compute unit when it is `nil`.
    ///
    /// - Throws: `DecisionError.unsupportedComputeUnit` for a unit `compute_units` does not list:
    ///   each bundle's program is laid out for its own units.
    func computeUnit(_ requested: DecisionComputeUnit?) throws -> DecisionComputeUnit {
        guard let requested else { return computeUnits[0] }
        guard computeUnits.contains(requested) else {
            throw DecisionError.unsupportedComputeUnit(
                "the bundle runs on \(computeUnits.map(\.rawValue)), not \(requested.rawValue)")
        }
        return requested
    }

    /// The shortest function that holds `tokens` tokens and `labels` labels (C3).
    func function(tokens: Int, labels: Int) -> Function? {
        functions.first { $0.length >= tokens && $0.labels >= labels }
    }
}
