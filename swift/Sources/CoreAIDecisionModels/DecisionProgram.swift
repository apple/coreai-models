// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation

/// Runs one function of a decision model. `CoreAIDecisionProgram` runs Core AI; tests use fakes.
protocol DecisionProgram: Sendable {
    /// Runs `function` on int32 inputs and returns the float `logits`.
    func logits(function: String, inputs: [String: (values: [Int32], shape: [Int])]) async throws -> [Float]

    /// Loads `function` ahead of the first request that needs it.
    func prepare(function: String) async throws
}

extension DecisionProgram {
    func prepare(function: String) async throws {}
}

/// A `DecisionProgram` over a Core AI model specialized for one compute unit. Functions load on
/// first use.
actor CoreAIDecisionProgram: DecisionProgram {
    let url: URL
    let unit: DecisionComputeUnit
    private let model: AIModel
    private var functions: [String: InferenceFunction] = [:]

    init(url: URL, unit: DecisionComputeUnit) async throws {
        self.url = url
        self.unit = unit
        let kind: ComputeUnitKind
        switch unit {
        case .gpu: kind = .gpu
        case .neuralEngine: kind = .neuralEngine
        }
        do {
            model = try await AIModel(contentsOf: url, options: SpecializationOptions(preferredComputeUnitKind: kind))
        } catch {
            throw DecisionError.programFailed(
                "\(url.lastPathComponent) failed to load on \(unit.rawValue): \(error.localizedDescription)")
        }
    }

    /// Loads `function` ahead of the first request that needs it.
    func prepare(function name: String) throws {
        _ = try function(named: name)
    }

    func logits(function name: String, inputs: [String: (values: [Int32], shape: [Int])]) async throws -> [Float] {
        let fn = try function(named: name)
        let descriptor = fn.descriptor
        var arrays: [String: NDArray] = [:]
        for (key, input) in inputs {
            guard case .ndArray(let declared) = descriptor.inputDescriptor(of: key) else {
                throw DecisionError.programFailed(
                    "\(url.lastPathComponent)/\(name) has no input '\(key)' (inputs: \(descriptor.inputNames))")
            }
            var array = NDArray(descriptor: declared)
            guard array.shape == input.shape, array.scalarType == .int32 else {
                throw DecisionError.programFailed(
                    "\(url.lastPathComponent)/\(name) takes \(key) as \(array.scalarType)\(array.shape), not int32\(input.shape)"
                )
            }
            fillNDArray(&array, as: Int32.self, count: input.values.count) { input.values[$0] }
            arrays[key] = array
        }
        var outputs: InferenceFunction.Outputs
        do {
            outputs = try await fn.run(inputs: arrays)
        } catch {
            throw DecisionError.programFailed(
                "\(url.lastPathComponent)/\(name) failed on \(unit.rawValue): \(error.localizedDescription)")
        }
        guard let logits = outputs.remove(DecisionBlock.outputName)?.ndArray else {
            throw DecisionError.programFailed(
                "\(url.lastPathComponent)/\(name) returned no '\(DecisionBlock.outputName)'")
        }
        return flattenAsFloat(logits)
    }

    private func function(named name: String) throws -> InferenceFunction {
        if let fn = functions[name] { return fn }
        let loaded: InferenceFunction?
        do {
            loaded = try model.loadFunction(named: name)
        } catch {
            throw DecisionError.programFailed(
                "\(url.lastPathComponent)/\(name) failed to load on \(unit.rawValue): \(error.localizedDescription)")
        }
        guard let fn = loaded else {
            throw DecisionError.programFailed(
                "\(url.lastPathComponent) has no function '\(name)' (functions: \(model.functionNames.sorted()))")
        }
        functions[name] = fn
        return fn
    }
}
