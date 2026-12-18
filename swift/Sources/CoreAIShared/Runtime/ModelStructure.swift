// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import Foundation

// MARK: - Model Structure Detection

/// Well-known graph function names used for structure detection.
public enum GraphNames {
    public static let main = "main"
    public static let loadEmbeddings = "load_embeddings"
    public static let extendPrefix = "extend"
    // Multi-function segmenter (lite SAM3 export for iOS).
    public static let imageEncode = "image_encode"
    public static let textEncode = "text_encode"
    public static let detect = "detect"
    // Video segmenter (SAM3 video export). Shares the three names above with the
    // image segmenter. The following are unique to video.
    public static let trackerEncode = "tracker_encode"
    public static let trackerStep = "tracker_step"
    public static let memoryEncode = "memory_encode"
    public static let trackerMaskInit = "tracker_mask_init"
}

/// Represents the detected structure of a Core AI model.
///
/// Model structure determines which inference engine variant should be used:
/// - `chunkedStatic`: Uses static-shape `StaticShapeEngine`
/// - `dynamic`: Uses `CoreAISequentialEngine` or `CoreAIPipelinedEngine`
/// - `multiFunctionSegmenter`: Uses `CoreAISegmentationEngine` against an asset
///   with `image_encode` / `text_encode` / `detect` graphs (e.g. optimized SAM3).
public enum ModelStructure: Equatable, Sendable, CustomStringConvertible {
    /// Chunked static model with fixed batch size for static-shape execution.
    /// Identified by presence of `extend_*` and `load_embeddings` functions.
    case chunkedStatic(batchSize: Int)

    /// Dynamic model with single `main` function for GPU/CPU inference.
    case dynamic

    /// Three-function segmenter targeting iOS.
    /// Identified by presence of `image_encode`, `text_encode`, and `detect` graphs.
    case multiFunctionSegmenter

    /// Seven-function SAM3 video segmenter.
    /// Identified by `tracker_step`, which is unique to this export.
    case videoSegmenter

    public var description: String {
        switch self {
        case .chunkedStatic(let batchSize):
            return "chunkedStatic(batchSize: \(batchSize))"
        case .dynamic:
            return "dynamic"
        case .multiFunctionSegmenter:
            return "multiFunctionSegmenter"
        case .videoSegmenter:
            return "videoSegmenter"
        }
    }

    /// The preferred device for this model structure.
    ///
    /// - `chunkedStatic` → NeuralEngine
    /// - `dynamic` → GPU
    /// - `multiFunctionSegmenter` → NeuralEngine
    /// - `videoSegmenter` → GPU
    public var preferredDevice: String {
        switch self {
        case .chunkedStatic, .multiFunctionSegmenter:
            return "NeuralEngine"
        case .dynamic, .videoSegmenter:
            return "GPU"
        }
    }

    /// Returns `SpecializationOptions` derived from the model structure.
    ///
    /// - `chunkedStatic` → prefer `.neuralEngine`
    /// - `dynamic` → prefer `.gpu` + `expectFrequentReshapes`
    /// - `multiFunctionSegmenter` → prefer `.neuralEngine`
    /// - `videoSegmenter` → prefer `.gpu`, with static shapes
    public var specializationOptions: SpecializationOptions {
        switch self {
        case .chunkedStatic, .multiFunctionSegmenter:
            return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .dynamic:
            var opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
            opts.expectFrequentReshapes = true
            return opts
        case .videoSegmenter:
            // TODO: the optimized export will need different specialization options.
            return SpecializationOptions(preferredComputeUnitKind: .gpu)
        }
    }
}

// MARK: - Prepared Asset Container

/// Container holding a pre-loaded model asset with detected structure.
///
/// This struct is passed to engine initializers to avoid double-loading the model.
/// The `AIModel` is already loaded and JIT-compiled, so engines can
/// directly use it without repeating the expensive loading process.
///
/// ## Usage
/// ```swift
/// let asset = try await PreparedModelAsset.prepare(at: modelURL)
/// // Pass asset.model directly to engine
/// ```
///
/// ## Thread Safety
/// `PreparedModelAsset` is `Sendable` and can be safely shared across actor boundaries.
/// The underlying `AIModel` is thread-safe for read access.
public struct PreparedModel: Sendable {
    /// The pre-loaded and JIT-compiled model.
    public let model: AIModel

    /// Detected model structure (chunked/static vs dynamic).
    public let structure: ModelStructure

    /// The on-disk size of the asset's files, or nil if it can't be read.
    public let weightBytes: Int?

    // MARK: - Cache Inspection

    /// Enumerates the Core AI model asset(s) reachable from `url`.
    ///
    /// A model directory contains one or more Core AI models alongside
    /// other files (tokenizer, metadata); we can't assume specific component filenames, so scan
    /// the directory for every Core AI model. If `url` is itself a Core AI model, it is
    /// returned as the sole component. This filename-agnostic approach stays correct as new model
    /// families add differently-named components.
    ///
    /// - Parameter url: Either a bundle directory containing asset components, or a single asset.
    /// - Returns: The asset URLs to operate on, sorted for stable output. Empty only if `url` is a
    ///   directory with no asset components.
    public static func modelAssetURLs(at url: URL) throws -> [URL] {
        // A path that's itself a valid model IS the asset (asset bundles are themselves
        // directories, so this must be checked before treating `url` as a container to scan).
        if AIModelAsset.isValid(at: url) {
            return [url]
        }
        let entries = try FileManager.default.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: nil
        )
        return
            entries
            .filter { AIModelAsset.isValid(at: $0) }
            .sorted { $0.path < $1.path }
    }

    /// Clears the Core AI specialization cache for every model asset reachable from `url`,
    /// forcing re-specialization on the next load.
    ///
    /// Discovers components via ``modelAssetURLs(at:)`` — pass either a bundle directory or a
    /// single asset. Used by CLI tools implementing `--clear-coreai-cache`.
    ///
    /// - Parameter url: A bundle directory containing asset components, or a single asset.
    /// - Returns: The asset URLs whose cache entries were cleared.
    @discardableResult
    public static func clearCache(at url: URL) throws -> [URL] {
        let assetURLs = try modelAssetURLs(at: url)
        for assetURL in assetURLs {
            try AIModelCache.default.deleteEntries(for: assetURL)
        }
        return assetURLs
    }

    /// Reports whether the default Core AI cache already holds a specialized asset for `url`
    /// under the given `options`.
    ///
    /// This only inspects the cache via `AIModelCache.model(for:options:)`; it never triggers
    /// specialization. Returns `false` if no entry exists, or if an entry exists but fails to load.
    ///
    /// - Important: `options` must match the options the loader will use for `url`, otherwise a
    ///   real cached specialization won't be found. Callers that load via `prepare(at:)` should use
    ///   the ``isCached(at:)`` overload; callers that load via `AIModel(contentsOf:)` or a custom
    ///   `SpecializationOptions` must pass the same value here.
    public static func isCached(at url: URL, options: SpecializationOptions) -> Bool {
        do {
            return try AIModelCache.default.model(for: url, options: options) != nil
        } catch {
            return false
        }
    }

    /// Reports whether the default Core AI cache already holds a specialized asset for `url`,
    /// using the same structure-derived `SpecializationOptions` that ``prepare(at:)`` uses.
    ///
    /// Use this only for models loaded through ``prepare(at:)``. For other loaders, use
    /// ``isCached(at:options:)`` with the matching options.
    public static func isCached(at url: URL) -> Bool {
        let options = probeStructure(at: url).specializationOptions
        return isCached(at: url, options: options)
    }

    // MARK: - Model Preparation

    /// Prepares a Core AI model by loading via `AIModel` and detecting its structure.
    ///
    /// Specialization options are derived automatically from the detected model structure:
    /// dynamic models prefer GPU with frequent reshapes; chunked-static models prefer Neural Engine.
    ///
    /// - Parameters:
    ///   - url: URL to the Core AI model
    /// - Returns: Prepared asset with compiled library and detected structure
    /// - Throws: Error from `AIModel` if loading or specialization fails
    public static func prepare(
        at url: URL,
        computeUnitOverride: ComputeUnitKind? = nil
    ) async throws -> PreparedModel {
        CLILogger.log("PreparedModelAsset: Preparing \(url.lastPathComponent)")

        // Probe structure before specializing so we can pick the right compute-unit preference.
        let probedStructure = probeStructure(at: url)
        CLILogger.log("  - Probed structure: \(probedStructure.description)")

        var options = probedStructure.specializationOptions
        if let computeUnitOverride {
            options = SpecializationOptions(preferredComputeUnitKind: computeUnitOverride)
            CLILogger.log("  - Compute-unit override: \(computeUnitOverride)")
        }
        CLILogger.log(
            "  - SpecializationOptions preferred=\(String(describing: options.preferredComputeUnitKind)) "
                + "allowed=\(options.allowedComputeUnitKinds) reshapes=\(options.expectFrequentReshapes)")
        let model = try await AIModel(contentsOf: url, options: options)
        CLILogger.log("  - Loaded \(model.functionNames.count) graphs")

        // Re-detect from compiled library — source of truth, should match the probe.
        let structure = detectStructure(from: model.functionNames)

        return PreparedModel(
            model: model,
            structure: structure,
            weightBytes: url.recursiveFileSizeInBytes()
        )
    }

    // MARK: - Structure Probing (pre-specialization)

    /// Probes model structure via `AIModelAsset.summary()` without triggering specialization.
    private static func probeStructure(at url: URL) -> ModelStructure {
        do {
            let asset = try AIModelAsset(contentsOf: url)
            if let summary = try asset.summary(includingStatistics: false) {
                let names = summary.functions.map(\.name)
                if !names.isEmpty {
                    CLILogger.log("  - Probe (summary): \(names.count) functions")
                    return detectStructure(from: names)
                }
            }
            CLILogger.log("  - Probe (summary) returned empty; defaulting to .dynamic")
        } catch {
            CLILogger.log("  - Probe (summary) failed: \(error); defaulting to .dynamic")
        }
        return .dynamic
    }

    /// Detects model structure from graph names.
    ///
    /// Shared implementation used by both fast paths (AIModel) and source path (ModelAsset).
    private static func detectStructure(from graphNames: [String]) -> ModelStructure {
        let graphSet = Set(graphNames)

        // Static-shape model (chunked/static)
        let extendFunctions = graphNames.filter { $0.hasPrefix(GraphNames.extendPrefix) }
        if !extendFunctions.isEmpty && graphSet.contains(GraphNames.loadEmbeddings) {
            let batchSize = extractBatchSize(from: extendFunctions.first!) ?? 1
            return .chunkedStatic(batchSize: batchSize)
        }

        // Checked before the image segmenter below.
        if graphSet.contains(GraphNames.trackerStep) {
            return .videoSegmenter
        }

        // Multi-function segmenter (e.g. optimized SAM3 — image_encode / text_encode / detect).
        // Targets neuralEngine; checked before the `main` fallback because some asset variants ship
        // a thin `main` graph alongside the trio.
        if graphSet.contains(GraphNames.imageEncode)
            && graphSet.contains(GraphNames.textEncode)
            && graphSet.contains(GraphNames.detect)
        {
            return .multiFunctionSegmenter
        }

        // GPU model (dynamic)
        if graphSet.contains(GraphNames.main) {
            return .dynamic
        }

        // Unknown - default to GPU dynamic
        CLILogger.log("  - Warning: Unknown model structure, defaulting to GPU dynamic")
        return .dynamic
    }

    // MARK: - Private Helpers

    /// Extracts batch size from extend function name (e.g., `extend_512_8` → 8).
    private static func extractBatchSize(from functionName: String) -> Int? {
        let parts = functionName.split(separator: "_")
        guard parts.count >= 3 else { return nil }
        // Index 2 is the batch size: extend_<context>_<batch>
        return Int(parts[2])
    }
}
