// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser
import CoreAILanguageModels
import Foundation

extension ExpertStreamingOptions.ComputeUnit: ExpressibleByArgument {}
extension ExpertStreamingOptions.Policy: ExpressibleByArgument {}
extension ExpertStreamingOptions.SlotOrder: ExpressibleByArgument {}

/// Command-line options for a streaming mixture-of-experts program (one whose routed experts are
/// read from an `experts.safetensors` sidecar), shared by the tools that run one. They have no effect
/// on other models.
package struct ExpertStreamingArguments: ParsableArguments {
    /// An on/off switch value.
    package enum Switch: String, ExpressibleByArgument, Sendable {
        case on
        case off
    }

    @Option(
        name: .customLong("expert-cache-mb"),
        help: ArgumentHelp(
            "Streaming MoE: megabytes of host memory for experts beyond each layer's selected ones (0 reads "
                + "every other expert from storage when selected; default: 1024)")
    )
    package var cacheMB: Int = ExpertStreamingOptions.defaultCacheBytes >> 20

    @Option(
        name: .customLong("expert-policy"),
        help: ArgumentHelp("Streaming MoE: which expert a full cache evicts (default: lru)")
    )
    package var policy: ExpertStreamingOptions.Policy = .lru

    @Option(
        name: .customLong("prefetch"),
        help: ArgumentHelp(
            "Streaming MoE: read the experts the next layer's router predicts while a layer runs: on or off "
                + "(default: on; needs --expert-cache-mb above 0)")
    )
    package var prefetch: Switch = .on

    @Option(
        name: .customLong("expert-slot-order"),
        help: ArgumentHelp(
            "Streaming MoE: 'routed' passes a layer's experts in routing order; 'stable' keeps an expert "
                + "selected again at its input position, which saves its copy (default: routed)")
    )
    package var slotOrder: ExpertStreamingOptions.SlotOrder = .routed

    @Option(
        name: .customLong("expert-compute-unit"),
        help: ArgumentHelp("Streaming MoE: compute unit the program is compiled for (default: neural-engine)")
    )
    package var computeUnit: ExpertStreamingOptions.ComputeUnit = .neuralEngine

    @Flag(
        name: .customLong("expert-page-cache"),
        help: ArgumentHelp(
            "Streaming MoE: read experts through the file system cache (memory-mapped) instead of from storage")
    )
    package var pageCache: Bool = false

    @Option(
        name: .customLong("expert-input-sets"),
        help: ArgumentHelp(
            "Streaming MoE: sets of expert input buffers the layers take turns with; 0 gives each layer its "
                + "own, which keeps a layer's last experts in place but holds top_k experts per layer (default: 2)")
    )
    package var inputSets: Int = 2

    @Option(
        name: .customLong("expert-fill-ahead"),
        help: ArgumentHelp(
            "Streaming MoE: write the next layer's predicted experts into its inputs while a block runs, so only "
                + "mispredicted experts are copied between calls: on or off (default: on; needs --prefetch on, "
                + "--expert-cache-mb above 0 and 2 or more input sets; places experts as --expert-slot-order stable)")
    )
    package var fillAhead: Switch = .on

    package init() {}

    /// The options these arguments describe. Call it on arguments that passed ``validate()``.
    package var options: ExpertStreamingOptions {
        guard let cacheBytes = Self.bytes(megabytes: cacheMB) else {
            preconditionFailure("--expert-cache-mb \(cacheMB) is out of range; validate() refuses it")
        }
        return ExpertStreamingOptions(
            computeUnit: computeUnit, cacheBytes: cacheBytes, policy: policy, prefetch: prefetch == .on,
            slotOrder: slotOrder, bypassPageCache: !pageCache, inputSets: inputSets, fillAhead: fillAhead == .on)
    }

    /// The `--expert-*` and `--prefetch` options set to something other than their default, for a
    /// path that runs no streaming engine to refuse.
    package var givenFlags: [String] {
        // An instance built with `init()` holds no values until it is parsed: parse no arguments.
        guard let defaults = try? Self.parse([]) else { preconditionFailure("the defaults do not parse") }
        return [
            cacheMB != defaults.cacheMB ? "--expert-cache-mb" : nil,
            policy != defaults.policy ? "--expert-policy" : nil,
            prefetch != defaults.prefetch ? "--prefetch" : nil,
            slotOrder != defaults.slotOrder ? "--expert-slot-order" : nil,
            computeUnit != defaults.computeUnit ? "--expert-compute-unit" : nil,
            pageCache != defaults.pageCache ? "--expert-page-cache" : nil,
            inputSets != defaults.inputSets ? "--expert-input-sets" : nil,
            fillAhead != defaults.fillAhead ? "--expert-fill-ahead" : nil,
        ].compactMap { $0 }
    }

    /// `megabytes` in bytes, or nil when it is negative or the bytes do not fit in an `Int`.
    static func bytes(megabytes: Int) -> Int? {
        let (bytes, overflow) = megabytes.multipliedReportingOverflow(by: 1 << 20)
        return megabytes >= 0 && !overflow ? bytes : nil
    }

    package func validate() throws {
        guard Self.bytes(megabytes: cacheMB) != nil else {
            throw ValidationError("--expert-cache-mb must be between 0 and \(Int.max >> 20) (got \(cacheMB))")
        }
        do {
            try options.validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
