// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import ArgumentParser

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
    package var cacheMB: Int = 1024

    @Option(
        name: .customLong("expert-policy"),
        help: ArgumentHelp("Streaming MoE: which expert a full cache evicts: lru or lfu (default: lru)")
    )
    package var policy: String = "lru"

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
    package var slotOrder: String = "routed"

    @Option(
        name: .customLong("expert-compute-unit"),
        help: ArgumentHelp(
            "Streaming MoE: compute unit the program is compiled for: neural-engine, gpu or cpu "
                + "(default: neural-engine)")
    )
    package var computeUnit: String = "neural-engine"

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

    /// The arguments of
    /// `ExpertStreamingOptions.init(computeUnit:cacheMegabytes:policy:prefetch:slotOrder:bypassPageCache:inputSets:fillAhead:)`.
    package var values:
        (
            computeUnit: String, cacheMegabytes: Int, policy: String, prefetch: Bool, slotOrder: String,
            pageCache: Bool, inputSets: Int, fillAhead: Bool
        )
    {
        (computeUnit, cacheMB, policy, prefetch == .on, slotOrder, pageCache, inputSets, fillAhead == .on)
    }

    package func validate() throws {
        guard (0...(Int.max >> 20)).contains(cacheMB) else {
            throw ValidationError("--expert-cache-mb must not be negative (got \(cacheMB))")
        }
        guard ["lru", "lfu"].contains(policy) else {
            throw ValidationError("--expert-policy must be lru or lfu (got \(policy))")
        }
        guard ["routed", "stable"].contains(slotOrder) else {
            throw ValidationError("--expert-slot-order must be routed or stable (got \(slotOrder))")
        }
        guard inputSets >= 0 else {
            throw ValidationError("--expert-input-sets must not be negative (got \(inputSets))")
        }
        guard ["neural-engine", "gpu", "cpu"].contains(computeUnit) else {
            throw ValidationError("--expert-compute-unit must be neural-engine, gpu or cpu (got \(computeUnit))")
        }
    }
}
