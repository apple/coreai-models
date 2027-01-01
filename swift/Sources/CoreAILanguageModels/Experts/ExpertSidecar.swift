// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// The `experts.json` file that describes an expert sidecar (`experts.safetensors`).
///
/// The sidecar holds the routed experts of a mixture-of-experts model that a program takes as inputs
/// rather than as constants. Tensors are named `layers.<L>.<part>`, first dimension the expert: per
/// projection (`gate`, `up`, `down`) quantized codes `<proj>_q` and their float16 scales `<proj>_s`
/// (and biases `<proj>_b` for affine quantization), plus `router` (`[num_experts, hidden]`). Sidecar
/// layer `L` is model layer `moe_layers[L]`.
struct ExpertSidecarConfig: Codable, Equatable, Sendable {
    /// How a packed 4-bit value is stored.
    enum Int4Encoding: String, Codable, Equatable, Sendable {
        /// The value's 4-bit two's complement, `-8...7`: `0x8...0xF` are `-8...-1`.
        case twosComplement = "twos_complement"
        /// The value plus 8, `-8...7`: `0x0` is `-8`, `0xF` is `7`.
        case offset8
        /// An unsigned code, `0...15` (affine quantization, `w = q * scale + bias`).
        case unsigned
    }

    var numLayers: Int
    var numExperts: Int
    var topK: Int
    var normTopKProb: Bool
    var hidden: Int
    var expertIntermediate: Int
    var group: Int
    /// The quantization, for example `"int4g64"` or `"int4g64_affine"`.
    var quant: String
    /// The model layer of each sidecar layer; nil when they are the same.
    var moeLayers: [Int]?
    /// Overrides the 4-bit encoding that ``quant`` implies.
    var int4Encoding: Int4Encoding?
    /// Where the tensors are, for a sidecar indexed into raw files; nil for an `experts.safetensors`
    /// next to `experts.json`.
    var tensors: ExpertStore.Index?
    /// A `.safetensors` file (relative to `experts.json`) with the `layers.<L>.router` tensors, when they
    /// are neither in ``tensors`` nor in `experts.safetensors`.
    var routers: String?
    /// How router logits become scores: `"softmax"` (the default) or `"sigmoid"`.
    var scoring: String?
    /// Multiplier on the final route weights (1 when absent).
    var routeScale: Double?
    /// The part (`layers.<L>.<part>`, one float per expert) added to the scores to rank the experts,
    /// not to weigh them; nil for none.
    var selectionBias: String?

    enum CodingKeys: String, CodingKey {
        case numLayers = "num_layers"
        case numExperts = "num_experts"
        case topK = "top_k"
        case normTopKProb = "norm_topk_prob"
        case hidden
        case expertIntermediate = "expert_intermediate"
        case group
        case quant
        case moeLayers = "moe_layers"
        case int4Encoding = "int4_encoding"
        case tensors
        case routers
        case scoring
        case routeScale = "route_scale"
        case selectionBias = "selection_bias"
    }

    /// The scoring rule ``scoring`` names.
    var resolvedScoring: ExpertRouting.Scoring {
        get throws {
            switch scoring ?? "softmax" {
            case "softmax": return .softmax
            case "sigmoid": return .sigmoid
            case let other: throw ExpertStore.StoreError.invalid("unsupported scoring '\(other)'")
            }
        }
    }

    /// How packed 4-bit codes decode: unsigned for affine quantization, two's complement otherwise.
    var resolvedInt4Encoding: Int4Encoding {
        int4Encoding ?? (quant.hasSuffix("affine") ? .unsigned : .twosComplement)
    }

    /// The model layer of each sidecar layer.
    var modelLayers: [Int] { moeLayers ?? Array(0..<numLayers) }

    init(contentsOf url: URL) throws {
        self = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        try validate()
    }

    init(
        numLayers: Int, numExperts: Int, topK: Int, normTopKProb: Bool, hidden: Int, expertIntermediate: Int,
        group: Int, quant: String, moeLayers: [Int]? = nil, int4Encoding: Int4Encoding? = nil
    ) {
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.topK = topK
        self.normTopKProb = normTopKProb
        self.hidden = hidden
        self.expertIntermediate = expertIntermediate
        self.group = group
        self.quant = quant
        self.moeLayers = moeLayers
        self.int4Encoding = int4Encoding
    }

    /// Maps the sidecar's tensors of `parts`; relative paths resolve against `directory`, the
    /// directory of `experts.json`.
    ///
    /// With a separate ``routers`` file, the router part is served from that file alone: a set that
    /// mixes it with other parts is refused rather than looked up in the wrong file.
    func openStore(directory: URL, parts: Set<String>) throws -> ExpertStore {
        precondition(!parts.isEmpty, "open at least one part")
        if let routers, parts.contains(ExpertSidecarNames.routerPart) {
            guard parts.count == 1 else {
                throw ExpertStore.StoreError.invalid(
                    "the router is in \(routers), apart from the other parts; open it on its own, not with "
                        + "\(parts.subtracting([ExpertSidecarNames.routerPart]).sorted())")
            }
            return try ExpertStore(contentsOf: directory.appending(path: routers), parts: parts)
        }
        if let tensors {
            return try ExpertStore(index: tensors, relativeTo: directory, parts: parts)
        }
        return try ExpertStore(contentsOf: directory.appending(path: ExpertSidecarNames.weightsFile), parts: parts)
    }

    func validate() throws {
        _ = try resolvedScoring
        guard numLayers > 0, numExperts > 0, (1...numExperts).contains(topK), hidden > 0 else {
            throw ExpertStore.StoreError.invalid(
                "experts.json needs num_layers > 0, hidden > 0 and 1 <= top_k <= num_experts, got \(numLayers), "
                    + "\(hidden), \(topK), \(numExperts)")
        }
        if let moeLayers {
            guard moeLayers.count == numLayers, moeLayers == moeLayers.sorted(), Set(moeLayers).count == numLayers,
                (moeLayers.first ?? 0) >= 0
            else {
                throw ExpertStore.StoreError.invalid(
                    "moe_layers must list \(numLayers) increasing model layers, got \(moeLayers)")
            }
        }
    }
}

/// Names of the expert sidecar's tensors and of the block inputs they fill.
enum ExpertSidecarNames {
    /// The router tensor's part: `layers.<L>.router`.
    static let routerPart = "router"
    /// The prefix of a block input that takes an expert part: `expert_<part>`.
    static let inputPrefix = "expert_"
    /// Default file names, next to each other.
    static let weightsFile = "experts.safetensors"
    static let configFile = "experts.json"
}

/// Unpacks 4-bit weights into one signed byte per value.
enum Int4Unpacker {
    /// Writes the `2 * source.count` values packed in `source` to `destination` as `Int8`, the low
    /// nibble of each byte first.
    static func unpack(
        _ source: UnsafeRawBufferPointer, into destination: UnsafeMutableRawBufferPointer,
        encoding: ExpertSidecarConfig.Int4Encoding = .twosComplement
    ) {
        precondition(destination.count >= 2 * source.count, "destination holds fewer than \(2 * source.count) bytes")
        guard source.count > 0 else { return }
        let input = source.baseAddress!.assumingMemoryBound(to: UInt8.self)
        // Two output bytes per input byte, written as one little-endian UInt16: the low nibble lands
        // in the first byte. The destination may be unaligned for UInt16, so store through raw bytes.
        let output = destination.baseAddress!
        let count = source.count
        if encoding == .unsigned {
            unpackUnsigned(input, count: count, into: output)
            return
        }
        let flip: UInt16 = encoding == .offset8 ? 0x0808 : 0
        var i = 0
        // Sixteen input bytes at a time, with the same arithmetic as `expand` on each lane.
        let flips = SIMD16<UInt16>(repeating: flip)
        while i + 16 <= count {
            let bytes = SIMD16<UInt16>(
                truncatingIfNeeded: UnsafeRawPointer(input + i).loadUnaligned(as: SIMD16<UInt8>.self))
            let nibbles = ((bytes & 0x0F) | ((bytes & 0xF0) &<< 4)) ^ flips
            let values = nibbles | ((nibbles & 0x0808) &* 0x1E)
            output.storeBytes(of: values, toByteOffset: 2 * i, as: SIMD16<UInt16>.self)
            i += 16
        }
        while i < count {
            output.storeBytes(of: expand(input[i], flip: flip).littleEndian, toByteOffset: 2 * i, as: UInt16.self)
            i += 1
        }
    }

    /// Writes the nibbles of `count` bytes as unsigned bytes, the low nibble first.
    private static func unpackUnsigned(_ input: UnsafePointer<UInt8>, count: Int, into output: UnsafeMutableRawPointer)
    {
        var i = 0
        while i + 16 <= count {
            let bytes = SIMD16<UInt16>(
                truncatingIfNeeded: UnsafeRawPointer(input + i).loadUnaligned(as: SIMD16<UInt8>.self))
            output.storeBytes(of: (bytes & 0x0F) | ((bytes & 0xF0) &<< 4), toByteOffset: 2 * i, as: SIMD16<UInt16>.self)
            i += 16
        }
        while i < count {
            let b = UInt16(input[i])
            output.storeBytes(of: ((b & 0x0F) | ((b & 0xF0) << 4)).littleEndian, toByteOffset: 2 * i, as: UInt16.self)
            i += 1
        }
    }

    /// The two sign-extended nibbles of `byte` as `[low, high]` bytes of a UInt16. `flip` is
    /// `0x0808` to turn offset-8 nibbles into two's complement first.
    @inline(__always)
    static func expand(_ byte: UInt8, flip: UInt16) -> UInt16 {
        let b = UInt16(byte)
        let nibbles = ((b & 0x0F) | ((b & 0xF0) << 4)) ^ flip
        // Bit 3 of a nibble is its sign: fill the upper four bits of that byte (8 * 0x1E = 0xF0).
        return nibbles | ((nibbles & 0x0808) &* 0x1E)
    }
}
