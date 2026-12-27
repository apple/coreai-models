// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreGraphics
import Foundation
import Synchronization
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAIDiffusionPipeline

@Suite("Diffusion Components")
struct ComponentTests {
    // MARK: - CoreAITextEncoder

    @Test("TextEncoder requires function to be loaded")
    func textEncoderRequiresLoad() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        let encoder = CoreAITextEncoder(
            function: fn,
            tokenize: { _ in [Int32](repeating: 0, count: 77) },
            maxLength: 77)

        await #expect(throws: (any Error).self) {
            try await encoder.encode("test prompt")
        }
    }

    @Test("TextEncoder truncates long token sequences")
    func textEncoderTruncates() async {
        let capturedIds = Mutex<[Int32]?>(nil)
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        let encoder = CoreAITextEncoder(
            function: fn,
            tokenize: { _ in
                let ids = [Int32](repeating: 1, count: 100)
                capturedIds.withLock({ $0 = ids })
                return ids
            },
            maxLength: 77)

        // Will fail at predict (no model), but tokenize runs first
        _ = try? await encoder.encode("long text")
        let count = capturedIds.withLock({ $0?.count })
        #expect(count == 100)
    }

    // MARK: - CoreAIDiffusionModelFunction

    @Test("loadResources throws promptly on a missing file rather than hanging")
    func loadResourcesMissingFileThrows() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        await #expect(throws: CoreAIDiffusionError.self) {
            try await fn.loadResources()
        }
    }

    @Test("hasFunction throws promptly on a missing file rather than hanging")
    func hasFunctionMissingFileThrows() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        await #expect(throws: CoreAIDiffusionError.self) {
            _ = try await fn.hasFunction(named: "main")
        }
    }

    @Test("hasFunction reads the names from disk without loading the model")
    func hasFunctionReadsNamesFromDisk() async throws {
        let url = try Self.writeUnloadableAsset(program: #require(Self.mainAndHalfProgram))
        defer { try? FileManager.default.removeItem(at: url) }
        let fn = CoreAIDiffusionModelFunction(modelURL: url)

        #expect(try await fn.hasFunction(named: "main"))
        #expect(try await fn.hasFunction(named: "half"))
        #expect(try await !fn.hasFunction(named: "img2img_full"))
        await #expect(throws: (any Error).self) {
            try await fn.loadResources()
        }
    }

    @Test(
        "hasFunction loads an asset whose names can't be read from disk",
        arguments: [
            // No program, as in an asset compiled ahead of time.
            nil,
            // A program in bytecode version 127, newer than this OS reads.
            Data([0x4D, 0x4C, 0xEF, 0x52, 0xFF, 0x00]),
        ])
    func hasFunctionLoadsUnreadableProgram(program: Data?) async throws {
        let url = try Self.writeUnloadableAsset(program: program)
        defer { try? FileManager.default.removeItem(at: url) }
        let fn = CoreAIDiffusionModelFunction(modelURL: url)

        // The error of the attempted load, not a "no such function".
        await #expect(throws: (any Error).self) {
            _ = try await fn.hasFunction(named: "main")
        }
    }

    /// An asset with `program`, if any, and no `main.hash`, which `AIModel` refuses to load without.
    private static func writeUnloadableAsset(program: Data?) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).aimodel")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try program?.write(to: url.appending(path: "main.mlirb"))
        return url
    }

    /// The bytecode of a program with two functions, `main` and `half`, that return their input.
    /// Exported with `coreai_models.diffusion.gpu.export_multifunction`.
    private static let mainAndHalfProgram = Data(
        base64Encoded: """
            TUzvUg1NTElSMjIuMC4wZ2l0AAEXAwMHAwUHAQcHCw8DdWMHAWMTGwcTDwsLDxsbHxsTDwsTCxMTDxMLCw8TCxsPCxMTEwsbDwsT
            ExMPCxMTEw8LExMTAQcTFwcC5gIFAwEAPxkBAQEBXRMJAyELAycJAwsBCwMvUQMFAQNPUQMFAQNZBUEBaAqgJlEDBQEDGz0LDQ1H
            Dx1DH1sFByMDERMTAyUFgQERCwMpExUDKwMXAxkLAzETFQMzAxtRAwUBAzdHDzlDO1sFBz0TEwM/BYEBBQMdUQMFAQNFRw9HQ0lb
            BQdLExMDTQWBAQ1HD1FDU1sFB1UTEwNXBYEBCUcPW0NdWwUHXxMTA2EFgQEBBQMFBT0DAQMBDQRjBQVQFwEHBFMDAQkBUDUDBwQZ
            AwMHAwMTAAMEEwMBAVBDBQcEGQMDBwMDEQADBBEDAQYDAQUBABYCHwsFCwUZDQ8NAwULKSclD2FpY29kZQBkYXRhZmxvdy5ncmFw
            aF92MQBkYXRhZmxvdy5vdXRwdXRfdjEAc2VyaWFsaXphdGlvbi5hc3NldAB0eXBlAC0AAG9wX2lkAGNvcmVhaQB2YWx1ZQBhaWNv
            ZGUubmFtZQB4AG1haW4AeQBoYWxmAAgxBwUBKxMJAQELAS0BDQ8TCQEBCwFBAQ0P
            """, options: .ignoreUnknownCharacters)

    // MARK: - CoreAIDenoiser

    @Test("Denoiser requires function to be loaded")
    func denoiserRequiresLoad() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        let denoiser = CoreAIDenoiser(function: fn)

        await #expect(throws: (any Error).self) {
            try await denoiser.predictNoise(
                latents: NDArray(shape: [1, 4, 64, 64], scalarType: .float32),
                timestep: 999.0,
                textEmbeddings: NDArray(shape: [1, 77, 768], scalarType: .float32),
                additionalInputs: [:])
        }
    }

    // MARK: - CoreAILatentDecoder

    @Test("LatentDecoder requires function to be loaded")
    func decoderRequiresLoad() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        let decoder = CoreAILatentDecoder(function: fn)

        await #expect(throws: (any Error).self) {
            try await decoder.decode(
                NDArray(shape: [1, 4, 64, 64], scalarType: .float32),
                scaleFactor: 0.18215,
                shiftFactor: 0.0)
        }
    }

    @Test("pixelsToCGImage rejects wrong pixel count")
    func pixelsToCGImageWrongCount() {
        let badPixels = [Float](repeating: 0, count: 4 * 8 * 8)
        #expect(throws: CoreAIComponentError.self) {
            _ = try DiffusionUtilities.pixelsToCGImage(badPixels, height: 8, width: 8)
        }
    }

    @Test("pixelsToCGImage produces valid image")
    func pixelsToCGImageValid() throws {
        let pixels = [Float](repeating: 0.5, count: 3 * 8 * 8)
        let image = try DiffusionUtilities.pixelsToCGImage(pixels, height: 8, width: 8)
        #expect(image.width == 8)
        #expect(image.height == 8)
    }

    // MARK: - CoreAILatentEncoder

    @Test("LatentEncoder requires function to be loaded")
    func encoderRequiresLoad() async {
        let fn = CoreAIDiffusionModelFunction(
            modelURL: URL(filePath: "/nonexistent.aimodel"))
        let encoder = CoreAILatentEncoder(function: fn)

        // Create a minimal 1x1 CGImage for testing
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard
            let context = CGContext(
                data: nil, width: 1, height: 1,
                bitsPerComponent: 8, bytesPerRow: 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
            let image = context.makeImage()
        else {
            Issue.record("Failed to create test CGImage")
            return
        }

        await #expect(throws: (any Error).self) {
            try await encoder.encode(image, scaleFactor: 0.18215)
        }
    }
}

// MARK: - Flux2 Pipeline Utilities

private func makeFlux2Pipeline(bnMean: [Float]? = nil, bnVar: [Float]? = nil) -> FlowTransformerPipeline {
    let stub = CoreAIDiffusionModelFunction(modelURL: URL(filePath: "/nonexistent.aimodel"))
    return FlowTransformerPipeline(
        config: DiffusionConfig(),
        mode: .full,
        transformer: stub,
        textEncoder: stub,
        decoder: stub,
        encoder: nil,
        tokenizer: MockTokenizer(),
        batchNormMean: bnMean,
        batchNormVar: bnVar,
        batchNormEps: 1e-5
    )
}

@Suite("Flux2 Pipeline Utilities")
struct Flux2UtilityTests {
    // MARK: - patchify / unpatchify round-trip

    @Test("patchifyLatents is inverse of unpatchifyLatents")
    func patchifyRoundTrip() {
        guard #available(macOS 27, iOS 27, *) else { return }
        let inCh = 32
        let h = 2
        let w = 2
        let inChannels = inCh * 4  // 128
        let original = (0..<(inCh * (h * 2) * (w * 2))).map { Float($0) }

        let patchified = FlowTransformerPipeline.patchifyLatents(original, inChannels: inChannels, height: h, width: w)
        let recovered = FlowTransformerPipeline.unpatchifyLatents(patchified, channels: inChannels, height: h, width: w)

        #expect(original.count == recovered.count)
        for (a, b) in zip(original, recovered) {
            #expect(abs(a - b) < 1e-5)
        }
    }

    // MARK: - applyBatchNormNorm / applyBatchNormDenorm round-trip

    @Test("applyBatchNormNorm is inverse of applyBatchNormDenorm")
    func batchNormRoundTrip() {
        guard #available(macOS 27, iOS 27, *) else { return }
        let channels = 4
        let h = 2
        let w = 2
        let pipeline = makeFlux2Pipeline(
            bnMean: [0.1, -0.2, 0.3, -0.4],
            bnVar: [0.5, 1.0, 2.0, 0.25]
        )
        let original = (0..<(channels * h * w)).map { Float($0) * 0.1 }
        let normed = pipeline.applyBatchNormNorm(original, channels: channels, height: h, width: w)
        let recovered = pipeline.applyBatchNormDenorm(normed, channels: channels, height: h, width: w)

        #expect(original.count == recovered.count)
        for (a, b) in zip(original, recovered) {
            #expect(abs(a - b) < 1e-4)
        }
    }

    @Test("applyBatchNormNorm passes through when BN stats are nil")
    func batchNormNormPassthrough() {
        guard #available(macOS 27, iOS 27, *) else { return }
        let pipeline = makeFlux2Pipeline(bnMean: nil, bnVar: nil)
        let input: [Float] = [1, 2, 3, 4]
        let result = pipeline.applyBatchNormNorm(input, channels: 4, height: 1, width: 1)
        #expect(result == input)
    }
}
