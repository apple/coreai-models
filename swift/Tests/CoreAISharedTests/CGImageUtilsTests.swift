// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreGraphics
import Foundation
import ImageIO
import TestUtilities
import Testing
import UniformTypeIdentifiers

@testable import CoreAIShared

@Suite("CGImageUtils")
struct CGImageUtilsTests {
    // MARK: - load

    @Test("load: reads a written PNG back at its original size")
    func loadRoundTrips() throws {
        let image = try #require(makeSolidCGImage(r: 10, g: 20, b: 30, side: 5))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("cgimageutils-load-\(UUID().uuidString).png")
        let dest = try #require(
            CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        #expect(CGImageDestinationFinalize(dest))
        defer { try? FileManager.default.removeItem(at: url) }

        let loaded = try CGImageUtils.load(from: url.path)
        #expect(loaded.width == 5)
        #expect(loaded.height == 5)

        let viaURL = try CGImageUtils.load(from: url)
        #expect(viaURL.width == 5)
        #expect(viaURL.height == 5)
    }

    @Test("load: a missing file throws loadFailed")
    func loadMissingThrows() {
        #expect(throws: ImagePreprocessorError.self) {
            _ = try CGImageUtils.load(from: "/nonexistent/\(UUID().uuidString).png")
        }
    }

    @Test(
        "load: every loader turns a photo upright by its EXIF orientation",
        arguments: 1...8, [UTType.png, .jpeg])
    func loadAppliesOrientation(orientation: Int, type: UTType) throws {
        // Upright, the picture is 4x2 cells: a white top-left cell, red on the left, blue on the right.
        // JPEG blends the colors of neighboring pixels, so a cell is 16x16 pixels and its center counts.
        let (width, height, cellSide) = (4, 2, 16)
        func upright(_ x: Int, _ y: Int) -> [UInt8] {
            x == 0 && y == 0 ? [255, 255, 255, 255] : x < width / 2 ? [255, 0, 0, 255] : [0, 0, 255, 255]
        }
        // Where the cell stored at (x, y) belongs in the upright picture.
        func stored(_ x: Int, _ y: Int) -> [UInt8] {
            switch orientation {
            case 2: upright(width - 1 - x, y)
            case 3: upright(width - 1 - x, height - 1 - y)
            case 4: upright(x, height - 1 - y)
            case 5: upright(y, x)
            case 6: upright(width - 1 - y, x)
            case 7: upright(width - 1 - y, height - 1 - x)
            case 8: upright(y, height - 1 - x)
            default: upright(x, y)
            }
        }
        let (storedWidth, storedHeight) = orientation >= 5 ? (height, width) : (width, height)
        let image = try makeImage(width: storedWidth, height: storedHeight, cellSide: cellSide, color: stored)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("cgimageutils-orientation-\(UUID().uuidString)", conformingTo: type)
        let dest = try #require(
            CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        #expect(CGImageDestinationFinalize(dest))
        defer { try? FileManager.default.removeItem(at: url) }

        let preprocessor = ImagePreprocessor(
            targetSize: CGSize(width: width * cellSide, height: height * cellSide),
            mean: (0, 0, 0), std: (1, 1, 1), rescaleFactor: 1)
        // The RGBA values at the center of each cell.
        func colors(_ output: (Data, Int, Int)) -> [Float] {
            let values = output.0.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            return (0..<height).flatMap { y in
                (0..<width).flatMap { x in
                    let pixel = (y * cellSide + cellSide / 2) * width * cellSide + x * cellSide + cellSide / 2
                    return values[pixel * 4..<pixel * 4 + 4]
                }
            }
        }
        let loaded = [
            try CGImageUtils.load(from: url),
            try CGImageUtils.load(data: Data(contentsOf: url)),
            try ImagePreprocessor.loadCGImage(contentsOf: url),
        ]
        for image in loaded {
            #expect(image.width == width * cellSide)
            #expect(image.height == height * cellSide)
        }

        let expected = colors(
            try preprocessor.preprocess(
                cgImage: makeImage(width: width, height: height, cellSide: cellSide, color: upright)))
        let tolerance: Float = type == .jpeg ? 0.05 : 0
        let outputs = try loaded.map(preprocessor.preprocess(cgImage:)) + [preprocessor.preprocess(imageURL: url)]
        for output in outputs.map(colors) {
            #expect(zip(output, expected).allSatisfy { abs($0 - $1) <= tolerance })
        }
    }

    @Test("load: turning a very large photo upright keeps its full size")
    func loadKeepsFullSize() throws {
        let image = try makeImage(width: 10001, height: 1) { _, _ in [255, 0, 0, 255] }
        let data = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(dest))

        let loaded = try CGImageUtils.load(data: data as Data)
        #expect(loaded.width == 1)
        #expect(loaded.height == 10001)
    }

    /// An image of `width` x `height` cells, each a square of `cellSide` pixels in one RGBA color.
    private func makeImage(
        width: Int, height: Int, cellSide: Int = 1, color: (Int, Int) -> [UInt8]
    ) throws -> CGImage {
        let (width, height) = (width * cellSide, height * cellSide)
        let bytes = (0..<height).flatMap { y in (0..<width).flatMap { x in color(x / cellSide, y / cellSide) } }
        let provider = try #require(CGDataProvider(data: Data(bytes) as CFData))
        let colorSpace = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        return try #require(
            CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    // MARK: - toNormalizedPlanarRGB

    @Test("White image normalizes to 1.0")
    func rgbFloatsWhite() throws {
        let image = try #require(makeSolidCGImage(r: 255, g: 255, b: 255, side: 4))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        #expect(floats.count == 3 * 4 * 4)
        #expect(floats.allSatisfy { abs($0 - 1.0) < 1e-3 })
    }

    @Test("Black image normalizes to -1.0")
    func rgbFloatsBlack() throws {
        let image = try #require(makeSolidCGImage(r: 0, g: 0, b: 0, side: 4))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        #expect(floats.allSatisfy { abs($0 + 1.0) < 1e-3 })
    }

    @Test("Red image has correct planar NCHW layout")
    func rgbFloatsPlanarLayout() throws {
        let side = 4
        let image = try #require(makeSolidCGImage(r: 255, g: 0, b: 0, side: side))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        let pixelCount = side * side
        let rChannel = floats[0..<pixelCount]
        let gChannel = floats[pixelCount..<(2 * pixelCount)]
        let bChannel = floats[(2 * pixelCount)..<(3 * pixelCount)]
        #expect(rChannel.allSatisfy { $0 > 0.9 })
        #expect(gChannel.allSatisfy { $0 < -0.9 })
        #expect(bChannel.allSatisfy { $0 < -0.9 })
    }

    // MARK: - resize

    @Test("resize: output dimensions match requested side")
    func resizeDimensions() {
        let image = makeSolidCGImage(r: 128, g: 64, b: 32, side: 16)!
        let resized = CGImageUtils.resize(image, to: 8)!
        #expect(resized.width == 8)
        #expect(resized.height == 8)
    }
}
