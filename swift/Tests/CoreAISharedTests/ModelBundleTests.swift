// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAIShared

@Suite("ModelBundle")
struct ModelBundleTests {
    private static func tempBundle(
        _ metadata: String,
        named name: String = "test"
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(
            path: "ModelBundleTests-\(UUID().uuidString)/\(name)"
        )
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try metadata.write(
            to: dir.appending(path: "metadata.json"),
            atomically: true, encoding: .utf8
        )
        return dir
    }

    @Test("0.2 schema decodes common fields")
    func decodes02CommonFields() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.2",
              "kind": "llm",
              "name": "qwen3-0.6b",
              "assets": { "main": "model.aimodel" },
              "language": {
                "tokenizer": "Qwen/Qwen3-0.6B",
                "vocab_size": 151936,
                "max_context_length": 8192
              },
              "user_data": { "git_sha": "abc1234" }
            }
            """)
        let bundle = try ModelBundle(at: url)
        #expect(bundle.metadataVersion == "0.2")
        #expect(bundle.kind == .llm)
        #expect(bundle.name == "qwen3-0.6b")
        #expect(bundle.userData == ["git_sha": "abc1234"])
    }

    @Test("0.1 legacy throws unsupportedVersion")
    func legacy01Throws() throws {
        let url = try Self.tempBundle(
            """
            {
              "name": "legacy-model",
              "engine": "legacy",
              "tokenizer": "Qwen/Qwen3-0.6B",
              "vocab_size": 151936,
              "max_context_length": 8192,
              "function": "main",
              "serialized_model": ["model.aimodel"]
            }
            """, named: "legacy")
        #expect(throws: ModelBundle.BundleError.self) {
            _ = try ModelBundle(at: url)
        }
    }

    @Test("0.3 bundle decodes and metadataVersion reports the file's version")
    func decodes03AndPreservesVersion() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.3",
              "kind": "llm",
              "name": "qwen3-0.6b",
              "assets": { "main": "model.aimodel" },
              "language": {
                "tokenizer": "Qwen/Qwen3-0.6B",
                "vocab_size": 151936,
                "max_context_length": 8192
              }
            }
            """, named: "v03")
        let bundle = try ModelBundle(at: url)
        #expect(bundle.metadataVersion == "0.3")
    }

    @Test("Unknown future version throws unsupportedVersion")
    func unknownFutureVersionThrows() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.5",
              "kind": "llm",
              "name": "from-the-future",
              "assets": { "main": "model.aimodel" }
            }
            """, named: "v05")
        let error = #expect(throws: ModelBundle.BundleError.self) {
            _ = try ModelBundle(at: url)
        }
        guard case .unsupportedVersion(let v) = error else {
            Issue.record("expected unsupportedVersion, got \(String(describing: error))")
            return
        }
        #expect(v == "0.5")
    }

    @Test("Unknown kind throws unknownKind, which names it")
    func unknownKindThrows() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.2",
              "kind": "hologram",
              "name": "from-the-future",
              "assets": { "main": "model.aimodel" }
            }
            """, named: "unknown-kind")
        let error = #expect(throws: ModelBundle.BundleError.self) {
            _ = try ModelBundle(at: url)
        }
        guard case .unknownKind(let kind) = error else {
            Issue.record("expected unknownKind, got \(String(describing: error))")
            return
        }
        #expect(kind == "hologram")
        #expect(String(describing: error).contains("unknown bundle kind 'hologram'"))
    }

    @Test("A diffusion LLM bundle decodes under both names of its kind", arguments: ["diffusion_llm", "dllm"])
    func decodesDiffusionLLM(kind: String) throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.2",
              "kind": "\(kind)",
              "name": "diffusiongemma-26b-a4b-it",
              "assets": { "encoder": "encoder.aimodel", "decoder": "decoder.aimodel" }
            }
            """)
        let bundle = try ModelBundle(at: url)
        #expect(bundle.kind == .diffusionLLM)
        #expect(bundle.componentKeys == ["decoder", "encoder"])
    }

    @Test("kindMismatch names the kinds as metadata.json does")
    func kindMismatchUsesMetadataNames() {
        let error = ModelBundle.BundleError.kindMismatch(expected: .llm, got: .diffusionLLM)
        #expect(error.description == "expected bundle kind llm, got diffusion_llm")
    }

    @Test("Missing metadata.json throws")
    func missingMetadataThrows() throws {
        let dir = FileManager.default.temporaryDirectory.appending(
            path: "ModelBundleTests-empty-\(UUID().uuidString)"
        )
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        #expect(throws: ModelBundle.BundleError.self) {
            _ = try ModelBundle(at: dir)
        }
    }

    @Test("Pointing at a compiled Core AI model throws pointedAtModelAsset, not a parse error")
    func pointedAtCompiledAssetThrows() throws {
        // A compiled Core AI model is a directory with its own unrelated
        // metadata.json. Pointing the tool at it must fail fast with guidance,
        // not parse that inner metadata as a bogus 0.1 bundle.
        let bundleDir = FileManager.default.temporaryDirectory.appending(
            path: "ModelBundleTests-\(UUID().uuidString)"
        )
        let asset = bundleDir.appending(path: "model.aimodelc")
        try FileManager.default.createDirectory(at: asset, withIntermediateDirectories: true)
        try """
        { "producer": "coreai-build", "assetVersion": "2.0" }
        """.write(
            to: asset.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        FileManager.default.createFile(atPath: asset.appending(path: "main-h15c.mlirb").path, contents: nil)

        let error = #expect(throws: ModelBundle.BundleError.self) {
            _ = try ModelBundle(at: asset)
        }
        guard case .pointedAtModelAsset = error else {
            Issue.record("expected pointedAtModelAsset, got \(String(describing: error))")
            return
        }
        #expect(String(describing: error).contains("model.aimodelc"))
    }

    @Test(
        "validateModelAssets() throws missingAsset when the declared asset isn't on disk, even if a compiled variant is"
    )
    func validateModelAssetsThrowsOnMissingDeclaredAsset() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.2",
              "kind": "llm",
              "name": "qwen3-0.6b",
              "assets": { "main": "model.aimodel" },
              "language": {
                "tokenizer": "Qwen/Qwen3-0.6B",
                "vocab_size": 151936,
                "max_context_length": 8192
              }
            }
            """)
        // Only the compiled variant exists — metadata.json still declares the source name.
        let compiled = url.appending(path: "model.aimodelc")
        try FileManager.default.createDirectory(at: compiled, withIntermediateDirectories: true)

        let bundle = try ModelBundle(at: url)
        let error = #expect(throws: ModelBundle.BundleError.self) {
            try bundle.validateModelAssets()
        }
        guard case .missingAsset(let key, let path) = error else {
            Issue.record("expected missingAsset, got \(String(describing: error))")
            return
        }
        #expect(key == "main")
        #expect(path.lastPathComponent == "model.aimodel")
    }

    @Test("validateModelAssets() throws invalidModelAsset when the declared asset exists but isn't a valid model")
    func validateModelAssetsThrowsOnInvalidAsset() throws {
        let url = try Self.tempBundle(
            """
            {
              "metadata_version": "0.2",
              "kind": "llm",
              "name": "qwen3-0.6b",
              "assets": { "main": "model.aimodel" },
              "language": {
                "tokenizer": "Qwen/Qwen3-0.6B",
                "vocab_size": 151936,
                "max_context_length": 8192
              }
            }
            """)
        // The declared path exists, but it's an empty directory — no source program inside,
        // so AIModelAsset.isValid considers it invalid rather than missing.
        try FileManager.default.createDirectory(
            at: url.appending(path: "model.aimodel"), withIntermediateDirectories: true)

        let bundle = try ModelBundle(at: url)
        let error = #expect(throws: ModelBundle.BundleError.self) {
            try bundle.validateModelAssets()
        }
        guard case .invalidModelAsset(let key, let path) = error else {
            Issue.record("expected invalidModelAsset, got \(String(describing: error))")
            return
        }
        #expect(key == "main")
        #expect(path.lastPathComponent == "model.aimodel")
    }
}
