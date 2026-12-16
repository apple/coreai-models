// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import Foundation
import Metal
import Testing

@testable import CoreAILanguageModels

/// Golden vectors from the export's in-graph hash (`NGramEmbedding` in `qwen4.py`), for the real
/// Qwen4-35B-A3B constants and a tiny checkpoint's. Every case starts at the sequence start.
private struct NgramGolden: Decodable {
    struct Case: Decodable {
        let config: String
        let `case`: String
        let tokens: [Int32]
        let ids: [[Int32]]
    }

    let constants: [String: NgramHashConfig]
    let cases: [Case]

    static func load() throws -> NgramGolden {
        let url = try #require(Bundle.module.url(forResource: "qwen4_ngram_golden", withExtension: "json"))
        return try JSONDecoder().decode(NgramGolden.self, from: Data(contentsOf: url))
    }

    func hasher(for testCase: Case) throws -> NgramHasher {
        try NgramHasher(try #require(constants[testCase.config]))
    }
}

/// Splits `tokens` into chunks of the given sizes, cycling through them.
private func chunks(_ tokens: [Int32], sizes: [Int]) -> [ArraySlice<Int32>] {
    var result: [ArraySlice<Int32>] = []
    var start = 0
    var index = 0
    while start < tokens.count {
        let end = min(tokens.count, start + sizes[index % sizes.count])
        result.append(tokens[start..<end])
        start = end
        index += 1
    }
    return result
}

@Suite("NgramHasher")
struct NgramHasherTests {
    @Test("matches the export's in-graph hash on every golden case")
    func goldenCases() throws {
        let golden = try NgramGolden.load()
        #expect(golden.cases.count == 20)
        for testCase in golden.cases {
            let hasher = try golden.hasher(for: testCase)
            #expect(hasher.headCount == 16)
            let ids = hasher.rowIDs(of: testCase.tokens, after: hasher.initialContext)
            #expect(ids == testCase.ids.flatMap { $0 }, "\(testCase.config)/\(testCase.case)")
        }
    }

    @Test("the context after a prefix is its last two tokens, padded with the initial history")
    func contextAfterPrefix() throws {
        let hasher = try NgramHasher(try #require(try NgramGolden.load().constants["tiny"]))
        let eos: Int32 = 248044
        #expect(hasher.context(after: [Int32]()) == NgramContext(older: eos, newer: eos))
        #expect(hasher.context(after: [7]) == NgramContext(older: eos, newer: 7))
        #expect(hasher.context(after: [5, 6, 7]) == NgramContext(older: 6, newer: 7))
    }

    @Test("refuses constants it can't compute")
    func refusesBadConstants() throws {
        let good = try #require(try NgramGolden.load().constants["tiny"])
        func config(
            multipliers: [UInt64]? = nil, primes: [UInt64]? = nil, headsPerNgram: Int? = nil, historyLen: Int? = nil,
            initialHistory: [Int32]? = nil
        ) -> NgramHashConfig {
            NgramHashConfig(
                multipliers: multipliers ?? good.multipliers, headPrimes: primes ?? good.headPrimes,
                headsPerNgram: headsPerNgram ?? good.headsPerNgram, eosTokenId: good.eosTokenId,
                historyLen: historyLen ?? good.historyLen, initialHistory: initialHistory ?? good.initialHistory)
        }
        _ = try NgramHasher(good)
        let bad = [
            config(multipliers: [1, 3]),
            config(historyLen: 3),
            config(initialHistory: [1]),
            config(headsPerNgram: 7),
            config(primes: [UInt64](repeating: 1 << 31, count: 16)),
            config(primes: [UInt64](repeating: 1, count: 16)),
        ]
        for config in bad {
            #expect(throws: InferenceRuntimeError.self) { try NgramHasher(config) }
        }
    }
}

@Suite("NgramTokenRecord history")
struct NgramTokenRecordTests {
    @Test("chunked calls give the ids of one call over the whole sequence", arguments: [[1], [5, 2, 7]])
    func chunkBoundaries(sizes: [Int]) throws {
        let golden = try NgramGolden.load()
        for testCase in golden.cases {
            let hasher = try golden.hasher(for: testCase)
            var record = NgramTokenRecord(hasher: hasher)
            var position = 0
            var ids: [Int32] = []
            for chunk in chunks(testCase.tokens, sizes: sizes) {
                ids += try record.rowIDs(for: chunk, at: position)
                position += chunk.count
            }
            #expect(ids == testCase.ids.flatMap { $0 }, "\(testCase.case) in chunks of \(sizes)")
        }
    }

    @Test("a rewind or reset gives the ids of a fresh run of the kept prefix plus the new tokens")
    func rewindAndReset() throws {
        let golden = try NgramGolden.load()
        let base = try #require(golden.cases.first { $0.config == "real" && $0.case == "random_with_eos" })
        let other = try #require(golden.cases.first { $0.config == "real" && $0.case == "random_64" })
        let hasher = try golden.hasher(for: base)
        for keep in [0, 1, 2, 3, 4, 17, base.tokens.count] {
            var record = NgramTokenRecord(hasher: hasher)
            _ = try record.rowIDs(for: base.tokens, at: 0)
            let suffix = Array(other.tokens.prefix(9))
            let afterRewind = try record.rowIDs(for: suffix, at: keep)
            let fresh = Array(base.tokens.prefix(keep)) + suffix
            let expected = hasher.rowIDs(of: fresh, after: hasher.initialContext).suffix(suffix.count * 16)
            #expect(afterRewind == Array(expected), "rewind to \(keep)")
            #expect(record.tokens == fresh)
        }
    }

    @Test("a position past the recorded tokens throws")
    func positionPastRecord() throws {
        let hasher = try NgramHasher(try #require(try NgramGolden.load().constants["tiny"]))
        var record = NgramTokenRecord(hasher: hasher)
        _ = try record.rowIDs(for: [1, 2], at: 0)
        #expect(throws: InferenceRuntimeError.self) { try record.rowIDs(for: [3], at: 3) }
    }
}

/// Golden from Hugging Face's `Qwen4MoeTextNGramEmbedding` reference (int64 products that wrap,
/// rows offset into the joined table), over chunked calls from the sequence start.
///
/// Kept short: the pinned transformers has no Qwen4 yet. Once the pin moves to a version that does,
/// compare against it directly in Python, with longer sequences.
private struct NgramHFGolden: Decodable {
    struct Case: Decodable {
        let name: String
        let eosTokenId: Int32
        let ngramSize: Int
        let headsPerNgram: Int
        let layerMultipliers: [UInt64]
        let headVocabSizes: [UInt64]
        let headOffsets: [Int64]
        let tokens: [Int32]
        let chunks: [Int]
        let nextContexts: [[Int32]]
        let expected: [[Int64]]

        enum CodingKeys: String, CodingKey {
            case name, tokens, chunks, expected
            case eosTokenId = "eos_token_id"
            case ngramSize = "ngram_size"
            case headsPerNgram = "heads_per_ngram"
            case layerMultipliers = "layer_multipliers"
            case headVocabSizes = "head_vocab_sizes"
            case headOffsets = "head_offsets"
            case nextContexts = "next_contexts"
        }

        /// Whether every product of a token and a multiplier fits in 63 bits, where wrapping and exact agree.
        var productsFitInt64: Bool {
            tokens.allSatisfy { token in
                layerMultipliers.allSatisfy {
                    let (high, low) = UInt64(UInt32(bitPattern: token)).multipliedFullWidth(by: $0)
                    return high == 0 && low < 1 << 63
                }
            }
        }
    }

    let cases: [Case]

    static func load() throws -> NgramHFGolden {
        let url = try #require(Bundle.module.url(forResource: "qwen4_ngram_hf_golden", withExtension: "json"))
        return try JSONDecoder().decode(NgramHFGolden.self, from: Data(contentsOf: url))
    }
}

@Suite("NgramHasher against the Hugging Face reference")
struct NgramHFAgreementTests {
    @Test("gives the reference's rows less each head's offset, and its contexts, where no product wraps")
    func agreesWithReference() throws {
        let golden = try NgramHFGolden.load()
        var compared = 0
        for c in golden.cases {
            let hasher = try NgramHasher(
                NgramHashConfig(
                    multipliers: c.layerMultipliers, headPrimes: c.headVocabSizes, headsPerNgram: c.headsPerNgram,
                    eosTokenId: c.eosTokenId, historyLen: c.ngramSize - 1, initialHistory: [c.eosTokenId, c.eosTokenId])
            )
            var record = NgramTokenRecord(hasher: hasher)
            var ids: [Int32] = []
            var position = 0
            for (size, next) in zip(c.chunks, c.nextContexts) {
                ids += try record.rowIDs(for: c.tokens[position..<(position + size)], at: position)
                position += size
                let context = hasher.context(after: record.tokens)
                #expect([context.older, context.newer] == next, "\(c.name): context after \(position) tokens")
            }
            #expect(position == c.tokens.count)
            let local = c.expected.flatMap { row in zip(row, c.headOffsets).map { Int32($0 - $1) } }
            // The reference wraps int64 products; the export and NgramHasher multiply exactly. Token ids below
            // the vocabulary never wrap, since each multiplier is at most (2^63 - 1) / vocab_size.
            if c.productsFitInt64 {
                #expect(ids == local, "\(c.name)")
                compared += 1
            } else {
                #expect(ids != local, "\(c.name): wrapped products should differ from exact ones")
            }
        }
        #expect(compared == 4)
    }
}

/// A base handler that produces nothing, so the n-gram handler's output is all there is.
private struct EmptyInputHandler: SyncInputHandler {
    let inputNames: [String] = []
    mutating func prepare(_ context: InputContext) async throws -> [String: NDArray] { [:] }
}

@Suite("NgramIdsInputHandler")
struct NgramIdsInputHandlerTests {
    @Test("fills ngram_ids [1, S, heads] per call across chunks")
    func fillsAcrossCalls() async throws {
        let golden = try NgramGolden.load()
        let testCase = try #require(golden.cases.first { $0.config == "real" && $0.case == "random_with_eos" })
        let hasher = try golden.hasher(for: testCase)
        var handler = NgramIdsInputHandler(base: EmptyInputHandler(), hasher: hasher) {
            NDArray(shape: $0, scalarType: .int32)
        }
        #expect(handler.inputNames == [NgramHasher.inputName])

        func run(_ tokens: ArraySlice<Int32>, at position: Int) async throws -> [Int32] {
            let inputs = try await handler.prepare(.dynamic(tokens: tokens, processedTokenCount: position))
            let array = try #require(inputs[NgramHasher.inputName])
            #expect(array.shape == [1, tokens.count, 16])
            return readNDArray(array, as: Int32.self, count: tokens.count * 16)
        }
        let expected = testCase.ids.flatMap { $0 }
        let tokens = testCase.tokens
        var ids = try await run(tokens[0..<20], at: 0)
        ids += try await run(tokens[20..<21], at: 20)
        ids += try await run(tokens[21...], at: 21)
        #expect(ids == expected)
    }
}

@Suite("Pipelined n-gram ids on the GPU", .serialized, .enabled(if: MTLCreateSystemDefaultDevice() != nil))
struct NgramPipelinedInputsTests {
    private static func contiguous(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        for axis in stride(from: shape.count - 2, through: 0, by: -1) {
            strides[axis] = strides[axis + 1] * shape[axis + 1]
        }
        return strides
    }

    private static func ids(_ inputs: NgramPipelinedInputs, count: Int) -> [Int32] {
        let pointer = inputs.idsBuffer.contents().bindMemory(to: Int32.self, capacity: count * 16)
        return Array(UnsafeBufferPointer(start: pointer, count: count * 16))
    }

    @Test(
        "the decode kernel, after a CPU-written prompt, matches the golden ids",
        arguments: [0, 1, 2, 5])
    func decodeKernelMatchesGolden(promptLength: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let golden = try NgramGolden.load()
        for testCase in golden.cases where testCase.tokens.count > promptLength {
            let inputs = try NgramPipelinedInputs(
                device: device, hasher: try golden.hasher(for: testCase), maxContextLength: 128,
                stridesForShape: Self.contiguous)
            inputs.writeIDs(of: testCase.tokens.prefix(promptLength), at: 0)
            // Each decode step's token sits in the sampler's output buffer, as the engine's does.
            let samples = try (0..<3).map { _ in
                try #require(device.makeBuffer(length: 64, options: .storageModeShared))
            }
            for position in promptLength..<testCase.tokens.count {
                let sample = samples[position % samples.count]
                sample.contents().bindMemory(to: Int32.self, capacity: 1)[0] = testCase.tokens[position]
                try inputs.encodeDecodeStep(sampledTokenIn: sample, at: position, on: queue)
                // The engine overlaps steps; a fence per step keeps this host-side write simple.
                let fence = try #require(queue.makeCommandBuffer())
                fence.commit()
                fence.waitUntilCompleted()
            }
            #expect(
                Self.ids(inputs, count: testCase.tokens.count) == testCase.ids.flatMap { $0 },
                "\(testCase.config)/\(testCase.case) after a \(promptLength)-token prompt")
            // The kernel recorded each token, so a later CPU step continues from them.
            let record = inputs.tokensBuffer.contents().bindMemory(to: Int32.self, capacity: testCase.tokens.count)
            #expect(Array(UnsafeBufferPointer(start: record, count: testCase.tokens.count)) == testCase.tokens)
        }
    }

    @Test("a restored prefix's tokens give the next prompt its context")
    func restoredPrefix() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let golden = try NgramGolden.load()
        let testCase = try #require(golden.cases.first { $0.config == "real" && $0.case == "random_64" })
        let inputs = try NgramPipelinedInputs(
            device: device, hasher: try golden.hasher(for: testCase), maxContextLength: 128,
            stridesForShape: Self.contiguous)
        inputs.recordTokens(testCase.tokens.prefix(32), at: 0)
        inputs.writeIDs(of: testCase.tokens.dropFirst(32), at: 32)
        #expect(Array(Self.ids(inputs, count: 64)[(32 * 16)...]) == Array(testCase.ids.dropFirst(32).flatMap { $0 }))
    }

    @Test("refuses an ngram_ids layout with padded rows")
    func refusesPaddedRows() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let golden = try NgramGolden.load()
        let hasher = try golden.hasher(for: golden.cases[0])
        #expect(throws: InferenceRuntimeError.self) {
            try NgramPipelinedInputs(device: device, hasher: hasher, maxContextLength: 8) { shape in
                [shape[1] * 32, 32, 1]
            }
        }
    }
}

@Suite("language.ngram_hash metadata")
struct NgramHashMetadataTests {
    /// `"ngram_hash": {...}` with the tiny golden constants, for metadata.json fixtures.
    static let ngramHashField = """
        "ngram_hash": {
          "multipliers": [23703573157769, 20109073645365, 8052911324071],
          "head_primes": [5003, 5009, 5011, 5021, 5023, 5039, 5051, 5059,
                          5077, 5081, 5087, 5099, 5101, 5107, 5113, 5119],
          "heads_per_ngram": 8,
          "eos_token_id": 248044,
          "history_len": 2,
          "initial_history": [248044, 248044]
        }
        """

    private static func metadata(version: String = "0.4", ngramHash: Bool = true, extra: String = "") -> String {
        """
        {
          "metadata_version": "\(version)",
          "kind": "llm",
          "name": "qwen4-tiny",
          "assets": { "main": "model.aimodel" },
          "language": {
            "tokenizer": "Qwen/Qwen4-35B-A3B",
            "vocab_size": 248320,
            \(extra)
            \(ngramHash ? ngramHashField + "," : "")
            "max_context_length": 2048
          }
        }
        """
    }

    private static func bundleDirectory(_ metadata: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "NgramHashMetadataTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try metadata.write(to: dir.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        return dir
    }

    @Test("a 0.4 bundle without ngram_hash is refused")
    func version04NeedsNgramHash() throws {
        let dir = try Self.bundleDirectory(Self.metadata(ngramHash: false))
        defer { try? FileManager.default.removeItem(at: dir) }
        let error = #expect(throws: ModelBundle.BundleError.self) { _ = try LanguageModelBundle(at: dir) }
        guard case .missingField(let name) = error else {
            Issue.record("expected missingField, got \(String(describing: error))")
            return
        }
        #expect(name == "language.ngram_hash")
    }

    @Test("multipliers above 2^53 decode exactly")
    func largeMultipliers() throws {
        let json = #"""
            {"multipliers": [9007199254740993, 4611686018427387903, 1], "head_primes": [3, 5],
             "heads_per_ngram": 1, "eos_token_id": 0, "history_len": 2, "initial_history": [0, 0]}
            """#
        let config = try JSONDecoder().decode(NgramHashConfig.self, from: Data(json.utf8))
        #expect(config.multipliers == [9_007_199_254_740_993, 4_611_686_018_427_387_903, 1])
    }

    @Test("the language block the Qwen4 export writes decodes, survives the config round trip, and is all read")
    func exportedLanguageBlock() throws {
        let url = try #require(Bundle.module.url(forResource: "qwen4_language_metadata", withExtension: "json"))
        let block = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        // A key the export adds fails here until LanguageConfig reads it.
        #expect(Set(block.keys) == ["prefill_chunk_size", "prefill_chunk_threshold", "ngram_hash"])
        var language = block
        language["tokenizer"] = "Qwen/Qwen4-35B-A3B"
        language["vocab_size"] = 248320
        language["max_context_length"] = 262144
        let metadata: [String: Any] = [
            "metadata_version": "0.4", "kind": "llm", "name": "qwen4", "assets": ["main": "model.aimodel"],
            "language": language,
        ]
        let dir = try Self.bundleDirectory(
            String(decoding: try JSONSerialization.data(withJSONObject: metadata), as: UTF8.self))
        defer { try? FileManager.default.removeItem(at: dir) }
        let bundle = try LanguageModelBundle(at: dir)
        #expect(bundle.language.prefillChunkSize == 512)
        #expect(bundle.language.prefillChunkThreshold == 512)
        #expect(bundle.language.ngramHash == (try NgramGolden.load().constants["real"]))
        let config = ModelConfig(bundle: bundle)
        #expect(config.ngramHash == bundle.language.ngramHash)
        #expect(try ModelConfig(parsing: try JSONEncoder().encode(config)).ngramHash == config.ngramHash)
        _ = try NgramHasher(try #require(config.ngramHash))
    }

    @Test("latent-reasoning bundles with ngram_hash are refused before any asset loads")
    func latentReasoningRefuses() throws {
        let latent = """
            "latent_reasoning": {"latent_open_token_id": 10, "latent_close_token_id": 11, "think_open_token_id": 12,
              "think_close_token_id": 13, "eos_token_ids": [0], "decoder_inputs": "ids_or_latent"},
            """
        let dir = try Self.bundleDirectory(Self.metadata(extra: latent))
        defer { try? FileManager.default.removeItem(at: dir) }
        let bundle = try LanguageModelBundle(at: dir)
        let error = #expect(throws: InferenceRuntimeError.self) {
            _ = try EngineFactory.latentReasoningModelConfig(bundle: bundle, options: EngineOptions())
        }
        #expect(error?.localizedDescription.contains("ngram_hash") == true)
    }
}
