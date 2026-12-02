// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import TestUtilities
import Testing

@testable import CoreAILanguageModels

/// `LatentControlGraph` against the CPU path of `LatentReasoningDecoder`
/// (`RepetitionPenaltyProcessor` → mode mask → `CompositeSampler`), at the HybridAgent vocab size.
@Suite("LatentControlGraph", .serialized, .enabled(if: !CIEnvironment.isVM))
struct LatentControlGraphTests {
    typealias Mode = LatentControlGraph.Mode

    static let vocab = 151_671
    static let thinkOpen: Int32 = 151_667
    static let thinkClose: Int32 = 151_668
    static let latentOpen: Int32 = 151_669
    static let latentClose: Int32 = 151_670
    static let reasoning = LatentReasoningConfig(
        latentOpenTokenId: latentOpen, latentCloseTokenId: latentClose, thinkOpenTokenId: thinkOpen,
        thinkCloseTokenId: thinkClose, eosTokenIds: [151_645])
    static let sampled = LatentControlGraph.Configuration(reasoning, vocabSize: vocab)
    static let greedy: LatentControlGraph.Configuration = {
        var c = sampled
        c.temperature = 0
        return c
    }()

    let device: MTLDevice
    let queue: MTLCommandQueue
    let logitsBuffer: MTLBuffer
    let presence: LatentPresenceBuffer

    init() throws {
        device = try #require(MTLCreateSystemDefaultDevice())
        queue = try #require(device.makeCommandQueue())
        logitsBuffer = try #require(
            device.makeBuffer(length: Self.vocab * MemoryLayout<Float16>.size, options: .storageModeShared))
        presence = try LatentPresenceBuffer(device: device, vocabSize: Self.vocab, penalty: 1.1)
    }

    // MARK: - Helpers

    func upload(_ logits: [Float16]) {
        logits.withUnsafeBytes { logitsBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    static func samplingConfig(_ c: LatentControlGraph.Configuration) -> SamplingConfiguration {
        SamplingConfiguration(temperature: Double(c.temperature), topK: c.topK, topP: c.topP.map(Double.init))
    }

    /// The decoder's CPU text logits: repetition penalty over the context, then the mode's mask.
    static func cpuTextLogits(
        _ logits: [Float16], seen: Set<Int32>, mode: Mode, config: LatentControlGraph.Configuration
    ) -> [Float16] {
        var l = logits
        RepetitionPenaltyProcessor.apply(to: &l, recentTokenIds: seen, penalty: config.repetitionPenalty)
        let blocked = mode == .textInsideThink ? config.blockedInThink : config.blockedOutOfThink
        for id in blocked { l[Int(id)] = -.infinity }
        return l
    }

    /// The decoder's CPU path for one text token.
    static func cpuToken(
        _ logits: [Float16], seen: Set<Int32>, mode: Mode, config: LatentControlGraph.Configuration,
        rng: inout some RandomNumberGenerator
    ) -> Int32 {
        var l = cpuTextLogits(logits, seen: seen, mode: mode, config: config)
        return CompositeSampler.sample(from: &l, config: samplingConfig(config), using: &rng)
    }

    /// Indices of the three largest values, descending (one pass; a V-sized sort is slow in debug).
    static func top3(_ l: [Float16]) -> [Int] {
        var best = [0, 1, 2].sorted { l[$0] > l[$1] }
        for i in 3..<l.count where l[i] > l[best[2]] {
            best[2] = i
            best.sort { l[$0] > l[$1] }
        }
        return best
    }

    static func cpuArgmax(_ logits: [Float16]) -> Int32 {
        var l = logits
        return CompositeSampler.sample(from: &l, config: .greedy)
    }

    /// Background noise plus a peaked head of `headCount` random ids, like real LM logits.
    static func randomLogits(rng: inout SeededRandomNumberGenerator, headCount: Int = 40) -> [Float16] {
        var l = (0..<vocab).map { _ in Float16(Float.random(in: -8..<4, using: &rng)) }
        for _ in 0..<headCount {
            l[Int.random(in: 0..<vocab, using: &rng)] = Float16(Float.random(in: 6..<14, using: &rng))
        }
        return l
    }

    static func randomSeen(rng: inout SeededRandomNumberGenerator, count: Int) -> Set<Int32> {
        Set((0..<count).map { _ in Int32.random(in: 0..<Int32(vocab), using: &rng) })
    }

    // MARK: - (a) greedy parity

    @Test("Temperature 0: GPU token and readout match the CPU path on 200 vectors incl. near-ties")
    func greedyMatchesCPU() throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.greedy)
        var rng = SeededRandomNumberGenerator(seed: 1)
        var dummy = SeededRandomNumberGenerator(seed: 0)
        for i in 0..<200 {
            var logits = Self.randomLogits(rng: &rng)
            let order = Self.top3(logits)
            let top = order[0]
            switch i % 5 {
            case 1:  // exact tie at the top, at a lower and a higher index
                logits[order[1]] = logits[top]
                logits[Int.random(in: 0..<Self.vocab, using: &rng)] = logits[top]
            case 2:  // one fp16 ulp apart
                logits[order[1]] = logits[top].nextDown
            case 3:  // a blocked token on top, the runner-up within an ulp
                logits[Int(Self.latentOpen)] = logits[top].nextUp
                logits[Int(Self.thinkOpen)] = logits[top].nextUp
            case 4:  // the top token penalized below the runner-up and a tie created by the penalty
                logits[order[1]] = Float16(Float(logits[top]) / 1.1)
            default:
                break
            }
            var seen = Self.randomSeen(rng: &rng, count: 800)
            if i % 2 == 0 { seen.insert(Int32(top)) }
            if i % 3 == 0 { seen.insert(Int32(order[2])) }
            let mode: Mode = i % 2 == 0 ? .textOutsideThink : .textInsideThink
            upload(logits)
            presence.reset(to: seen)
            let gpu = graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: mode, random: 0.5)
            let cpu = Self.cpuToken(logits, seen: seen, mode: mode, config: Self.greedy, rng: &dummy)
            #expect(gpu.token == cpu, "vector \(i)")
            #expect(gpu.rawArgmax == Self.cpuArgmax(logits), "vector \(i)")
        }
    }

    @Test("Penalized logits round to fp16 like the CPU write: a rounding-created tie goes to the lower id")
    func penaltyRoundingTie() throws {
        // 25.796875 / 1.1 = 23.4517… rounds to 23.453125 in fp16, tying the unpenalized id 200.
        let graph = try LatentControlGraph(device: device, configuration: Self.greedy)
        var logits = [Float16](repeating: -5, count: Self.vocab)
        logits[100] = 25.796875
        logits[200] = 23.453125
        upload(logits)
        presence.reset(to: [100])
        let r = graph.run(
            on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink, random: 0)
        var dummy = SeededRandomNumberGenerator(seed: 0)
        #expect(Self.cpuToken(logits, seen: [100], mode: .textOutsideThink, config: Self.greedy, rng: &dummy) == 100)
        #expect(r.token == 100)
    }

    @Test("roundToFloat16 matches Float16(Float) round-to-nearest-even")
    func roundToFloat16MatchesCPU() throws {
        var rng = SeededRandomNumberGenerator(seed: 11)
        var values: [Float] = [0, -0, 1, -1, 65504, 0x1p-14, 0x1p-24, 0x1.8p-25, 3 * 0x1p-25, 2049, 2051, -2049]
        values += (0..<20_000).map { _ in Float.random(in: -40..<40, using: &rng) }
        values += (0..<2_000).map { _ in Float.random(in: -0x1p-13..<0x1p-13, using: &rng) }
        let g = MPSGraph()
        let x = g.placeholder(shape: [values.count as NSNumber], dataType: .float32, name: nil)
        let y = LatentControlGraph.roundToFloat16(graph: g, x, name: "r")
        let data = values.withUnsafeBytes {
            MPSGraphTensorData(
                device: MPSGraphDevice(mtlDevice: device), data: Data($0), shape: [values.count as NSNumber],
                dataType: .float32)
        }
        let out = g.run(feeds: [x: data], targetTensors: [y], targetOperations: nil)[y]!
        var rounded = [Float](repeating: .nan, count: values.count)
        out.mpsndarray().readBytes(&rounded, strideBytes: nil)
        let mismatches = values.indices.filter { rounded[$0] != Float(Float16(values[$0])) }
        #expect(mismatches.isEmpty, "first: \(mismatches.prefix(5).map { (values[$0], rounded[$0]) })")
    }

    // MARK: - (b) blocked ids

    @Test("Blocked ids are never sampled in either text mode, greedy or sampled")
    func blockedNeverSampled() throws {
        let graphs = try [Self.greedy, Self.sampled].map { try LatentControlGraph(device: device, configuration: $0) }
        var rng = SeededRandomNumberGenerator(seed: 2)
        var logits = Self.randomLogits(rng: &rng)
        for id in [Self.thinkOpen, Self.thinkClose, Self.latentOpen, Self.latentClose] {
            logits[Int(id)] = 30
        }
        upload(logits)
        presence.reset(to: [])
        for graph in graphs {
            for mode in [Mode.textOutsideThink, .textInsideThink] {
                let blocked = mode == .textInsideThink ? Self.sampled.blockedInThink : Self.sampled.blockedOutOfThink
                let allowed = Set([Self.thinkOpen, Self.thinkClose, Self.latentOpen]).subtracting(blocked)
                var sawAllowed = false
                for _ in 0..<500 {
                    let r = graph.run(
                        on: queue, logits: logitsBuffer, presence: presence.buffer, mode: mode,
                        random: Float.random(in: 0..<1, using: &rng))
                    let token = try #require(r.token)
                    #expect(!blocked.contains(token))
                    sawAllowed = sawAllowed || allowed.contains(token)
                }
                // The unblocked special tag of the mode dominates (logit 30 vs ≤ 14).
                #expect(sawAllowed)
            }
        }
    }

    // MARK: - (c) latent readout

    @Test("Latent mode: no token; raw argmax and </latent> flag ignore penalty and mask")
    func latentReadout() throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.sampled)
        var rng = SeededRandomNumberGenerator(seed: 3)
        var logits = Self.randomLogits(rng: &rng)
        logits[Int(Self.latentClose)] = 20
        upload(logits)
        // Penalized and blocked in every text mode — the readout must still see it.
        presence.reset(to: [Self.latentClose])
        for mode in [Mode.latent, .textOutsideThink, .textInsideThink] {
            let r = graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: mode, random: 0.3)
            #expect(r.rawArgmax == Self.latentClose)
            #expect(r.argmaxIsLatentClose)
            if mode == .latent {
                #expect(r.token == nil)
            } else {
                #expect(r.token != nil && r.token != Self.latentClose)
            }
        }

        // Not the argmax → flag off; ties go to the lowest index.
        logits[Int(Self.latentClose)] = 0
        logits[777] = 25
        logits[99] = 25
        upload(logits)
        let r = graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .latent, random: 0.3)
        #expect(r == .init(token: nil, rawArgmax: 99, argmaxIsLatentClose: false))

        // Tie between </latent> and a lower id: lowest index wins, as on the CPU.
        logits[Int(Self.latentClose)] = 25
        upload(logits)
        let tie = graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .latent, random: 0.3)
        #expect(tie.rawArgmax == Self.cpuArgmax(logits))
        #expect(!tie.argmaxIsLatentClose)
    }

    // MARK: - (d) sampled distribution

    @Test("Sampled: draws match CPU CompositeSampler (paired) and, over 20k, the exact distribution (TVD < 0.02)")
    func sampledDistributionMatchesCPU() throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.sampled)
        var setup = SeededRandomNumberGenerator(seed: 4)
        var logits = (0..<Self.vocab).map { _ in Float16(Float.random(in: -8..<4, using: &setup)) }
        // A spread head: ~30 candidates within a few nats so top-k 20 and top-p 0.95 both bind.
        var head: [Int] = []
        for j in 0..<30 {
            let id = Int.random(in: 0..<(Self.vocab - 10), using: &setup)
            head.append(id)
            logits[id] = Float16(12 - 0.12 * Float(j))
        }
        let seen: Set<Int32> = [Int32(head[0]), Int32(head[3]), Int32(head[7])]
        upload(logits)
        presence.reset(to: seen)

        // The CPU path costs ~12 ms a draw in debug at this vocab size, so only the first draws are
        // paired with it; the GPU's distribution is checked against the exact one over all of them.
        let draws = 20_000
        let pairedDraws = 1_000
        let cpuLogits = Self.cpuTextLogits(logits, seen: seen, mode: .textInsideThink, config: Self.sampled)
        let cpuConfig = Self.samplingConfig(Self.sampled)
        var gpuRng = SeededRandomNumberGenerator(seed: 42)
        var cpuRng = SeededRandomNumberGenerator(seed: 42)
        var gpu: [Int32: Int] = [:]
        var cpu: [Int32: Int] = [:]
        var mismatches = 0
        for i in 0..<draws {
            let g = graph.run(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textInsideThink,
                random: Float.random(in: 0..<1, using: &gpuRng))
            let gt = try #require(g.token)
            gpu[gt, default: 0] += 1
            guard i < pairedDraws else { continue }
            var l = cpuLogits
            let ct = CompositeSampler.sample(from: &l, config: cpuConfig, using: &cpuRng)
            cpu[ct, default: 0] += 1
            if gt != ct { mismatches += 1 }
        }

        // Exact sampling distribution of the CPU's text logits, in Double: temperature → top-k →
        // softmax → top-p (preceding mass < p) → renormalize.
        let t = Double(Self.sampled.temperature)
        let topK = Self.cpuLogitsTopK(cpuLogits, k: try #require(Self.sampled.topK))
        let maxLogit = Double(cpuLogits[topK[0]]) / t
        let weights = topK.map { exp(Double(cpuLogits[$0]) / t - maxLogit) }
        let total = weights.reduce(0, +)
        var kept = 0
        var preceding = 0.0
        let topP = Double(try #require(Self.sampled.topP))
        while kept < weights.count && preceding < topP {
            preceding += weights[kept] / total
            kept += 1
        }
        let keptMass = weights.prefix(kept).reduce(0, +)
        let exact = Dictionary(uniqueKeysWithValues: (0..<kept).map { (Int32(topK[$0]), weights[$0] / keptMass) })
        let exactTVD =
            0.5
            * Set(exact.keys).union(gpu.keys).reduce(0) {
                $0 + abs(exact[$1, default: 0] - Double(gpu[$1, default: 0]) / Double(draws))
            }

        print(
            "LatentControlGraph sampled: support GPU \(gpu.count) CPU \(cpu.count) exact \(exact.count), "
                + "GPU-vs-exact TVD \(exactTVD), paired mismatches \(mismatches)/\(pairedDraws)")
        #expect(Set(cpu.keys).isSubset(of: Set(exact.keys)))
        #expect(Set(gpu.keys).isSubset(of: Set(exact.keys)))
        #expect(gpu.count > 1 && gpu.count < 20)
        #expect(mismatches == 0)
        #expect(exactTVD < 0.02)
    }

    /// The k largest indices, descending (ties toward the lower index).
    static func cpuLogitsTopK(_ l: [Float16], k: Int) -> [Int] {
        var best: [Int] = []
        for i in l.indices where best.count < k || l[i] > l[best[best.count - 1]] {
            if best.count == k { best.removeLast() }
            let at = best.firstIndex { l[$0] < l[i] } ?? best.count
            best.insert(i, at: at)
        }
        return best
    }

    // MARK: - (e) presence buffer

    @Test("Penalty applies only to ids in the presence buffer; add/reset maintain the marks")
    func presencePenalty() throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.greedy)
        var logits = [Float16](repeating: -5, count: Self.vocab)
        logits[10] = 5.0  // penalized: 5 / 1.1 = 4.545
        logits[20] = 4.8
        logits[30] = -0.5  // penalized: -0.55
        logits[40] = -0.52
        upload(logits)

        func token(_ ids: [Int32]) -> Int32? {
            presence.reset(to: ids)
            return graph.run(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink, random: 0
            )
            .token
        }
        #expect(token([]) == 10)
        #expect(token([10]) == 20)
        #expect(token([20]) == 10)

        // Negative logits: multiplied by the penalty.
        logits[10] = -5
        logits[20] = -5
        upload(logits)
        #expect(token([]) == 30)
        #expect(token([30]) == 40)
        // -0.5 · 1.1 = -0.55 still beats -0.52 · 1.1 = -0.572.
        let both = token([40, 30])
        #expect(both == 30)
        var dummy = SeededRandomNumberGenerator(seed: 0)
        #expect(
            both == Self.cpuToken(logits, seen: [40, 30], mode: .textOutsideThink, config: Self.greedy, rng: &dummy))

        // Buffer contents: marks only for listed ids; reset clears; out-of-range ignored.
        presence.reset(to: [5, 6])
        presence.add([6, 7, -1, Int32(Self.vocab)])
        let p = presence.buffer.contents().assumingMemoryBound(to: Float16.self)
        #expect(p[5] == Float16(1.1) && p[6] == Float16(1.1) && p[7] == Float16(1.1))
        #expect((0..<Self.vocab).filter { p[$0] != 1 } == [5, 6, 7])
        presence.reset(to: [9])
        #expect((0..<Self.vocab).filter { p[$0] != 1 } == [9])
        #expect(presence.contains(9) && !presence.contains(5))
    }

    // MARK: - (f) top-k / top-p boundaries

    /// Logits that put the given probabilities (at temperature `t`) on ids `0..<probs.count`.
    func uploadDistribution(_ probs: [Double], t: Double) -> [Float16] {
        var logits = [Float16](repeating: -30_000, count: Self.vocab)
        for (i, p) in probs.enumerated() { logits[i * 1000 + 3] = Float16(t * log(p)) }
        upload(logits)
        return logits
    }

    @Test("Top-k keeps exactly k; the (k+1)-th is never drawn")
    func topKBoundary() throws {
        var config = Self.sampled
        config.temperature = 1
        config.topP = nil
        config.topK = 3
        let graph = try LatentControlGraph(device: device, configuration: config)
        // Four near-equal candidates: without top-k the 4th would get ~25%.
        let logits = uploadDistribution([0.27, 0.25, 0.24, 0.23], t: 1)
        presence.reset(to: [])
        var rng = SeededRandomNumberGenerator(seed: 5)
        var counts: [Int32: Int] = [:]
        for _ in 0..<3000 {
            let r = graph.run(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink,
                random: Float.random(in: 0..<1, using: &rng))
            counts[try #require(r.token), default: 0] += 1
        }
        #expect(Set(counts.keys) == [3, 1003, 2003])
        // r = 0 → the top token; r just below 1 → the last kept token.
        let first = graph.run(
            on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink, random: 0)
        let last = graph.run(
            on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink,
            random: Float(1).nextDown)
        #expect(first.token == 3)
        #expect(last.token == 2003)
        var gpuRng = SeededRandomNumberGenerator(seed: 55)
        var cpuRng = SeededRandomNumberGenerator(seed: 55)
        for _ in 0..<500 {
            let g = graph.run(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink,
                random: Float.random(in: 0..<1, using: &gpuRng))
            #expect(g.token == Self.cpuToken(logits, seen: [], mode: .textOutsideThink, config: config, rng: &cpuRng))
        }
    }

    @Test("Top-p keeps while the preceding mass < p, always keeps the first, renormalizes")
    func topPBoundary() throws {
        var config = Self.sampled
        config.temperature = 1
        config.topK = 20
        config.topP = 0.5
        let graph = try LatentControlGraph(device: device, configuration: config)
        // probs 0.4, 0.3, 0.2, 0.1: preceding mass 0, 0.4, 0.7, 0.9 → keep {0.4, 0.3} → 4/7, 3/7.
        let logits = uploadDistribution([0.4, 0.3, 0.2, 0.1], t: 1)
        presence.reset(to: [])
        func token(_ r: Float) -> Int32? {
            graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink, random: r)
                .token
        }
        #expect(token(0) == 3)
        #expect(token(0.56) == 3)  // < 4/7 = 0.5714
        #expect(token(0.59) == 1003)
        #expect(token(Float(1).nextDown) == 1003)

        // GPU and CPU agree draw for draw with the same random stream.
        var gpuRng = SeededRandomNumberGenerator(seed: 6)
        var cpuRng = SeededRandomNumberGenerator(seed: 6)
        for _ in 0..<500 {
            let g = token(Float.random(in: 0..<1, using: &gpuRng))
            let c = Self.cpuToken(logits, seen: [], mode: .textOutsideThink, config: config, rng: &cpuRng)
            #expect(g == c)
        }

        // p below the top probability: only the first survives.
        config.topP = 0.05
        let narrow = try LatentControlGraph(device: device, configuration: config)
        for r: Float in [0, 0.5, Float(1).nextDown] {
            let t = narrow.run(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textOutsideThink, random: r)
            #expect(t.token == 3)
        }
    }

    // MARK: - Execution paths

    @Test("runAsync, command-buffer encode and a logits offset give the same result as run")
    func executionPaths() async throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.sampled)
        var rng = SeededRandomNumberGenerator(seed: 7)
        let logits = Self.randomLogits(rng: &rng)
        upload(logits)
        presence.reset(to: Self.randomSeen(rng: &rng, count: 300))
        let expected = graph.run(
            on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textInsideThink, random: 0.37)

        let asyncResult: LatentControlGraph.Result? = await withCheckedContinuation { cont in
            graph.runAsync(
                on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textInsideThink, random: 0.37
            ) { result, _ in cont.resume(returning: result) }
        }
        #expect(asyncResult == expected)

        let commandBuffer = MPSCommandBuffer(from: queue)
        graph.encode(
            to: commandBuffer, logits: logitsBuffer, presence: presence.buffer, mode: .textInsideThink, random: 0.37)
        commandBuffer.commit()
        await commandBuffer.completed()
        #expect(LatentControlGraph.Result(buffer: graph.outputBuffer) == expected)

        // The same logits as row 2 of a [3, V] buffer, bound in place.
        let rowBytes = Self.vocab * MemoryLayout<Float16>.size
        let batched = try #require(device.makeBuffer(length: 3 * rowBytes, options: .storageModeShared))
        logits.withUnsafeBytes {
            batched.contents().advanced(by: 2 * rowBytes).copyMemory(from: $0.baseAddress!, byteCount: rowBytes)
        }
        let offset = graph.run(
            on: queue, logits: batched, logitsOffset: 2 * rowBytes, presence: presence.buffer, mode: .textInsideThink,
            random: 0.37)
        #expect(offset == expected)
    }

    // MARK: - Micro-benchmark

    @Test("Benchmark: mean synchronous latency per call at V = 151671")
    func benchmark() throws {
        let graph = try LatentControlGraph(device: device, configuration: Self.sampled)
        var rng = SeededRandomNumberGenerator(seed: 8)
        let logits = Self.randomLogits(rng: &rng)
        let seen = Self.randomSeen(rng: &rng, count: 2000)
        upload(logits)
        presence.reset(to: seen)
        for _ in 0..<20 {
            graph.run(on: queue, logits: logitsBuffer, presence: presence.buffer, mode: .textInsideThink, random: 0.5)
        }
        let iterations = 500
        let clock = ContinuousClock()
        let modes: [Mode] = [.textOutsideThink, .textInsideThink, .latent]
        let gpu = clock.measure {
            for i in 0..<iterations {
                graph.run(
                    on: queue, logits: logitsBuffer, presence: presence.buffer, mode: modes[i % 3],
                    random: Float.random(in: 0..<1, using: &rng))
            }
        }
        var cpuRng = SeededRandomNumberGenerator(seed: 9)
        let cpu = clock.measure {
            for _ in 0..<100 {
                _ = Self.cpuToken(logits, seen: seen, mode: .textInsideThink, config: Self.sampled, rng: &cpuRng)
            }
        }
        func ms(_ d: Duration, _ n: Int) -> Double {
            (Double(d.components.seconds) * 1e3 + Double(d.components.attoseconds) / 1e15) / Double(n)
        }
        let gpuMs = ms(gpu, iterations)
        let cpuMs = ms(cpu, 100)
        print("LatentControlGraph benchmark: GPU sync \(gpuMs) ms/call, CPU path \(cpuMs) ms/call (V=\(Self.vocab))")
        #expect(gpuMs > 0)
    }
}

/// `LatentPipelineControlGraph`: the step decision, state transition, next inputs and presence
/// update of the pipelined latent-reasoning loop.
@Suite("LatentControlGraph pipelined step", .serialized, .enabled(if: !CIEnvironment.isVM))
struct LatentControlGraphPipelinedTests {
    typealias Record = LatentPipelineControlGraph.Record

    // A small vocabulary.
    static let vocab = 64
    static let eos: Int32 = 0
    static let a: Int32 = 1
    static let b: Int32 = 2
    static let latentOpen: Int32 = 60
    static let latentClose: Int32 = 61
    static let thinkOpen: Int32 = 62
    static let thinkClose: Int32 = 63

    static func reasoning(temperature: Double = 0, min: Int = 2, max: Int = 4) -> LatentReasoningConfig {
        LatentReasoningConfig(
            latentOpenTokenId: latentOpen, latentCloseTokenId: latentClose, thinkOpenTokenId: thinkOpen,
            thinkCloseTokenId: thinkClose, eosTokenIds: [eos], minLatentSteps: min, maxLatentSteps: max,
            maxResponseTokens: 8, temperature: temperature)
    }

    let device: MTLDevice
    let queue: MTLCommandQueue
    let logits: MTLBuffer
    let records: [MTLBuffer]
    let presence: [MTLBuffer]
    let randoms: MTLBuffer

    init() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        func buffer(_ length: Int) throws -> MTLBuffer {
            try #require(device.makeBuffer(length: length, options: .storageModeShared))
        }
        self.device = device
        queue = try #require(device.makeCommandQueue())
        logits = try buffer(Self.vocab * 2)
        records = [try buffer(64), try buffer(64)]
        presence = [try buffer(Self.vocab * 2), try buffer(Self.vocab * 2)]
        randoms = try buffer(8 * 4)
    }

    /// Logits peaking at `top` (100) with `second` at 50.
    static func peaked(_ top: Int32, second: Int32? = nil) -> [Float16] {
        var l = [Float16](repeating: 0, count: vocab)
        l[Int(top)] = 100
        if let second { l[Int(second)] = 50 }
        return l
    }

    /// Runs one step from `state` and returns the record it wrote and the presence table after it.
    func step(
        _ graph: LatentPipelineControlGraph, logits values: [Float16], state: LatentStepState,
        seen: [Int32] = [], draws: [Float] = Array(repeating: 0.5, count: 8)
    ) throws -> (Record, [Float16]) {
        values.withUnsafeBytes { logits.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let marker = graph.configuration.presenceMarker
        let p = presence[0].contents().assumingMemoryBound(to: Float16.self)
        p.update(repeating: 1, count: Self.vocab)
        for id in seen { p[Int(id)] = marker }
        presence[1].contents().assumingMemoryBound(to: Float16.self).update(repeating: 0, count: Self.vocab)
        let r = randoms.contents().assumingMemoryBound(to: Float.self)
        for (i, d) in draws.enumerated() { r[i] = d }
        Record(state: state, nextInput: -7).write(to: records[0])
        graph.run(
            on: queue, logits: graph.logitsData(logits), presence: graph.presenceData(presence[0]),
            record: graph.recordData(records[0]), randoms: graph.randomsData(randoms),
            recordOut: graph.recordData(records[1]), presenceOut: graph.presenceData(presence[1]))
        let out = presence[1].contents().assumingMemoryBound(to: Float16.self)
        return (Record(buffer: records[1]), Array(UnsafeBufferPointer(start: out, count: Self.vocab)))
    }

    static func text(inThink: Bool, textSteps: Int = 0) -> LatentStepState {
        LatentStepState(latent: false, inThink: inThink, latentSteps: 0, textSteps: textSteps)
    }

    static func latent(steps: Int, textSteps: Int = 3) -> LatentStepState {
        LatentStepState(latent: true, inThink: true, latentSteps: steps, textSteps: textSteps)
    }

    /// The presence table with `ids` marked.
    func marked(_ graph: LatentPipelineControlGraph, _ ids: [Int32]) -> [Float16] {
        var p = [Float16](repeating: 1, count: Self.vocab)
        for id in ids { p[Int(id)] = graph.configuration.presenceMarker }
        return p
    }

    @Test("Text mode: the sampled token is the next input, marked in presence; one text step counted")
    func textStep() throws {
        let graph = try LatentPipelineControlGraph(
            device: device, configuration: .init(Self.reasoning(), vocabSize: Self.vocab))
        let (record, presence) = try step(
            graph, logits: Self.peaked(Self.a), state: Self.text(inThink: true, textSteps: 2), seen: [Self.b])
        #expect(
            record
                == Record(
                    nextInput: Self.a, useLatent: 0, latent: 0, inThink: 1, latentSteps: 0, textSteps: 3,
                    event: LatentStepReport.Event.text.rawValue, rawArgmax: Self.a))
        #expect(presence == marked(graph, [Self.a, Self.b]))
        #expect(
            try record.report()
                == LatentStepReport(
                    event: .text, token: Self.a, readout: Self.a, state: Self.text(inThink: true, textSteps: 3)))
    }

    @Test("Text mode: <think> and </think> set and clear the think state; <latent> enters latent mode")
    func textTransitions() throws {
        let graph = try LatentPipelineControlGraph(
            device: device, configuration: .init(Self.reasoning(), vocabSize: Self.vocab))
        let opened = try step(graph, logits: Self.peaked(Self.thinkOpen), state: Self.text(inThink: false)).0
        #expect(opened.nextInput == Self.thinkOpen && opened.inThink == 1 && opened.latent == 0)
        let closed = try step(graph, logits: Self.peaked(Self.thinkClose), state: Self.text(inThink: true)).0
        #expect(closed.nextInput == Self.thinkClose && closed.inThink == 0 && closed.latent == 0)
        // <latent> is fed as a token; the next step is the span's first latent-mode step.
        let entered = try step(graph, logits: Self.peaked(Self.latentOpen), state: Self.text(inThink: true))
        #expect(
            entered.0
                == Record(
                    nextInput: Self.latentOpen, useLatent: 0, latent: 1, inThink: 1, latentSteps: 0, textSteps: 1,
                    event: 0, rawArgmax: Self.latentOpen))
        #expect(entered.1 == marked(graph, [Self.latentOpen]))
    }

    @Test("Text mode masks by the think state: <latent> and </think> outside, <think> inside, </latent> always")
    func textMasks() throws {
        let graph = try LatentPipelineControlGraph(
            device: device, configuration: .init(Self.reasoning(), vocabSize: Self.vocab))
        for (top, inThink) in [
            (Self.latentOpen, false), (Self.thinkClose, false), (Self.thinkOpen, true), (Self.latentClose, true),
            (Self.latentClose, false),
        ] {
            let record = try step(graph, logits: Self.peaked(top, second: Self.b), state: Self.text(inThink: inThink)).0
            #expect(record.nextInput == Self.b, "\(top) in think \(inThink)")
            #expect(record.rawArgmax == top)
        }
    }

    @Test("Latent mode: continue before min, anchor exit from min on, forced exit at max; presence and draws untouched")
    func latentTransitions() throws {
        let graph = try LatentPipelineControlGraph(
            device: device, configuration: .init(Self.reasoning(min: 2, max: 4), vocabSize: Self.vocab))
        // </latent> read out before min_latent_steps: stay latent.
        let early = try step(graph, logits: Self.peaked(Self.latentClose), state: Self.latent(steps: 1), seen: [Self.a])
        #expect(
            early.0
                == Record(
                    nextInput: 0, useLatent: 1, latent: 1, inThink: 1, latentSteps: 2, textSteps: 3,
                    event: LatentStepReport.Event.latent.rawValue, rawArgmax: Self.latentClose))
        #expect(early.1 == marked(graph, [Self.a]))
        // From min_latent_steps on: anchor exit, </latent> fed and marked.
        let anchor = try step(
            graph, logits: Self.peaked(Self.latentClose), state: Self.latent(steps: 2), seen: [Self.a])
        #expect(
            anchor.0
                == Record(
                    nextInput: Self.latentClose, useLatent: 0, latent: 0, inThink: 1, latentSteps: 0, textSteps: 3,
                    event: LatentStepReport.Event.anchorExit.rawValue, rawArgmax: Self.latentClose))
        #expect(anchor.1 == marked(graph, [Self.a, Self.latentClose]))
        // Another readout: stay latent below max_latent_steps, forced exit at it.
        let stay = try step(graph, logits: Self.peaked(Self.a), state: Self.latent(steps: 3)).0
        #expect(stay.event == LatentStepReport.Event.latent.rawValue && stay.latentSteps == 4 && stay.useLatent == 1)
        let forced = try step(graph, logits: Self.peaked(Self.a), state: Self.latent(steps: 4))
        #expect(
            forced.0
                == Record(
                    nextInput: Self.latentClose, useLatent: 0, latent: 0, inThink: 1, latentSteps: 0, textSteps: 3,
                    event: LatentStepReport.Event.forcedExit.rawValue, rawArgmax: Self.a))
        #expect(forced.1 == marked(graph, [Self.latentClose]))
        // At max_latent_steps the cap wins over the anchor readout.
        let both = try step(graph, logits: Self.peaked(Self.latentClose), state: Self.latent(steps: 4)).0
        #expect(both.event == LatentStepReport.Event.forcedExit.rawValue)
    }

    @Test("max_latent_steps 0: no forced exit")
    func uncapped() throws {
        let graph = try LatentPipelineControlGraph(
            device: device, configuration: .init(Self.reasoning(min: 2, max: 0), vocabSize: Self.vocab))
        let record = try step(graph, logits: Self.peaked(Self.a), state: Self.latent(steps: 10_000)).0
        #expect(record.event == LatentStepReport.Event.latent.rawValue && record.latentSteps == 10_001)
        let anchor = try step(graph, logits: Self.peaked(Self.latentClose), state: Self.latent(steps: 10_000)).0
        #expect(anchor.event == LatentStepReport.Event.anchorExit.rawValue)
    }

    @Test(
        "Sampled text steps take draw randoms[textSteps] (clamped to the table); the token matches LatentControlGraph")
    func drawIndex() throws {
        let config = Self.reasoning(temperature: 0.6)
        let graph = try LatentPipelineControlGraph(device: device, configuration: .init(config, vocabSize: Self.vocab))
        let single = try LatentControlGraph(
            device: device, configuration: LatentControlGraph.Configuration(config, vocabSize: Self.vocab))
        // p(a) ≈ 0.75, p(b) ≈ 0.25.
        var logits = [Float16](repeating: -20, count: Self.vocab)
        logits[Int(Self.a)] = 10
        logits[Int(Self.b)] = 9.34
        let draws: [Float] = [0.1, 0.9, 0.2, 0.95, 0.3, 0.8, 0.4, 0.99]
        for textSteps in 0..<10 {
            let record = try step(
                graph, logits: logits, state: Self.text(inThink: false, textSteps: textSteps), draws: draws
            ).0
            let draw = draws[min(textSteps, draws.count - 1)]
            #expect(record.nextInput == (draw < 0.74 ? Self.a : Self.b), "draw \(draw)")
            let presence = try LatentPresenceBuffer(device: device, vocabSize: Self.vocab, penalty: 1.1)
            let reference = single.run(
                on: queue, logits: self.logits, presence: presence.buffer, mode: .textOutsideThink, random: draw)
            #expect(record.nextInput == reference.token)
            #expect(record.textSteps == Int32(textSteps + 1))
        }
    }

    @Test("At V = 151671, text tokens and readouts equal LatentControlGraph's, greedy and sampled")
    func matchesSingleStepGraph() throws {
        let vocab = LatentControlGraphTests.vocab
        let reasoning = LatentControlGraphTests.reasoning
        let logits = try #require(device.makeBuffer(length: vocab * 2, options: .storageModeShared))
        let records = try (0..<2).map { _ in try #require(device.makeBuffer(length: 64, options: .storageModeShared)) }
        let presenceOut = try #require(device.makeBuffer(length: vocab * 2, options: .storageModeShared))
        let randoms = try #require(
            device.makeBuffer(length: reasoning.maxResponseTokens * 4, options: .storageModeShared))
        let presence = try LatentPresenceBuffer(device: device, vocabSize: vocab, penalty: 1.1)
        var rng = SeededRandomNumberGenerator(seed: 11)
        for temperature in [0.0, 0.6] {
            var config = reasoning
            config.temperature = temperature
            let graph = try LatentPipelineControlGraph(device: device, configuration: .init(config, vocabSize: vocab))
            let single = try LatentControlGraph(
                device: device, configuration: LatentControlGraph.Configuration(config, vocabSize: vocab))
            for i in 0..<12 {
                let values = LatentControlGraphTests.randomLogits(rng: &rng)
                values.withUnsafeBytes { logits.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                presence.reset(to: LatentControlGraphTests.randomSeen(rng: &rng, count: 500))
                let draw = Float.random(in: 0..<1, using: &rng)
                randoms.contents().assumingMemoryBound(to: Float.self)[i] = draw
                let inThink = i % 2 == 0
                Record(
                    state: LatentStepState(latent: false, inThink: inThink, latentSteps: 0, textSteps: i), nextInput: 0
                )
                .write(to: records[0])
                graph.run(
                    on: queue, logits: graph.logitsData(logits), presence: graph.presenceData(presence.buffer),
                    record: graph.recordData(records[0]), randoms: graph.randomsData(randoms),
                    recordOut: graph.recordData(records[1]), presenceOut: graph.presenceData(presenceOut))
                let record = Record(buffer: records[1])
                let reference = single.run(
                    on: queue, logits: logits, presence: presence.buffer,
                    mode: inThink ? .textInsideThink : .textOutsideThink, random: draw)
                #expect(record.nextInput == reference.token, "temperature \(temperature) vector \(i)")
                #expect(record.rawArgmax == reference.rawArgmax)
            }
        }
    }
}
