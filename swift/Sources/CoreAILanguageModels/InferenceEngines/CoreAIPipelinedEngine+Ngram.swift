// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Metal

/// The pipelined engine's `ngram_ids` input: the hashed n-gram row ids of each step's tokens.
///
/// Both buffers are indexed by absolute position, as the engine's token buffer is, so a step's region
/// never overlaps one still in flight:
/// - `tokensBuffer` holds the token at every processed position, which the ids of the next two read;
/// - `idsBuffer` holds `headCount` row ids per position, and each step binds its own rows.
///
/// A prompt step's tokens are known on the CPU, which records them and writes their ids
/// (``writeIDs(of:at:)``). A decode step's token is the previous step's sample, still on the GPU, so
/// a small kernel queued between that sampler and the step's graph call reads it, records it and
/// writes its ids (``encodeDecodeStep(sampledTokenIn:at:on:)``), the way the graph call reads its
/// `input_ids` straight from the sampler's output.
final class NgramPipelinedInputs: @unchecked Sendable {
    // @unchecked: the buffers are written only by the engine that owns this object, under its
    // single-owner rule, and by kernels the engine orders on its queue.
    let hasher: NgramHasher
    let tokensBuffer: MTLBuffer
    let idsBuffer: MTLBuffer
    /// The strides the graph input takes for a shape: the input descriptor's preferred strides.
    private let stridesForShape: @Sendable ([Int]) throws -> [Int]
    private let pipeline: MTLComputePipelineState
    private let capacity: Int

    convenience init(
        device: MTLDevice, hasher: NgramHasher, descriptor: NDArrayDescriptor, maxContextLength: Int
    ) throws {
        try self.init(device: device, hasher: hasher, maxContextLength: maxContextLength) {
            try resolvedStrides(descriptor: descriptor, shape: $0)
        }
    }

    /// `stridesForShape` stands in for the graph's input descriptor, which tests can't build.
    init(
        device: MTLDevice, hasher: NgramHasher, maxContextLength: Int,
        stridesForShape: @escaping @Sendable ([Int]) throws -> [Int]
    ) throws {
        let headCount = hasher.headCount
        // Rows are packed back to back at their positions, so the graph must read them that way.
        let strides = try stridesForShape([1, 2, headCount])
        guard strides.count == 3, strides[1] == headCount, strides[2] == 1 else {
            throw InferenceRuntimeError.invalidInputType(
                "'\(NgramHasher.inputName)' needs packed rows of \(headCount) ids, got strides \(strides)")
        }
        let tokensLength = max(maxContextLength, 1) * MemoryLayout<Int32>.size
        let idsLength = max(maxContextLength, 1) * headCount * MemoryLayout<Int32>.size
        guard let tokens = device.makeBuffer(length: tokensLength, options: .storageModeShared),
            let ids = device.makeBuffer(length: idsLength, options: .storageModeShared)
        else {
            throw InferenceRuntimeError.bufferAllocationFailed("ngram ids (\(tokensLength + idsLength) bytes)")
        }
        let library = try device.makeLibrary(source: Self.kernelSource, options: nil)
        guard let function = library.makeFunction(name: Self.kernelName) else {
            throw InferenceRuntimeError.functionNotFound(Self.kernelName)
        }
        self.pipeline = try device.makeComputePipelineState(function: function)
        guard headCount <= pipeline.maxTotalThreadsPerThreadgroup else {
            throw InferenceRuntimeError.invalidArgument(
                "\(headCount) n-gram heads exceed one threadgroup (\(pipeline.maxTotalThreadsPerThreadgroup))")
        }
        self.hasher = hasher
        self.stridesForShape = stridesForShape
        self.tokensBuffer = tokens
        self.idsBuffer = ids
        self.capacity = maxContextLength
    }

    /// Records `tokens` as the ones at `position` on. The caller makes sure no GPU work in flight
    /// reads or writes those positions.
    func recordTokens(_ tokens: some Collection<Int32>, at position: Int) {
        precondition(position >= 0 && position + tokens.count <= capacity, "n-gram token record overflow")
        let record = tokensBuffer.contents().bindMemory(to: Int32.self, capacity: capacity)
        for (offset, token) in tokens.enumerated() { record[position + offset] = token }
    }

    /// Records `tokens`, run at `position`, and writes their row ids, on the CPU. The two positions
    /// before must be final: the caller makes sure no kernel that writes them is still in flight.
    func writeIDs(of tokens: some Collection<Int32>, at position: Int) {
        precondition(position >= 0 && position + tokens.count <= capacity, "n-gram ids overflow")
        let record = tokensBuffer.contents().bindMemory(to: Int32.self, capacity: capacity)
        let context = hasher.context(after: UnsafeBufferPointer(start: record, count: position))
        let ids = idsBuffer.contents().bindMemory(to: Int32.self, capacity: capacity * hasher.headCount)
        hasher.writeRowIDs(of: tokens, after: context, into: ids + position * hasher.headCount)
        recordTokens(tokens, at: position)
    }

    /// Writes row 0 ids for `count` positions from 0, for warmup steps, which need valid ids but not
    /// real ones.
    func writeWarmupIDs(count: Int) {
        let ids = idsBuffer.contents().bindMemory(to: Int32.self, capacity: capacity * hasher.headCount)
        ids.update(repeating: 0, count: min(count, capacity) * hasher.headCount)
    }

    /// Queues the kernel that reads the token at the start of `sampled`, records it at `position` and
    /// writes its ids. Call after the step that samples the token has queued its sampler, and before
    /// the graph call that reads the ids.
    func encodeDecodeStep(sampledTokenIn sampled: MTLBuffer, at position: Int, on queue: MTLCommandQueue) throws {
        precondition(position >= 0 && position < capacity, "n-gram ids overflow")
        guard let commandBuffer = queue.makeCommandBuffer(),
            let encoder = commandBuffer.makeComputeCommandEncoder()
        else {
            throw InferenceRuntimeError.invalidState("Failed to encode the n-gram ids kernel")
        }
        commandBuffer.label = "ngram_ids"
        let headCount = hasher.headCount
        let config = hasher.config
        var multipliers = config.multipliers
        var primes = hasher.primes.map { UInt32($0) }
        var wordModPrimes = hasher.wordModPrimes.map { UInt32($0) }
        var scalars: [Int32] = [
            Int32(position), config.eosTokenId, config.initialHistory[0], config.initialHistory[1],
            Int32(config.headsPerNgram),
        ]
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(sampled, offset: 0, index: 0)
        encoder.setBuffer(tokensBuffer, offset: 0, index: 1)
        encoder.setBuffer(idsBuffer, offset: position * headCount * MemoryLayout<Int32>.size, index: 2)
        encoder.setBytes(&multipliers, length: multipliers.count * MemoryLayout<UInt64>.size, index: 3)
        encoder.setBytes(&primes, length: primes.count * MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&wordModPrimes, length: wordModPrimes.count * MemoryLayout<UInt32>.size, index: 5)
        encoder.setBytes(&scalars, length: scalars.count * MemoryLayout<Int32>.size, index: 6)
        let threads = MTLSize(width: headCount, height: 1, depth: 1)
        encoder.dispatchThreads(threads, threadsPerThreadgroup: threads)
        encoder.endEncoding()
        commandBuffer.commit()
    }

    /// The strides of the `ngram_ids` value for a step of `queryLength` tokens. Resolve before
    /// anything that can't be undone, as the engine resolves its other strides.
    func strides(queryLength: Int) throws -> [Int] {
        try stridesForShape([1, queryLength, hasher.headCount])
    }

    /// The `ngram_ids` value of the step at `position`.
    func value(at position: Int, queryLength: Int, strides: [Int]) -> InferenceFunction.AsyncValue {
        unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: idsBuffer,
            byteOffset: position * hasher.headCount * MemoryLayout<Int32>.size,
            scalarType: .int32,
            shape: [1, queryLength, hasher.headCount],
            strides: strides)
    }

    private static let kernelName = "ngram_decode_step"

    /// Computes a decode step's row ids on the GPU, one thread per head, so the step does not wait
    /// for its sampled token to reach the CPU. Must match ``NgramHasher`` bit for bit.
    /// Thread 0 also stores the token at `position`; no thread reads that slot, so there is no race.
    private static let kernelSource = """
        #include <metal_stdlib>
        using namespace metal;

        // token * m as (low, high) 64-bit halves; token ids are non-negative.
        static inline ulong2 product(int token, ulong m) {
            ulong t = ulong(uint(token));
            return ulong2(t * m, mulhi(t, m));
        }

        // scalars: position, eos, initial_history[0], initial_history[1], heads_per_ngram.
        kernel void ngram_decode_step(
            device const int* sampled [[buffer(0)]],
            device int* tokens [[buffer(1)]],
            device int* ids [[buffer(2)]],
            constant ulong* multipliers [[buffer(3)]],
            constant uint* primes [[buffer(4)]],
            constant uint* wordModPrimes [[buffer(5)]],
            constant int* scalars [[buffer(6)]],
            uint head [[thread_position_in_grid]])
        {
            int position = scalars[0];
            int eos = scalars[1];
            int t0 = sampled[0];
            int t1 = position >= 1 ? tokens[position - 1] : scalars[3];
            int t2 = position >= 2 ? tokens[position - 2] : (position == 1 ? scalars[3] : scalars[2]);
            if (t1 == eos) {
                t2 = eos;
            }
            ulong2 value = product(t0, multipliers[0]) ^ product(t1, multipliers[1]);
            if (head >= uint(scalars[4])) {
                value ^= product(t2, multipliers[2]);
            }
            ulong p = ulong(primes[head]);
            // value = high * 2^64 + low, so value mod p = (high mod p) * (2^64 mod p) + low mod p.
            ulong r = ((value.y % p) * ulong(wordModPrimes[head]) % p + value.x % p) % p;
            ids[head] = int(r);
            if (head == 0) {
                tokens[position] = t0;
            }
        }
        """
}
