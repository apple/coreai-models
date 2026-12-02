// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Metal

/// One forward input of a latent-reasoning trajectory.
package enum LatentReasoningStepInput: Sendable, Equatable {
    /// Token IDs: a prompt, a tool observation, or one sampled token.
    case tokens([Int32])
    /// One latent step: the previous step's `latent_next` fed back as the input embedding, on the
    /// GPU.
    case latent
}

/// Where a step's last-position logits live: `vocabSize` float16 values at `offset` in `buffer`.
/// Valid once the step's work on the stepper's `commandQueue` completes, until the next step.
package struct LatentReasoningLogits {
    package var buffer: MTLBuffer
    package var offset: Int

    package init(buffer: MTLBuffer, offset: Int) {
        self.buffer = buffer
        self.offset = offset
    }

    /// CPU copy (waits for nothing: read only after the queue's work completed).
    package func copy(count: Int) -> [Float16] {
        let p = buffer.contents().advanced(by: offset).assumingMemoryBound(to: Float16.self)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }
}

/// A single-trajectory decoder: the KV cache persists across steps, and every step advances the
/// position by its input length (one per latent step).
package protocol LatentReasoningStepper: AnyObject {
    /// The queue the steps run on, in order; the decoder's control graph runs on it too.
    var commandQueue: MTLCommandQueue { get }
    var vocabSize: Int { get }
    /// Clears the KV cache and rewinds to position 0.
    func resetTrajectory() async throws
    /// Encodes one forward and returns where its last-position logits will be.
    func step(_ input: LatentReasoningStepInput) async throws -> LatentReasoningLogits
    /// CPU copy of the last step's `latent_next` (waits for the step).
    func latentNext() async -> [Float16]
}

/// The decoder state a latent-reasoning step leaves for the next one, as the pipelined control graph
/// carries it on the GPU.
package struct LatentStepState: Equatable, Sendable {
    /// Latent mode (the next step is a latent-mode step); text mode otherwise.
    package var latent: Bool
    package var inThink: Bool
    /// Latent vectors fed in the open span.
    package var latentSteps: Int
    /// Text steps so far: the index of the next text step's uniform draw.
    package var textSteps: Int

    package init(latent: Bool, inThink: Bool, latentSteps: Int, textSteps: Int) {
        self.latent = latent
        self.inThink = inThink
        self.latentSteps = latentSteps
        self.textSteps = textSteps
    }
}

/// What one pipelined step decided, read back by the CPU after the GPU ran it.
package struct LatentStepReport: Equatable, Sendable {
    package enum Event: Int32, Sendable {
        /// Text mode sampled `token`.
        case text = 0
        /// Latent mode stays latent: the next input is `latent_next`.
        case latent = 1
        /// Latent mode exits on the `</latent>` readout; `token` is `</latent>`.
        case anchorExit = 2
        /// Latent mode exits at `max_latent_steps`; `token` is `</latent>`.
        case forcedExit = 3
    }

    package var event: Event
    /// The next step's input id (the sampled token, or `</latent>` on an exit); unused on a latent step.
    package var token: Int32
    /// The raw-logit argmax of the step (the exit readout in latent mode).
    package var readout: Int32
    /// The state after the step.
    package var state: LatentStepState

    package init(event: Event, token: Int32, readout: Int32, state: LatentStepState) {
        self.event = event
        self.token = token
        self.readout = readout
        self.state = state
    }
}

/// Decode throughput of one pipelined run: `steps` single-position steps over `seconds`, from the
/// completion of the run's first step (the fed tokens' forward) to that of its last reported step.
package struct LatentPipelineTiming: Equatable, Sendable {
    package var steps: Int
    package var seconds: Double

    package init(steps: Int, seconds: Double) {
        self.steps = steps
        self.seconds = seconds
    }
}

/// A single-trajectory decoder that runs ahead of the CPU: each step's control graph samples (or
/// decides the latent exit), updates the state and the presence table, and writes the next step's
/// inputs on the GPU, so the next forward is encoded before the CPU has read the step.
package protocol LatentReasoningPipeline: AnyObject {
    var commandQueue: MTLCommandQueue { get }
    var vocabSize: Int { get }
    /// Clears the KV cache, rewinds to position 0, and loads the uniform draws of the trajectory's
    /// text steps (`randoms[i]` for the i-th).
    func resetTrajectory(randoms: [Float]) async throws
    /// Feeds `tokens` (non-empty) from `state`, with the context's repetition-penalty marks
    /// `presence`, then runs steps until `onStep` returns false or `maxSteps` steps were reported.
    /// `onStep` sees every step in order; steps run past the stop are discarded. On return the GPU is
    /// idle and the KV cache ends with the input of the last reported step.
    func run(
        feeding tokens: [Int32], from state: LatentStepState, presence: LatentPresenceBuffer, maxSteps: Int,
        onStep: (LatentStepReport) throws -> Bool
    ) async throws -> LatentPipelineTiming
}
