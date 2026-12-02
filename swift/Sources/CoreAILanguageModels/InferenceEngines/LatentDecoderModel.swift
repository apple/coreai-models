// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation
@preconcurrency import Metal

/// The `decoder_inputs: ids_or_latent` decoder of a latent-reasoning bundle on its own Metal queue:
/// `main(input_ids, position_ids, latent_in, use_latent) -> (logits, latent_next)` with
/// `h0 = use_latent ? latent_in : embed(input_ids)`, the required id-only `prefill` graph (KV-cache
/// fill, no outputs), the KV cache, and the position. The engines bind the step buffers; every
/// encode goes on `stream`, in order.
final class LatentDecoderModel {
    /// Decoder output carrying the next latent input embedding of every position, `[1, q, hidden]`;
    /// the runtime feeds back the last row.
    static let latentOutputName = "latent_next"
    private let latentDesc: NDArrayDescriptor
    /// `main` inputs beside the token ids and position ids.
    static let latentInputName = "latent_in"
    static let useLatentInputName = "use_latent"

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let stream: ComputeStream
    let vocabSize: Int
    let hiddenSize: Int
    /// Tokens per prefill chunk.
    let chunkSize: Int
    let maxContextLength: Int
    let useLatentType: NDArray.ScalarType
    /// Positions in the KV cache: the next forward starts here.
    private(set) var position = 0

    private let function: InferenceFunction
    private let prefillFunction: InferenceFunction
    private let inputIdsName: String
    private let positionIdsName: String
    private let logitsName: String
    private let keyCacheName: String
    private let valueCacheName: String
    private let keyCacheScalarType: NDArray.ScalarType
    private let valueCacheScalarType: NDArray.ScalarType
    private let positionIdsDesc: NDArrayDescriptor
    private let logitsDesc: NDArrayDescriptor
    private let tokenIdsDesc: NDArrayDescriptor
    private var kvCache: any CoreAIKVCache
    /// `[0, 1, …, maxContextLength - 1]`; every forward binds its `0..<position+q` prefix.
    private let positionsBuffer: MTLBuffer
    /// Token ids at their absolute position, so in-flight forwards never share a region.
    private let tokensBuffer: MTLBuffer

    init(config: ModelConfig, main preparedModel: PreparedModel, options: EngineOptions, queueLabel: String) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw InferenceRuntimeError.genericError("Failed to create Metal device / command queue")
        }
        queue.label = queueLabel
        let model = preparedModel.model
        guard let descriptor = model.functionDescriptor(for: config.function) else {
            throw InferenceRuntimeError.functionNotFound(config.function)
        }
        guard let fn = try model.loadFunction(named: config.function) else {
            throw InferenceRuntimeError.functionNotFound(config.function)
        }

        // States: one key/value pair.
        let classified = StateHandlerFactory.classifyStates(descriptor: descriptor, stateKinds: config.states)
        try StateHandlerFactory.validateKinds(classified, descriptor: descriptor)
        let kvNames = classified.filter { $0.kind == .kvCache }.map(\.name)
        guard descriptor.stateNames.count == 2, kvNames.count == 2,
            case .ndArray(let keyDesc) = descriptor.stateDescriptor(of: kvNames[0]),
            case .ndArray(let valueDesc) = descriptor.stateDescriptor(of: kvNames[1])
        else {
            throw InferenceRuntimeError.invalidOutputType(
                "Latent reasoning needs exactly one key/value cache pair, got \(classified)")
        }

        // Outputs: logits and latent_next.
        let logitsName = InputLayout.resolveLogitsName(
            from: descriptor.outputNames.filter { $0 != Self.latentOutputName })
        guard case .ndArray(let logitsDesc) = descriptor.outputDescriptor(of: logitsName),
            logitsDesc.scalarType == .float16
        else {
            throw InferenceRuntimeError.unsupportedLogitsType("Only float16 '\(logitsName)' supported")
        }
        guard case .ndArray(let latentDesc) = descriptor.outputDescriptor(of: Self.latentOutputName),
            latentDesc.scalarType == .float16, latentDesc.shape.count == 3, latentDesc.shape[0] == 1,
            latentDesc.shape[1] < 0, logitsDesc.shape.count == 3, logitsDesc.shape[1] < 0,
            let hidden = latentDesc.shape.last, hidden > 0
        else {
            throw InferenceRuntimeError.invalidOutputType(
                "\(config.name) needs a float16 '\(Self.latentOutputName)' output of shape [1, q, hidden] with the "
                    + "query length dynamic like 'logits' (HybridLink of every position; the runtime reads the last "
                    + "row); got \(descriptor.outputDescriptor(of: Self.latentOutputName).map { "\($0)" } ?? "none"). "
                    + "Bundles with a [1, 1, hidden] latent_next predate this contract: re-export with "
                    + "`uv run coreai.llm.export hybridagent-8b-agentic`.")
        }
        self.latentDesc = latentDesc

        // Inputs: input_ids, position_ids, latent_in, use_latent.
        let inputNames = descriptor.inputNames
        guard inputNames.count == 4, inputNames.contains(Self.latentInputName),
            inputNames.contains(Self.useLatentInputName)
        else {
            throw InferenceRuntimeError.invalidInputType(
                "\(config.name): an ids_or_latent decoder takes input_ids, position_ids, \(Self.latentInputName) "
                    + "and \(Self.useLatentInputName); got \(inputNames)")
        }
        let rest = inputNames.filter { $0 != Self.latentInputName && $0 != Self.useLatentInputName }
        let positionIdsName = try InputLayout.resolveRequired(
            from: rest, candidates: InputLayout.knownPositionIdNames, label: "position ids")
        let inputIdsName = rest.first { $0 != positionIdsName }!
        guard case .ndArray(let tokenIdsDesc) = descriptor.inputDescriptor(of: inputIdsName),
            tokenIdsDesc.scalarType == .int32,
            case .ndArray(let latentInDesc) = descriptor.inputDescriptor(of: Self.latentInputName),
            latentInDesc.scalarType == .float16, latentInDesc.shape.last == hidden,
            case .ndArray(let useDesc) = descriptor.inputDescriptor(of: Self.useLatentInputName)
        else {
            throw InferenceRuntimeError.invalidInputType(
                "\(config.name): int32 '\(inputIdsName)' and float16 [1, 1, \(hidden)] '\(Self.latentInputName)' required"
            )
        }
        guard case .ndArray(let posDesc) = descriptor.inputDescriptor(of: positionIdsName), posDesc.scalarType == .int32
        else {
            throw InferenceRuntimeError.invalidInputType("int32 '\(positionIdsName)' required")
        }
        let maxContext = config.maxContextLength
        let positions = try Self.makeBuffer(device, maxContext * 4, "positions")
        let p = positions.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<maxContext { p[i] = Int32(i) }
        let tokens = try Self.makeBuffer(device, maxContext * 4, "tokens")
        memset(tokens.contents(), 0, tokens.length)
        let prefillFunction = try Self.loadPrefill(
            from: model, inputs: [inputIdsName, positionIdsName], states: descriptor.stateNames)

        self.device = device
        self.commandQueue = queue
        self.stream = ComputeStream(commandQueue: queue)
        self.vocabSize = config.vocabSize
        self.hiddenSize = hidden
        self.chunkSize = prefillQueryLength(prefillChunkSize: config.prefillChunkSize, maxContextLength: maxContext)
        self.maxContextLength = maxContext
        self.useLatentType = useDesc.scalarType
        self.function = fn
        self.prefillFunction = prefillFunction
        self.inputIdsName = inputIdsName
        self.positionIdsName = positionIdsName
        self.logitsName = logitsName
        self.keyCacheName = kvNames[0]
        self.valueCacheName = kvNames[1]
        self.keyCacheScalarType = keyDesc.scalarType
        self.valueCacheScalarType = valueDesc.scalarType
        self.positionIdsDesc = posDesc
        self.logitsDesc = logitsDesc
        self.tokenIdsDesc = tokenIdsDesc
        self.kvCache = try KVCacheFactory.make(
            options: options, device: device, keyReqs: keyDesc, valueReqs: valueDesc, maxContextLength: maxContext)
        self.positionsBuffer = positions
        self.tokensBuffer = tokens
    }

    /// The asset's `prefill` graph (KV-cache fill, no outputs). Every prompt and observation token but
    /// the last goes through it, so `main` only ever runs at q = 1.
    private static func loadPrefill(from model: AIModel, inputs: Set<String>, states: [String]) throws
        -> InferenceFunction
    {
        guard let prefill = model.functionDescriptor(for: prefillGraphFunctionName),
            let prefillFunction = try model.loadFunction(named: prefillGraphFunctionName)
        else {
            throw InferenceRuntimeError.functionNotFound(
                "latent reasoning needs the asset's id-only '\(prefillGraphFunctionName)' graph "
                    + "(input_ids, position_ids -> KV cache); re-export with "
                    + "`uv run coreai.llm.export hybridagent-8b-agentic`")
        }
        guard Set(prefill.inputNames) == inputs, prefill.outputNames.isEmpty, Set(prefill.stateNames) == Set(states)
        else {
            throw InferenceRuntimeError.invalidInputType(
                "'\(prefillGraphFunctionName)' must take \(inputs.sorted()) and the KV states with no outputs; "
                    + "got \(prefill.inputNames) -> \(prefill.outputNames)")
        }
        return prefillFunction
    }

    private static func makeBuffer(_ device: MTLDevice, _ length: Int, _ label: String) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(length, 64), options: .storageModeShared) else {
            throw InferenceRuntimeError.bufferAllocationFailed("\(label) (\(length) bytes)")
        }
        b.label = label
        return b
    }

    /// A zeroed shared buffer of at least `length` bytes.
    func makeBuffer(_ length: Int, label: String) throws -> MTLBuffer {
        let b = try Self.makeBuffer(device, length, label)
        memset(b.contents(), 0, b.length)
        return b
    }

    /// Strides of a `[1, rows, vocabSize]` logits output.
    func logitsStrides(rows: Int) throws -> [Int] {
        try resolvedStrides(descriptor: logitsDesc, shape: [1, rows, vocabSize])
    }

    /// Moves the position back to `newPosition` (≤ the current one); later KV rows are overwritten
    /// by the next forwards. Only while no forward is in flight.
    func rewind(to newPosition: Int) {
        precondition(newPosition >= 0 && newPosition <= position, "rewind past the position")
        position = newPosition
    }

    // MARK: - Bindings

    /// `input_ids` of `count` tokens at the position, written there by `writeTokens`.
    func tokenIdsValue(count: Int) throws -> InferenceFunction.AsyncValue {
        try tokenIdsValue(buffer: tokensBuffer, byteOffset: position * 4, count: count)
    }

    /// `input_ids` of `count` tokens at `byteOffset` in `buffer`.
    func tokenIdsValue(buffer: MTLBuffer, byteOffset: Int, count: Int) throws -> InferenceFunction.AsyncValue {
        let shape = [1, count]
        return unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: buffer, byteOffset: byteOffset, scalarType: .int32, shape: shape,
            strides: try resolvedStrides(descriptor: tokenIdsDesc, shape: shape))
    }

    /// `use_latent` (`[1]` of `useLatentType`) at `byteOffset` in `buffer`.
    func useLatentValue(buffer: MTLBuffer, byteOffset: Int = 0) -> InferenceFunction.AsyncValue {
        unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: buffer, byteOffset: byteOffset, scalarType: useLatentType, shape: [1], strides: [1])
    }

    // MARK: - Encoding

    /// Writes `tokens` at their absolute positions from the current one.
    func writeTokens(_ tokens: some Collection<Int32>) throws {
        guard position + tokens.count <= maxContextLength else {
            throw InferenceRuntimeError.invalidState(
                "Context full: \(position) + \(tokens.count) > \(maxContextLength)")
        }
        let p = tokensBuffer.contents().assumingMemoryBound(to: Int32.self)
        for (i, t) in tokens.enumerated() { p[position + i] = t }
    }

    /// Encodes the `prefill` graph on `tokens` (written at their positions) and advances past them.
    func encodePrefill(_ tokens: ArraySlice<Int32>) throws {
        let prefill = prefillFunction
        try writeTokens(tokens)
        let q = tokens.count
        try ensureCapacity(q)
        let inputs: [String: InferenceFunction.AsyncValue] = [
            positionIdsName: try positionValue(count: q), inputIdsName: try tokenIdsValue(count: q),
        ]
        var keyState = keyStateValue()
        var valState = valueStateValue()
        try encodeWithStatesNoOutputs(
            function: prefill, inputs: inputs, keyState: &keyState, keyCacheName: keyCacheName, valState: &valState,
            valueCacheName: valueCacheName, additionalStates: nil, computeStream: stream)
        position += q
    }

    /// Encodes `main` on `q` positions from the current one and advances past them: `logits`
    /// (`[1, q, vocabSize]` at `logitsStrides(rows:)`) and `latentOut` (`latent_next`, `[1, q, hidden]` at
    /// `latentStrides(rows:)`) are written. `latent_in` is the `[1, 1, hidden]` row at `latentInOffset` bytes
    /// in `latentIn` (the last row of the previous forward's `latent_next`).
    func encodeMain(
        q: Int, inputIds: InferenceFunction.AsyncValue, latentIn: MTLBuffer, latentInOffset: Int,
        useLatent: InferenceFunction.AsyncValue, logits: MTLBuffer, latentOut: MTLBuffer
    ) throws {
        guard position + q <= maxContextLength else {
            throw InferenceRuntimeError.invalidState("Context full: \(position) + \(q) > \(maxContextLength)")
        }
        try ensureCapacity(q)
        let inputs: [String: InferenceFunction.AsyncValue] = [
            positionIdsName: try positionValue(count: q),
            inputIdsName: inputIds,
            Self.latentInputName: unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: latentIn, byteOffset: latentInOffset, scalarType: .float16, shape: [1, 1, hiddenSize],
                strides: [hiddenSize, hiddenSize, 1]),
            Self.useLatentInputName: useLatent,
        ]
        let logitsShape = [1, q, vocabSize]
        let logitsStrides = try logitsStrides(rows: q)

        var keyState = keyStateValue()
        var valState = valueStateValue()
        var states = InferenceFunction.AsyncMutableViews()
        states.insert(&keyState, for: keyCacheName)
        states.insert(&valState, for: valueCacheName)

        var logitsValue = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: logits, byteOffset: 0, scalarType: .float16, shape: logitsShape, strides: logitsStrides)
        var latentValue = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: latentOut, byteOffset: 0, scalarType: .float16, shape: [1, q, hiddenSize],
            strides: try latentStrides(rows: q))
        var outputs = InferenceFunction.AsyncMutableViews()
        outputs.insert(&logitsValue, for: logitsName)
        outputs.insert(&latentValue, for: Self.latentOutputName)

        _ = try function.encode(inputs: inputs, states: consume states, outputViews: consume outputs, to: stream)
        position += q
    }

    /// Strides of a `[1, rows, hidden]` `latent_next` output; row `r` starts at `r * strides[1]` elements.
    func latentStrides(rows: Int) throws -> [Int] {
        try resolvedStrides(descriptor: latentDesc, shape: [1, rows, hiddenSize])
    }

    private func positionValue(count: Int) throws -> InferenceFunction.AsyncValue {
        let shape = [1, position + count]
        return unsafe InferenceFunction.AsyncValue(
            unsafeBuffer: positionsBuffer, byteOffset: 0, scalarType: .int32, shape: shape,
            strides: try resolvedStrides(descriptor: positionIdsDesc, shape: shape))
    }

    private func ensureCapacity(_ count: Int) throws {
        _ = try kvCache.ensureCapacity(forContextLength: position + count, queue: commandQueue)
    }

    private func keyStateValue() -> InferenceFunction.AsyncMutableValue {
        unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: kvCache.keyBinding.metalBuffer, byteOffset: 0, scalarType: keyCacheScalarType,
            shape: kvCache.keyBinding.layout.shape, strides: kvCache.keyBinding.layout.strides)
    }

    private func valueStateValue() -> InferenceFunction.AsyncMutableValue {
        unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: kvCache.valueBinding.metalBuffer, byteOffset: 0, scalarType: valueCacheScalarType,
            shape: kvCache.valueBinding.layout.shape, strides: kvCache.valueBinding.layout.strides)
    }
}
