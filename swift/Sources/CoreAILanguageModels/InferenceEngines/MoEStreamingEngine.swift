// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAI
import CoreAIShared
import Foundation

/// What a streaming mixture-of-experts engine counted: expert residency and reads, and where the
/// time went.
package struct ExpertStreamingStatistics: Sendable, Equatable {
    /// Tokens run through the model.
    public var tokens = 0
    /// Selected experts already at their block input.
    public var inputHits = 0
    /// Selected experts written to their block input ahead, while the previous block ran (counted
    /// among the cache hits).
    public var filledAhead = 0
    /// Selected experts copied from the host cache.
    public var cacheHits = 0
    /// Selected experts read from the sidecar when their layer ran.
    public var misses = 0
    /// Experts read ahead into the host cache.
    public var prefetchLoads = 0
    /// Cache hits on a prefetched expert that no layer had used yet.
    public var prefetchHits = 0
    /// Bytes read from the sidecar, prefetches included.
    public var bytesRead = 0
    /// Seconds in routing and in filling the expert inputs, prefetch waits included.
    public var expertSeconds = 0.0
    /// The part of ``expertSeconds`` spent waiting for a prefetch (and fill-ahead) to finish.
    public var prefetchWaitSeconds = 0.0
    /// The part of ``expertSeconds`` spent writing experts to the inputs, reads of misses included.
    public var fillSeconds = 0.0
    /// Seconds in the model's functions.
    public var functionSeconds = 0.0

    public init() {}

    /// Selected experts that needed no read when their layer ran.
    public var hits: Int { inputHits + cacheHits }

    /// Fraction of selected experts that needed no read when their layer ran.
    public var hitRate: Double {
        let total = hits + misses
        return total == 0 ? 0 : Double(hits) / Double(total)
    }

    /// Megabytes (10^6 bytes) read from the sidecar per token.
    public var megabytesReadPerToken: Double { tokens == 0 ? 0 : Double(bytesRead) / 1e6 / Double(tokens) }

    static func + (lhs: Self, rhs: Self) -> Self {
        var sum = lhs
        sum.tokens += rhs.tokens
        sum.inputHits += rhs.inputHits
        sum.filledAhead += rhs.filledAhead
        sum.cacheHits += rhs.cacheHits
        sum.misses += rhs.misses
        sum.prefetchLoads += rhs.prefetchLoads
        sum.prefetchHits += rhs.prefetchHits
        sum.bytesRead += rhs.bytesRead
        sum.expertSeconds += rhs.expertSeconds
        sum.prefetchWaitSeconds += rhs.prefetchWaitSeconds
        sum.fillSeconds += rhs.fillSeconds
        sum.functionSeconds += rhs.functionSeconds
        return sum
    }
}

/// An engine that streams a mixture-of-experts model's routed experts from storage, and reports
/// what it did.
package protocol ExpertStreamingEngine: InferenceEngine {
    /// Counts over the tokens of multi-token forwards (prompts) since the engine was created.
    var promptExpertStatistics: ExpertStreamingStatistics { get }
    /// Counts over single-token forwards (generated tokens) since the engine was created.
    var decodeExpertStatistics: ExpertStreamingStatistics { get }
    /// Bytes of the block inputs that hold each layer's selected experts.
    var expertInputBytes: Int { get }
    /// Bytes of the host expert cache.
    var expertCacheBytes: Int { get }
    /// Experts the host cache holds per layer (0 without a cache).
    var expertCacheSlotsPerLayer: Int { get }
    func resetExpertStatistics()
}

/// Runs a mixture-of-experts program whose routed experts are inputs, streaming the experts from a
/// sidecar file through a host cache.
///
/// The program (one `.aimodel`, or several listed in `programs.json`; static shapes, one query
/// position) has:
/// - `load_embeddings` and `gather_embeddings`, as in the dense iOS export;
/// - `moe_block_<L>` per layer: it adds layer `L - 1`'s feed-forward output (for a mixture-of-experts
///   layer, the selected experts given as inputs `expert_<part>` with their `route_weights`), then
///   runs layer `L`'s attention against the shared `key_cache` / `value_cache` states, and returns
///   `hidden_out` and `expert_in_out` (the input of layer `L`'s router and experts);
/// - `moe_head`: the last layer's feed-forward output, the final norm and the LM head (`logits`).
///
/// Between calls the engine routes on the CPU in float32 (``ExpertRouting``), with the router
/// weights from the sidecar, and writes the selected experts into the next call's inputs
/// (``ExpertStreamer``). While a block runs, the experts that the next layer's router predicts from
/// the current hidden state are read into the host cache.
///
/// Prompts run one token at a time; the last layer's experts and the head run only for the token
/// whose logits are needed.
package final class MoEStreamingEngine: ExpertStreamingEngine, @unchecked Sendable {
    public typealias ConfigType = ModelConfig

    public var supportsLogits: Bool { true }
    public let config: ModelConfig
    public var vocabSize: Int { config.vocabSize }

    // MARK: I/O names

    static let blockPrefix = "moe_block_"
    static let headName = "moe_head"
    static let hiddenInput = "hidden"
    static let hiddenOutput = "hidden_out"
    static let expertInInput = "expert_in"
    static let expertInOutput = "expert_in_out"
    static let routeWeightsInput = "route_weights"
    static let logitsOutput = "logits"
    static let tokenIDsInput = "in_new_token_ids"
    static let gatheredOutput = "gathered_embeddings"
    static let embeddingTableName = "embedding_table"
    static let embeddingScaleName = "embedding_scale"
    static let positionIdsInput = "position_ids"
    static let stepInput = "in_step"
    static let causalMaskInput = "causal_mask"
    static let stateNames = ["key_cache", "value_cache"]
    /// The one-token gather function, by the names an export may give it.
    static let gatherNames = ["gather_embeddings", "gather_embeddings_1"]

    // MARK: State

    private let gather: InferenceFunction
    /// The distinct block functions, in first-call order.
    private let functions: [InferenceFunction]
    /// The calls of one token, in order (the last one returns the logits).
    private let calls: [Call]
    private let embeddingTable: NDArray
    private let embeddingScale: NDArray?
    private let states: SlottedStates
    private let stepInputs: StepInputs
    private let expertArrays: ExpertInputArrays
    private let streamer: ExpertStreamer
    private let contextLength: Int
    /// Whether a state carries more than the keys and values (short-convolution inputs, for
    /// example), so the engine cannot step back to an earlier position without a restart.
    public let hasRecurrentState: Bool

    public private(set) var processedTokenCount = 0
    private var history = TokenHistory()
    public private(set) var lastPrefixHitCount = 0
    private let tokenBox = GenerationTokenBox()
    public var isBusy: Bool { tokenBox.isBusy }

    public private(set) var promptExpertStatistics = ExpertStreamingStatistics()
    public private(set) var decodeExpertStatistics = ExpertStreamingStatistics()
    private var timing = (expert: 0.0, function: 0.0)

    /// Decode settings: no soft cap is applied on the CPU, sampling configurations are used as given.
    let samplingPolicy = SamplingPolicy(logitSoftcap: nil, normalizesSampling: false)

    // MARK: - Detection

    /// The `experts.json` of a program at `modelURL`: the one `tensorData[experts]` names (it may name
    /// `experts.json` or the `experts.safetensors` next to it), else the one next to the program; nil
    /// when there is none.
    public static func expertSidecarURL(modelURL: URL, tensorData: [String: URL]) -> URL? {
        let named = tensorData[EngineOptions.TensorDataKey.experts].map { url in
            url.pathExtension == "json"
                ? url : url.deletingLastPathComponent().appending(path: ExpertSidecarNames.configFile)
        }
        let beside = modelURL.deletingLastPathComponent().appending(path: ExpertSidecarNames.configFile)
        return [named, beside].compactMap { $0 }.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// Whether the program at `url` is a streaming mixture-of-experts program (it has `moe_block_0`),
    /// read from the asset without compiling it.
    public static func isStreamingProgram(at url: URL) -> Bool {
        guard let summary = try? AIModelAsset(contentsOf: url).summary(includingStatistics: false) else {
            // A precompiled program has no readable summary: use the function lists of
            // the programs.json next to it.
            return manifestFunctions(besides: url).contains(blockPrefix + "0")
        }
        return summary.functions.contains { $0.name == blockPrefix + "0" }
    }

    /// The function names `programs.json` next to `url` lists, or none.
    static func manifestFunctions(besides url: URL) -> Set<String> {
        let manifest = url.deletingLastPathComponent().appending(path: programsManifest)
        struct Manifest: Decodable {
            struct Program: Decodable { let functions: [String]? }
            let programs: [Program]
        }
        guard let data = try? Data(contentsOf: manifest),
            let programs = try? JSONDecoder().decode(Manifest.self, from: data).programs
        else {
            return []
        }
        return Set(programs.flatMap { $0.functions ?? [] })
    }

    /// The programs of a streaming model whose main program is `modelURL`: the assets listed in
    /// `programs.json` next to it (`{"programs": [{"asset": "model_0.aimodel", ...}, ...]}`), or the
    /// main program alone.
    ///
    /// A model splits into several programs because a program's Neural Engine functions share a
    /// limited number of inputs, states and outputs; past it, functions silently compile for the GPU.
    static func programURLs(modelURL: URL) throws -> [URL] {
        let manifest = modelURL.deletingLastPathComponent().appending(path: programsManifest)
        guard FileManager.default.fileExists(atPath: manifest.path) else { return [modelURL] }
        struct Manifest: Decodable {
            struct Program: Decodable { let asset: String }
            let programs: [Program]
        }
        let programs = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifest)).programs
        guard !programs.isEmpty else {
            throw InferenceRuntimeError.invalidState("\(manifest.path) lists no programs")
        }
        return programs.map { manifest.deletingLastPathComponent().appending(path: $0.asset) }
    }

    static let programsManifest = "programs.json"

    // MARK: - Initialization

    /// Compiles the program at `modelURL` (and the other programs `programs.json` lists) for
    /// `options.experts.computeUnit` and binds the sidecar `sidecarURL` (its `experts.json`) describes.
    public convenience init(configuration: ModelConfig, modelURL: URL, sidecarURL: URL, options: EngineOptions)
        async throws
    {
        let unit: ComputeUnitKind
        switch options.experts.computeUnit {
        case .neuralEngine: unit = .neuralEngine
        case .gpu: unit = .gpu
        case .cpu: unit = .cpu
        }
        var models: [AIModel] = []
        for url in try Self.programURLs(modelURL: modelURL) {
            CLILogger.log("MoEStreamingEngine: compiling \(url.lastPathComponent) for \(unit)")
            models.append(
                try await AIModel(contentsOf: url, options: SpecializationOptions(preferredComputeUnitKind: unit)))
        }
        let manifest = try Self.manifest(besides: modelURL)
        try await self.init(
            configuration: configuration, models: models, sidecarURL: sidecarURL, options: options.experts,
            schedule: manifest?.schedule, expertFormat: manifest?.expertFormat)
    }

    /// - Parameters:
    ///   - models: The model's programs; functions are looked up by name across them.
    ///   - expertFormat: How the program takes its expert codes (`programs.json`); nil for the
    ///     encoding the sidecar implies.
    init(
        configuration: ModelConfig, models: [AIModel], sidecarURL: URL, options: ExpertStreamingOptions,
        schedule: [ScheduleEntry]? = nil, expertFormat: ExpertFormat? = nil
    ) async throws {
        self.config = configuration
        // Relative sidecar paths resolve against the real directory of experts.json, not a link to it.
        let sidecarURL = sidecarURL.resolvingSymlinksInPath()
        var sidecar = try ExpertSidecarConfig(contentsOf: sidecarURL)
        if let encoding = expertFormat?.int4Encoding { sidecar.int4Encoding = encoding }

        let names = Set(models.flatMap(\.functionNames))
        guard names.contains("load_embeddings"), let gatherName = Self.gatherNames.first(where: names.contains) else {
            throw InferenceRuntimeError.invalidState(
                "a streaming MoE program needs load_embeddings and gather_embeddings; it has \(names.sorted())")
        }
        func load(_ name: String) throws -> InferenceFunction {
            guard let model = models.first(where: { $0.functionNames.contains(name) }),
                let function = try model.loadFunction(named: name)
            else {
                throw InferenceRuntimeError.functionNotFound(name)
            }
            return function
        }
        let entries = try schedule ?? Self.defaultSchedule(functionNames: names, sidecar: sidecar)
        guard !entries.isEmpty else { throw InferenceRuntimeError.invalidState("the decode schedule is empty") }
        var functions: [InferenceFunction] = []
        var functionIndex: [String: Int] = [:]
        for entry in entries where functionIndex[entry.function] == nil {
            functionIndex[entry.function] = functions.count
            functions.append(try load(entry.function))
        }
        self.functions = functions
        self.gather = try load(gatherName)
        (embeddingTable, embeddingScale) = try await Self.loadEmbeddings(try load("load_embeddings"))

        // Sidecar layer i is model layer moe_layers[i]; a call takes the experts of its expert layer.
        let modelLayers = sidecar.modelLayers
        let calls = try entries.enumerated().map { index, entry in
            var expertLayer: Int?
            if let layer = entry.expertLayer {
                guard let index = modelLayers.firstIndex(of: layer) else {
                    throw InferenceRuntimeError.invalidState(
                        "\(entry.function) takes the experts of layer \(layer), which experts.json does not list")
                }
                expertLayer = index
            }
            return Call(
                index: index, function: functionIndex[entry.function]!, expertLayer: expertLayer, kvSlot: entry.kvSlot,
                convSlot: entry.convSlot)
        }
        self.calls = calls

        // The expert parts: every `expert_<part>` input other than `expert_in`, in descriptor order. Every
        // function that takes experts takes the same ones.
        var representative = [InferenceFunction?](repeating: nil, count: sidecar.numLayers)
        for call in calls {
            let function = functions[call.function]
            let parts = Self.expertParts(of: function.descriptor)
            guard let layer = call.expertLayer else {
                guard parts.isEmpty else {
                    throw InferenceRuntimeError.invalidState(
                        "\(function.descriptor.name) takes expert inputs, but its call adds no layer's experts")
                }
                continue
            }
            if representative[layer] == nil { representative[layer] = function }
            let reference = representative[layer]!
            guard parts == Self.expertParts(of: reference.descriptor), !parts.isEmpty,
                Self.expertLayouts(of: function.descriptor, parts: parts)
                    == Self.expertLayouts(of: reference.descriptor, parts: parts)
            else {
                throw InferenceRuntimeError.invalidState(
                    "\(function.descriptor.name) takes expert inputs \(parts), \(reference.descriptor.name) takes "
                        + "\(Self.expertParts(of: reference.descriptor)) (both add layer \(modelLayers[layer])'s experts)"
                )
            }
        }
        guard let expertFunctions = representative as? [InferenceFunction] else {
            throw InferenceRuntimeError.invalidState(
                "experts.json lists layers \(modelLayers) whose experts no call of the program takes")
        }
        let parts = Self.expertParts(of: expertFunctions[0].descriptor)
        let arrays = try ExpertInputArrays(
            functions: expertFunctions, parts: parts.map { ExpertSidecarNames.inputPrefix + $0 },
            routeWeightsName: Self.routeWeightsInput, topK: sidecar.topK, sets: options.inputSets)
        self.expertArrays = arrays

        // States: with a schedule, one set per slot; without, one key and value cache for all layers.
        let states = try SlottedStates(calls: calls, functions: functions)
        self.states = states
        self.hasRecurrentState = states.hasRecurrentState
        states.reset()

        guard let firstStep = functions.first(where: { $0.descriptor.inputNames.contains(Self.causalMaskInput) })
        else {
            throw InferenceRuntimeError.invalidState("no block function takes a causal_mask")
        }
        let stepInputs = try StepInputs(descriptor: firstStep.descriptor)
        self.stepInputs = stepInputs
        self.contextLength = min(stepInputs.contextLength, configuration.maxContextLength)

        // The host cache: whole experts per layer, at least top_k when there is one.
        let slotBytes = arrays.expertBytes
        let budget = options.cacheBytes ?? 0
        var slots = budget / max(1, slotBytes * sidecar.numLayers)
        if slots > 0 { slots = min(max(slots, sidecar.topK), sidecar.numExperts) }
        self.streamer = try ExpertStreamer(
            sidecar: sidecarURL.deletingLastPathComponent(), config: sidecar, parts: parts, inputs: arrays.buffers,
            cacheSlotsPerLayer: slots,
            policy: options.policy == .lfu ? .decayingFrequency() : .leastRecentlyUsed, prefetch: options.prefetch,
            slotOrder: options.slotOrder == .stable ? .stable : .routed,
            fill: options.bypassPageCache ? .uncachedRead : .mappedCopy, fillAhead: options.fillAhead)

        CLILogger.log(
            "MoEStreamingEngine: \(calls.count) calls per token over \(functions.count) functions "
                + "(\(sidecar.numLayers) layers with \(sidecar.numExperts) experts, top \(sidecar.topK)), "
                + "context \(contextLength), expert parts \(parts), "
                + "\(String(format: "%.1f", Double(slotBytes) / 1e6)) MB per expert, input buffers "
                + "\(String(format: "%.0f", Double(arrays.totalBytes) / 1e6)) MB (\(arrays.setCount) sets), "
                + "states \(String(format: "%.0f", Double(states.totalBytes) / 1e6)) MB, host cache \(slots) per layer "
                + "(\(String(format: "%.0f", Double(streamer.cacheBytes) / 1e6)) MB), prefetch "
                + "\(streamer.prefetchEnabled ? "on" : "off"), fill-ahead \(streamer.fillAheadEnabled ? "on" : "off"), "
                + "expert codes \(sidecar.resolvedInt4Encoding.rawValue)")
    }

    /// The schedule of a program without one: `moe_block_0 ..< moe_block_<N>`, then `moe_head`; block
    /// `L` takes layer `L - 1`'s experts when the sidecar has them, and every block binds the same
    /// key and value caches.
    static func defaultSchedule(functionNames names: Set<String>, sidecar: ExpertSidecarConfig) throws
        -> [ScheduleEntry]
    {
        var layerCount = 0
        while names.contains(blockPrefix + "\(layerCount)") { layerCount += 1 }
        guard layerCount > 0, names.contains(headName) else {
            throw InferenceRuntimeError.invalidState(
                "a streaming MoE program needs moe_block_0... and moe_head (or a schedule); it has \(names.sorted())")
        }
        guard let lastLayer = sidecar.modelLayers.last, lastLayer < layerCount else {
            throw InferenceRuntimeError.invalidState(
                "experts.json lists model layers \(sidecar.modelLayers) but the program has \(layerCount)")
        }
        let moeLayers = Set(sidecar.modelLayers)
        let blocks = (0..<layerCount).map { layer in
            ScheduleEntry(
                function: blockPrefix + "\(layer)", kvSlot: nil, convSlot: nil,
                expertLayer: layer > 0 && moeLayers.contains(layer - 1) ? layer - 1 : nil)
        }
        let head = ScheduleEntry(
            function: headName, kvSlot: nil, convSlot: nil,
            expertLayer: moeLayers.contains(layerCount - 1) ? layerCount - 1 : nil)
        return blocks + [head]
    }

    /// The `[shape, type]` of each `expert_<part>` input and of `route_weights`.
    static func expertLayouts(of descriptor: InferenceFunctionDescriptor, parts: [String]) -> [String] {
        (parts.map { ExpertSidecarNames.inputPrefix + $0 } + [routeWeightsInput]).map { name in
            guard case .ndArray(let d) = descriptor.inputDescriptor(of: name) else { return "\(name): none" }
            return "\(name): \(d.shape) \(d.scalarType)"
        }
    }

    /// The sidecar parts a function takes: its inputs named `expert_<part>`, other than `expert_in`.
    static func expertParts(of descriptor: InferenceFunctionDescriptor) -> [String] {
        descriptor.inputNames.filter { $0.hasPrefix(ExpertSidecarNames.inputPrefix) && $0 != expertInInput }
            .map { String($0.dropFirst(ExpertSidecarNames.inputPrefix.count)) }
    }

    private static func loadEmbeddings(_ function: InferenceFunction) async throws -> (NDArray, NDArray?) {
        guard case .ndArray(let descriptor) = function.descriptor.outputDescriptor(of: embeddingTableName) else {
            throw InferenceRuntimeError.invalidState("load_embeddings has no '\(embeddingTableName)' output")
        }
        var table = NDArray(descriptor: descriptor)
        var outputViews = InferenceFunction.MutableViews()
        outputViews.insert(&table, for: embeddingTableName)
        var outputs = try await function.run(inputs: [:], outputViews: consume outputViews)
        return (table, outputs.remove(embeddingScaleName)?.ndArray)
    }

    // MARK: - Statistics

    public var expertInputBytes: Int { expertArrays.totalBytes }
    public var expertCacheBytes: Int { streamer.cacheBytes }
    public var expertCacheSlotsPerLayer: Int { streamer.loader?.cache.slotsPerLayer ?? 0 }

    public func resetExpertStatistics() {
        promptExpertStatistics = ExpertStreamingStatistics()
        decodeExpertStatistics = ExpertStreamingStatistics()
    }

    private func snapshot() -> ExpertStreamingStatistics {
        let counts = streamer.statistics
        var result = ExpertStreamingStatistics()
        result.inputHits = counts.inputHits
        result.filledAhead = counts.filledAhead
        result.cacheHits = counts.cacheHits
        result.misses = counts.misses
        result.prefetchLoads = counts.prefetchLoads
        result.prefetchHits = counts.prefetchHits
        result.bytesRead = counts.bytesRead
        result.expertSeconds = timing.expert
        result.prefetchWaitSeconds = counts.prefetchWaitSeconds
        result.fillSeconds = counts.fillSeconds
        result.functionSeconds = timing.function
        return result
    }

    private static func delta(_ after: ExpertStreamingStatistics, _ before: ExpertStreamingStatistics)
        -> ExpertStreamingStatistics
    {
        var d = ExpertStreamingStatistics()
        d.inputHits = after.inputHits - before.inputHits
        d.filledAhead = after.filledAhead - before.filledAhead
        d.cacheHits = after.cacheHits - before.cacheHits
        d.misses = after.misses - before.misses
        d.prefetchLoads = after.prefetchLoads - before.prefetchLoads
        d.prefetchHits = after.prefetchHits - before.prefetchHits
        d.bytesRead = after.bytesRead - before.bytesRead
        d.expertSeconds = after.expertSeconds - before.expertSeconds
        d.prefetchWaitSeconds = after.prefetchWaitSeconds - before.prefetchWaitSeconds
        d.fillSeconds = after.fillSeconds - before.fillSeconds
        d.functionSeconds = after.functionSeconds - before.functionSeconds
        return d
    }

    // MARK: - Forward

    /// Runs the unprocessed tokens of `inputTokens` one at a time and returns the last one's logits.
    func forwardLastLogits(inputTokens: [Int32]) async throws -> [LogitsScalarType] {
        guard processedTokenCount < inputTokens.count else {
            throw InferenceRuntimeError.invalidState("No new tokens to process")
        }
        let isPrompt = inputTokens.count - processedTokenCount > 1
        let before = snapshot()
        var logits = [LogitsScalarType](repeating: 0, count: config.vocabSize)
        let count = inputTokens.count - processedTokenCount
        while processedTokenCount < inputTokens.count {
            let position = processedTokenCount
            guard position < contextLength else {
                throw InferenceRuntimeError.contextLengthExceeded(position, contextLength)
            }
            let isLast = position == inputTokens.count - 1
            if let array = try await step(token: inputTokens[position], position: position, needsLogits: isLast) {
                try Self.copyLogits(array, into: &logits)
            }
            processedTokenCount += 1
        }
        var delta = Self.delta(snapshot(), before)
        delta.tokens = count
        if isPrompt {
            promptExpertStatistics = promptExpertStatistics + delta
        } else {
            decodeExpertStatistics = decodeExpertStatistics + delta
        }
        return logits
    }

    /// One token through every call of the schedule. The last call (the head) runs, and its logits are
    /// returned, only when `needsLogits`, unless it updates a state.
    ///
    /// Values pass between calls by name: a call's output `<name>_out` becomes the input `<name>` of
    /// every later call that takes one (`hidden`, `expert_in` and any other carried value), until a
    /// later call outputs it again.
    private func step(token: Int32, position: Int, needsLogits: Bool) async throws -> NDArray? {
        stepInputs.write(position: position)
        var carried: [String: NDArray] = [Self.hiddenInput: try await embed(token)]
        for (index, call) in calls.enumerated() {
            let function = functions[call.function]
            let descriptor = function.descriptor
            let isLast = index == calls.count - 1
            if isLast && !needsLogits && !states.binds(call) { break }
            var inputs: [String: NDArray] = [:]
            for name in descriptor.inputNames {
                if let value = carried[name] { inputs[name] = value }
            }
            if let layer = call.expertLayer {
                guard let expertIn = carried[Self.expertInInput] else {
                    throw InferenceRuntimeError.invalidState("\(descriptor.name) runs before any expert_in_out")
                }
                let start = DispatchTime.now()
                let x = try Self.floats(expertIn)
                let routing = try streamer.prepare(layer: layer, hidden: x)
                CLILogger.log("MoEStreamingEngine: route \(position) \(index) \(routing.experts)", level: 3)
                // Read the next call's predicted experts while this one runs, unless it will not run.
                if let next = calls[(index + 1)...].first(where: { $0.expertLayer != nil }),
                    let nextLayer = next.expertLayer, nextLayer != layer,
                    needsLogits || next.function != calls.last!.function || states.binds(next)
                {
                    streamer.startPrefetch(layer: nextLayer, hidden: x)
                }
                timing.expert += Self.seconds(since: start)
                inputs.merge(expertArrays.arrays[layer]) { _, new in new }
            }
            if descriptor.inputNames.contains(Self.embeddingTableName) {
                inputs[Self.embeddingTableName] = embeddingTable
            }
            var outputs = try await run(call, inputs: stepInputs.inputs(for: descriptor, adding: inputs))
            if isLast {
                guard let logits = outputs.remove(Self.logitsOutput)?.ndArray else {
                    throw InferenceRuntimeError.invalidState("\(descriptor.name) returned no '\(Self.logitsOutput)'")
                }
                return needsLogits ? logits : nil
            }
            for name in descriptor.outputNames where name.hasSuffix(Self.outputSuffix) {
                guard let value = outputs.remove(name)?.ndArray else {
                    throw InferenceRuntimeError.invalidState("\(descriptor.name) returned no '\(name)'")
                }
                carried[String(name.dropLast(Self.outputSuffix.count))] = value
            }
        }
        return nil
    }

    private func embed(_ token: Int32) async throws -> NDArray {
        guard case .ndArray(let descriptor) = gather.descriptor.inputDescriptor(of: Self.tokenIDsInput) else {
            throw InferenceRuntimeError.invalidState("gather_embeddings has no '\(Self.tokenIDsInput)' input")
        }
        var ids = NDArray(shape: descriptor.shape.map { $0 > 0 ? $0 : 1 }, scalarType: descriptor.scalarType)
        switch descriptor.scalarType {
        case .int32: fillNDArray(&ids, as: Int32.self, count: 1) { _ in token }
        case .uint16: fillNDArray(&ids, as: UInt16.self, count: 1) { _ in UInt16(truncatingIfNeeded: token) }
        default:
            throw InferenceRuntimeError.invalidState("unsupported token id type \(descriptor.scalarType)")
        }
        var inputs: [String: NDArray] = [Self.tokenIDsInput: ids, Self.embeddingTableName: embeddingTable]
        if let embeddingScale, gather.descriptor.inputNames.contains(Self.embeddingScaleName) {
            inputs[Self.embeddingScaleName] = embeddingScale
        }
        CLILogger.log("MoEStreamingEngine: \(gather.descriptor.name) token \(token)", level: 3)
        let start = DispatchTime.now()
        var outputs = try await gather.run(inputs: inputs)
        timing.function += Self.seconds(since: start)
        guard let embedded = outputs.remove(Self.gatheredOutput)?.ndArray else {
            throw InferenceRuntimeError.invalidState("gather_embeddings returned no '\(Self.gatheredOutput)'")
        }
        return embedded
    }

    private func run(_ call: Call, inputs: [String: NDArray]) async throws -> InferenceFunction.Outputs {
        let function = functions[call.function]
        CLILogger.log("MoEStreamingEngine: \(function.descriptor.name) \(inputs.keys.sorted())", level: 3)
        let start = DispatchTime.now()
        defer {
            let t = Self.seconds(since: start)
            timing.function += t
            CLILogger.log(
                "MoEStreamingEngine: \(function.descriptor.name) took \(String(format: "%.2f", t * 1000)) ms",
                level: 3)
        }
        return try await runWithStates(
            function: function, inputs: inputs, states: states.storages(for: call))
    }

    private static func seconds(since start: DispatchTime) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e9
    }

    /// The values of a float16 `[..., D]` array as float32.
    static func floats(_ array: NDArray) throws -> [Float] {
        guard array.scalarType == .float16 else {
            throw InferenceRuntimeError.invalidState("expert_in_out is \(array.scalarType), expected float16")
        }
        let view = array.view(as: Float16.self)
        guard let elements = view.contiguousElements else {
            throw InferenceRuntimeError.invalidState("expert_in_out has a non-contiguous layout")
        }
        return elements.withUnsafeBufferPointer { $0.map(Float.init) }
    }

    private static func copyLogits(_ array: NDArray, into logits: inout [LogitsScalarType]) throws {
        let view = array.view(as: LogitsScalarType.self)
        guard let elements = view.contiguousElements else {
            throw InferenceRuntimeError.invalidState("logits have a non-contiguous layout")
        }
        elements.withUnsafeBufferPointer { source in
            precondition(source.count >= logits.count, "logits shorter than the vocabulary")
            logits.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: source.baseAddress!, count: $0.count) }
        }
    }

    // MARK: - Generate

    public func generate(
        with input: [TokenId], samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions
    ) async throws -> GenerationSequence {
        tokenBox.cancelActive()
        if history.count > 0 {
            let (matchedPrefix, _) = history.resolve(input: input)
            // Keys and values past the cursor are masked, but a recurrent state (short-convolution inputs)
            // holds every processed token: such a model restarts instead of stepping back.
            let canStepBack = !hasRecurrentState
            if let position = StaticShapeEngine.resumePosition(
                commonPrefix: matchedPrefix, inputCount: input.count, historyCount: history.count,
                processed: processedTokenCount, canRewind: { _ in canStepBack })
            {
                rewind(to: position)
            }
            lastPrefixHitCount = matchedPrefix
        }
        let token = GenerationToken()
        tokenBox.install(token)
        return GenerationSequence(
            engine: self, input: input, samplingConfiguration: samplingConfiguration,
            inferenceOptions: inferenceOptions, generationToken: token)
    }

    func clearTokenIfActive(_ token: GenerationToken) { _ = tokenBox.clearIfActive(token) }

    public func cancel() async throws { tokenBox.cancelActive() }

    public func reset(to tokenIndex: Int) async throws {
        try StaticShapeEngine.validateResetTarget(tokenIndex, processed: processedTokenCount)
        if hasRecurrentState && tokenIndex != 0 && tokenIndex != processedTokenCount {
            throw InferenceRuntimeError.invalidState(
                "this model's states hold every processed token: it can reset to 0 only, not to \(tokenIndex)")
        }
        tokenBox.cancelActive()
        rewind(to: tokenIndex)
    }

    /// Moves the cursor back to `position`; the causal mask hides the cache beyond it. A restart from 0
    /// zeroes the caches, whose unwritten positions attention still reads.
    private func rewind(to position: Int) {
        processedTokenCount = position
        if position == 0 {
            history.clear()
            states.reset()
        } else {
            history.truncate(to: position)
        }
    }

    public func warmup(queryLength: Int, sampling: SamplingConfiguration?) async throws {
        try await reset()
    }
}

// MARK: - Schedule and states

/// Runs `function` with each storage of `states` bound as its state views.
private func runWithStates(
    function: InferenceFunction, inputs: [String: NDArray], states: [StaticStateStorage]
) async throws -> InferenceFunction.Outputs {
    switch states.count {
    case 0:
        return try await function.run(
            inputs: inputs, states: InferenceFunction.MutableViews(), outputViews: InferenceFunction.MutableViews())
    case 1:
        return try await runWithStates(function: function, inputs: inputs, states: states[0])
    default:
        return try await runWithStates(function: function, inputs: inputs, states: states[0], states[1])
    }
}

private func runWithStates(
    function: InferenceFunction, inputs: [String: NDArray], states first: StaticStateStorage
) async throws -> InferenceFunction.Outputs {
    var views = InferenceFunction.MutableViews()
    first.bind(into: &views, for: function.descriptor)
    return try await function.run(
        inputs: inputs, states: _unsafeEscapeMutableViews(consume views), outputViews: InferenceFunction.MutableViews())
}

private func runWithStates(
    function: InferenceFunction, inputs: [String: NDArray], states first: StaticStateStorage,
    _ second: StaticStateStorage
) async throws -> InferenceFunction.Outputs {
    var views = InferenceFunction.MutableViews()
    first.bind(into: &views, for: function.descriptor)
    second.bind(into: &views, for: function.descriptor)
    return try await function.run(
        inputs: inputs, states: _unsafeEscapeMutableViews(consume views), outputViews: InferenceFunction.MutableViews())
}

extension MoEStreamingEngine {
    /// One call of a decode step, as `programs.json`'s `schedule` lists it.
    struct ScheduleEntry: Decodable, Equatable, Sendable {
        /// The block function.
        let function: String
        /// The slot of the call's key and value states (`key_cache`, `value_cache`, `kv_cache`); nil to
        /// bind the one set every call shares.
        let kvSlot: Int?
        /// The slot of the call's other states (short-convolution inputs, for example); nil to share.
        let convSlot: Int?
        /// The model layer whose selected experts the call adds, routed on the latest `expert_in_out`.
        let expertLayer: Int?

        enum CodingKeys: String, CodingKey {
            case function
            case kvSlot = "kv_slot"
            case convSlot = "conv_slot"
            case expertLayer = "expert_layer"
        }
    }

    /// A schedule entry resolved against the loaded functions and the sidecar.
    struct Call: Sendable {
        /// Position in the schedule.
        let index: Int
        /// Index into the engine's functions.
        let function: Int
        /// The sidecar layer whose experts the call takes.
        let expertLayer: Int?
        let kvSlot: Int?
        let convSlot: Int?
    }

    static let outputSuffix = "_out"

    /// How a program takes its selected experts (`programs.json` `expert_format`).
    enum ExpertFormat: String, Decodable, Sendable {
        /// 4-bit codes `0...15`, one per byte, with a scale and bias per group.
        case int4Affine = "int4_affine"
        /// The same codes minus 8 (`-8...7`), one per byte; the program multiplies them without
        /// dequantizing.
        case int4AffineCentered = "int4_affine_centered"
        /// Two 4-bit codes per byte, as the sidecar stores them.
        case int4AffinePacked = "int4_affine_packed"
        /// Dequantized float16 weights.
        case float16

        /// The decoding of the sidecar's 4-bit codes this format takes; nil for the sidecar's own.
        var int4Encoding: ExpertSidecarConfig.Int4Encoding? {
            switch self {
            // A nibble `q` decoded as offset-8 is `q - 8`.
            case .int4AffineCentered: return .offset8
            case .int4Affine, .int4AffinePacked, .float16: return nil
            }
        }
    }

    /// What `programs.json` says about the decode beyond its programs.
    struct Manifest: Decodable {
        let schedule: [ScheduleEntry]?
        let expertFormat: ExpertFormat?

        enum CodingKeys: String, CodingKey {
            case schedule
            case expertFormat = "expert_format"
        }
    }

    /// The `programs.json` next to `modelURL`, or nil when there is none.
    static func manifest(besides modelURL: URL) throws -> Manifest? {
        let manifest = modelURL.deletingLastPathComponent().appending(path: programsManifest)
        guard FileManager.default.fileExists(atPath: manifest.path) else { return nil }
        return try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifest))
    }
}

/// The states of a streaming program: per call, the arrays of its key and value slot and of its other
/// slot, allocated once from the first descriptor that declares them. Calls without a slot share one
/// set.
final class SlottedStates {
    static let keyValueNames: Set<String> = ["key_cache", "value_cache", "kv_cache"]

    private enum Group: Hashable {
        case keyValue(Int?)
        case other(Int?)
    }

    private var storages: [Group: StaticStateStorage] = [:]
    /// The storages each call binds.
    private let groups: [[Group]]
    let totalBytes: Int
    /// Whether any state is not a key or value cache.
    let hasRecurrentState: Bool

    init(calls: [MoEStreamingEngine.Call], functions: [InferenceFunction]) throws {
        var arrays: [Group: [String: NDArray]] = [:]
        var descriptors: [Group: [String: NDArrayDescriptor]] = [:]
        var groups: [[Group]] = []
        var total = 0
        var recurrent = false
        for call in calls {
            let descriptor = functions[call.function].descriptor
            var callGroups: Set<Group> = []
            for name in descriptor.stateNames {
                guard case .ndArray(let d) = descriptor.stateDescriptor(of: name) else {
                    throw InferenceRuntimeError.invalidState("\(descriptor.name)'s state '\(name)' is not an array")
                }
                let isKeyValue = Self.keyValueNames.contains(name)
                recurrent = recurrent || !isKeyValue
                let group: Group = isKeyValue ? .keyValue(call.kvSlot) : .other(call.convSlot)
                callGroups.insert(group)
                if let existing = descriptors[group]?[name] {
                    guard existing == d else {
                        throw InferenceRuntimeError.invalidState(
                            "\(descriptor.name) declares state '\(name)' as \(d.shape), another call of its slot as "
                                + "\(existing.shape)")
                    }
                    continue
                }
                descriptors[group, default: [:]][name] = d
                let array = NDArray(descriptor: d)
                total += d.shape.reduce(d.scalarType.byteSize, *)
                arrays[group, default: [:]][name] = array
            }
            groups.append(Array(callGroups))
        }
        for (group, named) in arrays {
            storages[group] = StaticStateStorage(stateNames: named.keys.sorted(), arrays: named)
        }
        self.groups = groups
        self.totalBytes = total
        self.hasRecurrentState = recurrent
    }

    /// Whether `call` binds any state.
    func binds(_ call: MoEStreamingEngine.Call) -> Bool { !groups[call.index].isEmpty }

    /// The storages `call` binds (none, one or two).
    func storages(for call: MoEStreamingEngine.Call) -> [StaticStateStorage] {
        groups[call.index].map { storages[$0]! }
    }

    func reset() {
        for storage in storages.values { storage.reset() }
    }
}

/// A raw view of an array's storage that outlives the closure it was read in: the array is kept
/// alive by its owner and never copied on write (nothing takes another mutable view of it).
struct PinnedStorage {
    let base: UnsafeMutableRawPointer
    let shape: [Int]
    /// In bytes.
    let strides: [Int]
    let elementBytes: Int

    init(_ array: inout NDArray) throws {
        let elementBytes: Int
        let captured: (UnsafeMutableRawPointer, [Int], [Int])
        switch array.scalarType {
        case .int8: (elementBytes, captured) = (1, Self.capture(&array, Int8.self))
        case .uint8: (elementBytes, captured) = (1, Self.capture(&array, UInt8.self))
        case .float16: (elementBytes, captured) = (2, Self.capture(&array, Float16.self))
        case .uint16: (elementBytes, captured) = (2, Self.capture(&array, UInt16.self))
        case .int32: (elementBytes, captured) = (4, Self.capture(&array, Int32.self))
        default:
            throw InferenceRuntimeError.invalidState("unsupported input element type \(array.scalarType)")
        }
        guard array.interleaveLayout == nil else {
            throw InferenceRuntimeError.invalidState("interleaved input layouts are not supported")
        }
        self.base = captured.0
        self.shape = captured.1
        self.strides = captured.2.map { $0 * elementBytes }
        self.elementBytes = elementBytes
    }

    /// The storage's base, shape and strides (in elements), read through a typed view.
    private static func capture<T: BitwiseCopyable>(_ array: inout NDArray, _: T.Type) -> (
        UnsafeMutableRawPointer, [Int], [Int]
    ) {
        array.mutableView(as: T.self).withUnsafeMutablePointer { pointer, shape, strides in
            (
                UnsafeMutableRawPointer(pointer), (0..<shape.count).map { shape[$0] },
                (0..<strides.count).map { strides[$0] }
            )
        }
    }
}

/// The expert inputs of every function that takes experts: one array per part and the route
/// weights, allocated once from the functions' descriptors.
///
/// Layers take turns with `sets` sets of arrays (sidecar layer `i` uses set `i % sets`), so the
/// memory is `sets` layers' worth, not one per layer. A layer's inputs are rewritten before its
/// call and the calls run one at a time, so two layers can share a set; every function that takes
/// experts must then declare the same expert inputs.
final class ExpertInputArrays {
    /// Per sidecar layer, input name to array (layers of one set share the arrays).
    let arrays: [[String: NDArray]]
    /// Per sidecar layer, where the streamer writes (layers of one set share the storage).
    let buffers: [ExpertInputBuffers]
    /// Sets of arrays allocated.
    let setCount: Int
    let totalBytes: Int

    /// Bytes of one expert across the parts, packed.
    var expertBytes: Int { buffers.first.map { $0.parts.reduce(0) { $0 + $1.recordBytes } } ?? 0 }

    /// - Parameter sets: Sets of arrays the layers take turns with; 0 for one per layer.
    init(functions: [InferenceFunction], parts: [String], routeWeightsName: String, topK: Int, sets: Int = 0) throws {
        let setCount = sets > 0 ? min(sets, functions.count) : functions.count
        if setCount < functions.count {
            let names = parts + [routeWeightsName]
            func layouts(_ function: InferenceFunction) -> [NDArrayDescriptor?] {
                names.map { name in
                    guard case .ndArray(let descriptor) = function.descriptor.inputDescriptor(of: name) else {
                        return nil
                    }
                    return descriptor
                }
            }
            let reference = layouts(functions[0])
            for function in functions.dropFirst() where layouts(function) != reference {
                throw InferenceRuntimeError.invalidState(
                    "\(function.descriptor.name) and \(functions[0].descriptor.name) declare different expert inputs, "
                        + "so their layers cannot share input buffers; use one set per layer")
            }
        }
        var arrays: [[String: NDArray]] = []
        var buffers: [ExpertInputBuffers] = []
        var total = 0
        for function in functions.prefix(setCount) {
            var layerArrays: [String: NDArray] = [:]
            var layerParts: [ExpertInputBuffers.Part] = []
            for name in parts + [routeWeightsName] {
                guard case .ndArray(let descriptor) = function.descriptor.inputDescriptor(of: name) else {
                    throw InferenceRuntimeError.invalidState("\(function.descriptor.name) has no '\(name)' input")
                }
                var array = NDArray(descriptor: descriptor)
                let storage = try PinnedStorage(&array)
                total += storage.shape.reduce(storage.elementBytes, *)
                if name == routeWeightsName {
                    guard array.scalarType == .float16, storage.shape.reduce(1, *) == topK else {
                        throw InferenceRuntimeError.invalidState(
                            "\(name) of \(function.descriptor.name) is \(array.scalarType) \(storage.shape); expected "
                                + "\(topK) float16 values")
                    }
                    let last = storage.shape.lastIndex { $0 == topK }!
                    buffers.append(
                        ExpertInputBuffers(
                            parts: layerParts,
                            routeWeights: storage.base.assumingMemoryBound(to: Float16.self),
                            routeWeightStride: storage.strides[last] / 2))
                } else {
                    layerParts.append(try Self.part(storage, name: name, function: function, topK: topK))
                }
                layerArrays[name] = array
            }
            arrays.append(layerArrays)
        }
        self.arrays = functions.indices.map { arrays[$0 % setCount] }
        self.buffers = functions.indices.map { buffers[$0 % setCount] }
        self.setCount = setCount
        self.totalBytes = total
    }

    /// `[top_k, rows..., columns]` storage as positions of rows; the rows of a position must be
    /// evenly spaced and each row contiguous.
    private static func part(_ storage: PinnedStorage, name: String, function: InferenceFunction, topK: Int) throws
        -> ExpertInputBuffers.Part
    {
        let (shape, strides) = (storage.shape, storage.strides)
        guard shape.count >= 2, shape[0] == topK, strides.last == storage.elementBytes else {
            throw InferenceRuntimeError.invalidState(
                "\(name) of \(function.descriptor.name) has shape \(shape), strides \(strides); expected "
                    + "[\(topK), ..., columns] with contiguous columns")
        }
        let rank = shape.count
        // Middle dimensions must nest exactly so that rows are evenly spaced.
        for d in 1..<max(1, rank - 2) where strides[d] != strides[d + 1] * shape[d + 1] {
            throw InferenceRuntimeError.invalidState(
                "\(name) of \(function.descriptor.name) has unevenly spaced rows (shape \(shape), strides \(strides))")
        }
        let rows = shape[1..<(rank - 1)].reduce(1, *)
        let rowBytes = shape[rank - 1] * storage.elementBytes
        return ExpertInputBuffers.Part(
            base: storage.base, positionStride: strides[0], rowStride: rank > 2 ? strides[rank - 2] : rowBytes,
            rows: rows, rowBytes: rowBytes)
    }
}

/// `position_ids`, `in_step` and `causal_mask`, shared by every block and rewritten each token.
final class StepInputs {
    private var arrays: [String: NDArray] = [:]
    private var position: PinnedStorage?
    private var step: PinnedStorage?
    private var mask: PinnedStorage?
    /// The mask's context dimension.
    private var maskAxis = 0
    /// Positions the mask covers.
    let contextLength: Int

    init(descriptor: InferenceFunctionDescriptor) throws {
        var contextLength = Int.max
        for name in [
            MoEStreamingEngine.positionIdsInput, MoEStreamingEngine.stepInput, MoEStreamingEngine.causalMaskInput,
        ]
        where descriptor.inputNames.contains(name) {
            guard case .ndArray(let nd) = descriptor.inputDescriptor(of: name) else { continue }
            var array = NDArray(descriptor: nd)
            let storage = try PinnedStorage(&array)
            switch name {
            case MoEStreamingEngine.positionIdsInput: position = storage
            case MoEStreamingEngine.stepInput: step = storage
            default:
                guard array.scalarType == .float16 else {
                    throw InferenceRuntimeError.invalidState("causal_mask is \(array.scalarType), expected float16")
                }
                maskAxis = storage.shape.indices.max { storage.shape[$0] < storage.shape[$1] } ?? 0
                contextLength = storage.shape[maskAxis]
                mask = storage
            }
            arrays[name] = array
        }
        guard contextLength != Int.max else {
            throw InferenceRuntimeError.invalidState("moe_block_0 has no causal_mask input")
        }
        self.contextLength = contextLength
    }

    /// Writes the inputs for the token at `position`.
    func write(position p: Int) {
        if let position {
            switch position.elementBytes {
            case 2: position.base.storeBytes(of: UInt16(truncatingIfNeeded: p), as: UInt16.self)
            default: position.base.storeBytes(of: Int32(p), as: Int32.self)
            }
        }
        if let step { step.base.storeBytes(of: Int32(p), as: Int32.self) }
        if let mask {
            let stride = mask.strides[maskAxis]
            for c in 0..<contextLength {
                (mask.base + c * stride).storeBytes(of: c <= p ? 0 : causalMaskSentinel, as: Float16.self)
            }
        }
    }

    /// The step inputs `descriptor` declares, together with `other`.
    func inputs(for descriptor: InferenceFunctionDescriptor, adding other: [String: NDArray]) -> [String: NDArray] {
        arrays.filter { descriptor.inputNames.contains($0.key) }.merging(other) { _, new in new }
    }
}

// MARK: - Generation sequence

extension MoEStreamingEngine {
    /// Async sequence of `InferenceOutput` produced by `generate()`.
    public struct GenerationSequence: InferenceOutputSequence {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        let engine: MoEStreamingEngine
        let input: [TokenId]
        let samplingConfiguration: SamplingConfiguration
        let inferenceOptions: InferenceOptions
        let generationToken: GenerationToken
        let stopReasonStore = StopReasonStore()

        public var stopReason: StopReason? { stopReasonStore.stopReason }

        public func setStopReason(_ reason: StopReason) { stopReasonStore.set(reason) }

        public func makeAsyncIterator() -> Iterator {
            Iterator(
                engine: engine, input: input, samplingConfiguration: samplingConfiguration,
                inferenceOptions: inferenceOptions, stopReasonStore: stopReasonStore,
                generationToken: generationToken)
        }
    }
}

extension MoEStreamingEngine.GenerationSequence {
    /// A class, so that a caller who stops iterating early still gives back the engine's active
    /// token in `deinit`.
    public final class Iterator: AsyncIteratorProtocol {
        public typealias Element = InferenceOutput
        public typealias Failure = Error

        private let engine: MoEStreamingEngine
        private let generationToken: GenerationToken
        private var loop: DecodeLoop

        init(
            engine: MoEStreamingEngine, input: [MoEStreamingEngine.TokenId],
            samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions,
            stopReasonStore: StopReasonStore, generationToken: GenerationToken
        ) {
            self.engine = engine
            self.generationToken = generationToken
            self.loop = DecodeLoop(
                input: input, samplingConfiguration: samplingConfiguration, samplingPolicy: engine.samplingPolicy,
                inferenceOptions: inferenceOptions, maxContextLength: engine.config.maxContextLength,
                stopReasonStore: stopReasonStore, generationToken: generationToken,
                release: { [engine] in engine.clearTokenIfActive(generationToken) })
        }

        deinit { engine.clearTokenIfActive(generationToken) }

        public func next() async throws -> InferenceOutput? {
            guard loop.shouldContinue() else { return nil }
            let engine = self.engine
            return try await loop.decodeStep { inputTokens in
                let processed = engine.processedTokenCount
                let logits = try await engine.forwardLastLogits(inputTokens: inputTokens)
                engine.history.append(contentsOf: inputTokens[processed..<engine.processedTokenCount])
                return logits
            }
        }
    }
}
