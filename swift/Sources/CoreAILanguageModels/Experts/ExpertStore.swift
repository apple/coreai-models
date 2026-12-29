// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// Memory-maps a mixture-of-experts sidecar and copies single experts out of it.
///
/// The sidecar has one tensor per layer and expert part, named `layers.<layer>.<part>` (for example
/// `layers.3.gate_q` and `layers.3.down_s`), whose first dimension is the expert index, so expert
/// `e`'s bytes for a part are one contiguous record. The element type and the rest of the shape are
/// whatever the graph that reads the slots expects (packed 4-bit weights and their scales, for
/// example); the store only moves bytes. The tensors live in one of two forms:
/// - a `.safetensors` file: expert `e`'s record of a tensor is `byteCount / numExperts` bytes at
///   `e * recordBytes` from the tensor's start (``init(contentsOf:parts:)``);
/// - an index (``Index``) of records in raw files, each tensor's records `stride` bytes apart, so a
///   store that keeps a whole expert's parts together serves without a copy (``init(index:relativeTo:parts:)``).
///
/// Two ways to fill a slot: ``copy(layer:expert:part:into:)`` copies from a mapping of the file, whose
/// pages count against file-backed memory and stay cached until the system drops them, and
/// ``read(layer:expert:part:into:)`` reads straight into the slot without caching the file's pages, so
/// the slot buffers are the only copy in memory. ``prefetch(layer:expert:)`` asks the system to start
/// reading an expert's mapped pages before they are needed.
final class ExpertStore: @unchecked Sendable {
    /// Where one tensor's records are in an indexed sidecar.
    struct IndexEntry: Codable, Equatable, Sendable {
        /// The file, absolute or relative to the index's directory.
        let file: String
        /// Byte offset of expert 0's record.
        let offset: Int
        /// Bytes of one expert's record.
        let nbytes: Int
        /// Bytes from one expert's record to the next (`expert_stride`); nil when the records are back
        /// to back.
        let stride: Int?
        /// The tensor's shape, first dimension the expert.
        let shape: [Int]
        /// The element type in safetensors spelling (`"U8"`, `"F16"`, ...); NumPy names (`"uint8"`,
        /// `"float16"`, ...) are accepted and converted.
        let dtype: String

        enum CodingKeys: String, CodingKey {
            case file, offset, nbytes, shape, dtype
            case stride = "expert_stride"
        }

        init(file: String, offset: Int, nbytes: Int, stride: Int?, shape: [Int], dtype: String) {
            self.file = file
            self.offset = offset
            self.nbytes = nbytes
            self.stride = stride
            self.shape = shape
            self.dtype = Self.safetensorsName(dtype)
        }

        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(
                file: try c.decode(String.self, forKey: .file), offset: try c.decode(Int.self, forKey: .offset),
                nbytes: try c.decode(Int.self, forKey: .nbytes),
                stride: try c.decodeIfPresent(Int.self, forKey: .stride),
                shape: try c.decode([Int].self, forKey: .shape), dtype: try c.decode(String.self, forKey: .dtype))
        }

        private static func safetensorsName(_ dtype: String) -> String {
            let names = [
                "uint8": "U8", "int8": "I8", "float16": "F16", "bfloat16": "BF16", "float32": "F32", "uint16": "U16",
                "int32": "I32", "uint32": "U32",
            ]
            return names[dtype] ?? dtype
        }
    }

    /// Tensors by name (`layers.<layer>.<part>`).
    typealias Index = [String: IndexEntry]

    /// Layers in the sidecar, numbered `0..<numLayers`.
    let numLayers: Int
    /// Experts per layer.
    let numExperts: Int
    /// Part names, in sorted order. Every layer has every part.
    let parts: [String]
    /// Bytes of one expert's record for each part, indexed like ``parts``.
    let recordBytes: [Int]
    /// The safetensors dtype of each part (for example `"U8"`, `"F16"`), indexed like ``parts``.
    let dtypes: [String]
    /// The tensor shape of each part, first dimension the expert, indexed like ``parts``.
    let shapes: [[Int]]

    /// Where each layer's tensor for each part starts and how far apart its records are:
    /// `locations[layer][part]`.
    private let locations: [[Location]]
    private let files: [MappedFile]
    private static let pageSize = Int(getpagesize())

    private struct Location {
        let file: Int
        let offset: Int
        let stride: Int
    }

    /// One mapped file and a descriptor with the page cache turned off, for
    /// ``read(layer:expert:part:into:)``.
    private struct MappedFile {
        /// Nil for a store opened without mapping its files.
        let base: UnsafeRawPointer?
        let length: Int
        let uncachedDescriptor: Int32
    }

    /// One tensor as either form describes it.
    private struct Tensor {
        let file: Int
        let offset: Int
        let stride: Int?
        let byteCount: Int
        let shape: [Int]
        let dtype: String
    }

    enum StoreError: Error, CustomStringConvertible {
        case invalid(String)

        var description: String {
            switch self {
            case .invalid(let message): return "expert sidecar invalid: \(message)"
            }
        }
    }

    /// Maps the `.safetensors` sidecar at `url`.
    ///
    /// - Parameter selectedParts: The parts to serve, or nil for every part in the file. Tensors of
    ///   other parts (a router, for example) are left out of ``parts``.
    convenience init(contentsOf url: URL, parts selectedParts: Set<String>? = nil) throws {
        let header = try SafeTensorsReader.header(of: url)
        let tensors = header.tensors.mapValues { entry in
            Tensor(
                file: 0, offset: entry.fileOffset, stride: nil, byteCount: entry.byteCount, shape: entry.shape,
                dtype: entry.dtype)
        }
        try self.init(tensors: tensors, files: [url], parts: selectedParts)
    }

    /// Maps the files an indexed sidecar names; relative paths are resolved against `directory`.
    ///
    /// Only the files that hold a tensor of `selectedParts` are opened and mapped.
    ///
    /// - Parameter mapping: Whether to map the files. A store opened without mapping serves
    ///   ``read(layer:expert:part:into:)`` only, and takes no address space for its files.
    convenience init(
        index: Index, relativeTo directory: URL, parts selectedParts: Set<String>? = nil, mapping: Bool = true
    ) throws {
        var files: [URL] = []
        var tensors: [String: Tensor] = [:]
        for (name, entry) in index {
            // Skip the tensors of other parts before their file is opened. A name that is not
            // `layers.<layer>.<part>` is kept, for the designated initializer to reject.
            let fields = name.split(separator: ".", omittingEmptySubsequences: false)
            if let selectedParts, fields.count == 3, !selectedParts.contains(String(fields[2])) { continue }
            let url =
                entry.file.hasPrefix("/") ? URL(fileURLWithPath: entry.file) : directory.appending(path: entry.file)
            let file = files.firstIndex(of: url) ?? files.count
            if file == files.count { files.append(url) }
            guard let experts = entry.shape.first, experts > 0, entry.nbytes > 0, entry.offset >= 0,
                (entry.stride ?? entry.nbytes) >= entry.nbytes
            else {
                throw StoreError.invalid("index entry '\(name)' has an invalid shape, offset, nbytes or stride")
            }
            let (byteCount, overflow) = experts.multipliedReportingOverflow(by: entry.nbytes)
            guard !overflow else {
                throw StoreError.invalid(
                    "index entry '\(name)' has \(experts) records of \(entry.nbytes) bytes, too many to address")
            }
            tensors[name] = Tensor(
                file: file, offset: entry.offset, stride: entry.stride ?? entry.nbytes, byteCount: byteCount,
                shape: entry.shape, dtype: entry.dtype)
        }
        try self.init(tensors: tensors, files: files, parts: selectedParts, mapping: mapping)
    }

    private init(
        tensors: [String: Tensor], files urls: [URL], parts selectedParts: Set<String>?, mapping: Bool = true
    ) throws {
        var byLayer: [Int: [String: Tensor]] = [:]
        for (name, tensor) in tensors {
            let fields = name.split(separator: ".", omittingEmptySubsequences: false)
            guard fields.count == 3, fields[0] == "layers", let layer = Int(fields[1]), layer >= 0, !fields[2].isEmpty
            else {
                throw StoreError.invalid("tensor '\(name)' is not named layers.<layer>.<part>")
            }
            if let selectedParts, !selectedParts.contains(String(fields[2])) { continue }
            guard let experts = tensor.shape.first, experts > 0 else {
                throw StoreError.invalid(
                    "tensor '\(name)' has shape \(tensor.shape); its first dimension is the expert")
            }
            byLayer[layer, default: [:]][String(fields[2])] = tensor
        }
        if let selectedParts, let missing = selectedParts.subtracting(byLayer[0].map { Set($0.keys) } ?? []).min() {
            throw StoreError.invalid("the sidecar has no layers.0.\(missing) tensor")
        }
        let numLayers = byLayer.count
        guard numLayers > 0, byLayer.keys.sorted() == Array(0..<numLayers) else {
            throw StoreError.invalid("layers must be numbered 0..<n, got \(byLayer.keys.sorted())")
        }
        let parts = byLayer[0]!.keys.sorted()
        let numExperts = byLayer[0]![parts[0]]!.shape[0]
        var recordBytes: [Int] = []
        var dtypes: [String] = []
        var shapes: [[Int]] = []
        var locations: [[Location]] = []
        for layer in 0..<numLayers {
            let entries = byLayer[layer]!
            guard entries.keys.sorted() == parts else {
                throw StoreError.invalid("layer \(layer) has parts \(entries.keys.sorted()), layer 0 has \(parts)")
            }
            var layerLocations: [Location] = []
            for (index, part) in parts.enumerated() {
                let tensor = entries[part]!
                guard tensor.shape[0] == numExperts, tensor.byteCount % numExperts == 0 else {
                    throw StoreError.invalid(
                        "layers.\(layer).\(part) has shape \(tensor.shape) and \(tensor.byteCount) bytes; "
                            + "expected \(numExperts) equal expert records")
                }
                let bytes = tensor.byteCount / numExperts
                if layer == 0 {
                    recordBytes.append(bytes)
                    dtypes.append(tensor.dtype)
                    shapes.append(tensor.shape)
                } else if recordBytes[index] != bytes || shapes[index] != tensor.shape || dtypes[index] != tensor.dtype
                {
                    throw StoreError.invalid(
                        "layers.\(layer).\(part) is \(tensor.dtype) \(tensor.shape), layer 0's is "
                            + "\(dtypes[index]) \(shapes[index])")
                }
                layerLocations.append(
                    Location(file: tensor.file, offset: tensor.offset, stride: tensor.stride ?? bytes))
            }
            locations.append(layerLocations)
        }

        var files: [MappedFile] = []
        do {
            for url in urls { files.append(try Self.map(url, mapping: mapping)) }
        } catch {
            for file in files { Self.unmap(file) }
            throw error
        }
        // Every record must lie inside its file. The offsets and strides come from the file's header or
        // index, so the arithmetic is checked: a value too large to add up is rejected like one past the
        // end of the file.
        for (layer, layerLocations) in locations.enumerated() {
            for (part, location) in layerLocations.enumerated() {
                let (span, spanOverflow) = (numExperts - 1).multipliedReportingOverflow(by: location.stride)
                let (start, startOverflow) = location.offset.addingReportingOverflow(span)
                let (end, endOverflow) = start.addingReportingOverflow(recordBytes[part])
                guard !spanOverflow, !startOverflow, !endOverflow, end <= files[location.file].length else {
                    for file in files { Self.unmap(file) }
                    if spanOverflow || startOverflow || endOverflow {
                        throw StoreError.invalid(
                            "layers.\(layer).\(parts[part]) has an offset (\(location.offset)) or stride "
                                + "(\(location.stride)) too large to address")
                    }
                    throw StoreError.invalid(
                        "layers.\(layer).\(parts[part]) ends at byte \(end) of \(urls[location.file].lastPathComponent), "
                            + "which has \(files[location.file].length)")
                }
            }
        }
        self.files = files
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.parts = parts
        self.recordBytes = recordBytes
        self.dtypes = dtypes
        self.shapes = shapes
        self.locations = locations
    }

    deinit { for file in files { Self.unmap(file) } }

    private static func map(_ url: URL, mapping: Bool) throws -> MappedFile {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw StoreError.invalid("cannot open \(url.path)") }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_size > 0 else { throw StoreError.invalid("cannot read \(url.path)") }
        let length = Int(info.st_size)
        let uncached = open(url.path, O_RDONLY)
        guard uncached >= 0 else { throw StoreError.invalid("cannot open \(url.path)") }
        // Advisory: without it reads still work, through the page cache.
        _ = fcntl(uncached, F_NOCACHE, 1)
        guard mapping else { return MappedFile(base: nil, length: length, uncachedDescriptor: uncached) }
        guard let p = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            close(uncached)
            throw StoreError.invalid("cannot map \(url.path)")
        }
        return MappedFile(base: UnsafeRawPointer(p), length: length, uncachedDescriptor: uncached)
    }

    private static func unmap(_ file: MappedFile) {
        if let base = file.base { munmap(UnsafeMutableRawPointer(mutating: base), file.length) }
        close(file.uncachedDescriptor)
    }

    /// Whether the store mapped its files (``record(layer:expert:part:)`` and ``copy(layer:expert:part:into:)``
    /// need it).
    var isMapped: Bool { files.allSatisfy { $0.base != nil } }

    /// The index of `name` in ``parts``, or nil if the store does not serve it.
    func partIndex(_ name: String) -> Int? { parts.firstIndex(of: name) }

    /// The mapped bytes of `expert`'s record for `part` in `layer`.
    func record(layer: Int, expert: Int, part: Int) -> UnsafeRawBufferPointer {
        precondition((0..<numLayers).contains(layer), "layer \(layer) out of range")
        precondition((0..<numExperts).contains(expert), "expert \(expert) out of range")
        let location = locations[layer][part]
        guard let base = files[location.file].base else { preconditionFailure("the store was opened without mapping") }
        return UnsafeRawBufferPointer(
            start: base.advanced(by: location.offset + expert * location.stride),
            count: recordBytes[part])
    }

    /// Copies `expert`'s record for `part` in `layer` into `destination`, which must hold at least
    /// `recordBytes[part]` bytes.
    func copy(layer: Int, expert: Int, part: Int, into destination: UnsafeMutableRawBufferPointer) {
        let source = record(layer: layer, expert: expert, part: part)
        precondition(destination.count >= source.count, "destination holds fewer than \(source.count) bytes")
        destination.baseAddress!.copyMemory(from: source.baseAddress!, byteCount: source.count)
    }

    /// Reads `expert`'s record for `part` in `layer` from the file into `destination`, bypassing the page
    /// cache. Safe to call from several threads at once, for different destinations.
    func read(layer: Int, expert: Int, part: Int, into destination: UnsafeMutableRawBufferPointer) throws {
        precondition((0..<numLayers).contains(layer), "layer \(layer) out of range")
        precondition((0..<numExperts).contains(expert), "expert \(expert) out of range")
        let count = recordBytes[part]
        precondition(destination.count >= count, "destination holds fewer than \(count) bytes")
        let location = locations[layer][part]
        let start = location.offset + expert * location.stride
        let descriptor = files[location.file].uncachedDescriptor
        var done = 0
        while done < count {
            let n = pread(descriptor, destination.baseAddress! + done, count - done, off_t(start + done))
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else {
                throw StoreError.invalid(
                    "read of layers.\(layer).\(parts[part]) expert \(expert) failed (errno \(errno))")
            }
            done += n
        }
    }

    /// Asks the system to start reading every part of `expert` in `layer` into memory. Advisory:
    /// it returns at once, and a failure only loses the head start.
    func prefetch(layer: Int, expert: Int) {
        guard isMapped else { return }
        for part in parts.indices {
            let bytes = record(layer: layer, expert: expert, part: part)
            let start = Int(bitPattern: bytes.baseAddress!)
            let aligned = start & ~(Self.pageSize - 1)
            _ = madvise(
                UnsafeMutableRawPointer(bitPattern: aligned), start - aligned + bytes.count, MADV_WILLNEED)
        }
    }
}
