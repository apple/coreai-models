// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreGraphics
import Foundation
import Tokenizers

// MARK: - CI Environment Detection Utility

/// Utility for detecting CI environment characteristics.
/// This is useful for adjusting performance thresholds to account for virtualization overhead.
public struct CIEnvironment {
    /// Detects if the current process is running in a virtual machine.
    /// Uses the `kern.hv_vmm_present` system control to check for hypervisor presence.
    public static let isVM: Bool = {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("kern.hv_vmm_present", &value, &size, nil, 0) == 0 && value == 1
    }()
}

// MARK: - Mock Tokenizer

/// The number of tokens of each `MockTokenizer.decode` call, to check how much text a streaming site
/// decodes per generated token.
public final class DecodeLog: @unchecked Sendable {
    private let lock = NSLock()
    private var recorded: [Int] = []

    public init() {}

    /// The token count of each decode call, in order.
    public var lengths: [Int] { lock.withLock { recorded } }

    public func record(_ length: Int) {
        lock.withLock { recorded.append(length) }
    }
}

/// Mock tokenizer with round-trip support for ASCII text.
/// - encode("hello") → [104, 101, 108, 108, 111] (UTF-8 bytes)
/// - decode([104, 101, 108, 108, 111]) → "hello"
public struct MockTokenizer: Tokenizer, Sendable {
    /// Optional explicit vocabulary for multi-character (special) tokens.
    /// When non-empty it becomes authoritative for `convertTokenToId`: known
    /// tokens map to their listed ID and unknown tokens return `nil`, instead of
    /// the default first-UTF-8-byte behaviour (which collides for tokens sharing
    /// a leading character, e.g. `<eos>` and `<end_of_turn>`).
    public let vocab: [String: Int]
    /// When true, `encode` prepends a BOS token (ID 1) unless
    /// `addSpecialTokens` is false, like Gemma and Llama tokenizers do.
    public let prependsBos: Bool
    /// When set, records the length of every `decode` call.
    public let decodeLog: DecodeLog?

    public init(vocab: [String: Int] = [:], prependsBos: Bool = false, decodeLog: DecodeLog? = nil) {
        self.vocab = vocab
        self.prependsBos = prependsBos
        self.decodeLog = decodeLog
    }

    public var bosToken: String? { prependsBos ? "<bos>" : nil }
    public var bosTokenId: Int? { prependsBos ? 1 : nil }
    public var eosToken: String? { "<eos>" }
    public var eosTokenId: Int? { 2 }
    public var unknownToken: String? { "<unk>" }
    public var unknownTokenId: Int? { 0 }

    public func encode(text: String) -> [Int] {
        encode(text: text, addSpecialTokens: true)
    }

    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let bytes = Array(text.utf8).map { Int($0) }
        return prependsBos && addSpecialTokens ? [1] + bytes : bytes
    }

    public func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] {
        encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    public func decode(tokens: [Int]) -> String {
        decodeLog?.record(tokens.count)
        let bytes = tokens.compactMap { (0...255).contains($0) ? UInt8($0) : nil }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        decode(tokens: tokens)
    }

    public func tokenize(text: String) -> [String] {
        text.utf8.map { String(decoding: [$0], as: UTF8.self) }
    }

    public func convertTokenToId(_ token: String) -> Int? {
        if !vocab.isEmpty { return vocab[token] }
        return token.utf8.first.map { Int($0) }
    }

    public func convertTokensToIds(_ tokens: [String]) -> [Int?] {
        tokens.map { convertTokenToId($0) }
    }

    public func convertIdToToken(_ id: Int) -> String? {
        if !vocab.isEmpty {
            for (token, tokenId) in vocab where tokenId == id {
                return token
            }
            return nil
        }
        guard (0...255).contains(id) else { return nil }
        return String(decoding: [UInt8(id)], as: UTF8.self)
    }

    public func convertIdsToTokens(_ ids: [Int]) -> [String?] {
        ids.map { convertIdToToken($0) }
    }

    public func applyChatTemplate(messages: [Message]) throws -> [Int] {
        let combined = messages.compactMap { $0["content"] as? String }.joined(separator: " ")
        return encode(text: combined)
    }

    public func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages)
    }

    public func applyChatTemplate(messages: [[String: String]]) throws -> [Int] {
        let combined = messages.compactMap { $0["content"] }.joined(separator: " ")
        return encode(text: combined)
    }
}

// MARK: - Capturing Tokenizer

/// Wraps a `MockTokenizer` and records the `messages`/`tools` passed to
/// `applyChatTemplate(messages:tools:)`, so tests can inspect what a caller built.
/// A class so the nonmutating protocol method can store into it.
public final class CapturingTokenizer: Tokenizer, @unchecked Sendable {
    public var capturedMessages: [Message] = []
    public var capturedTools: [ToolSpec]?
    public var capturedAdditionalContext: [String: any Sendable]?

    private let inner: MockTokenizer

    public init(vocab: [String: Int] = [:]) {
        inner = MockTokenizer(vocab: vocab)
    }

    public var bosToken: String? { inner.bosToken }
    public var bosTokenId: Int? { inner.bosTokenId }
    public var eosToken: String? { inner.eosToken }
    public var eosTokenId: Int? { inner.eosTokenId }
    public var unknownToken: String? { inner.unknownToken }
    public var unknownTokenId: Int? { inner.unknownTokenId }

    public func convertTokenToId(_ token: String) -> Int? { inner.convertTokenToId(token) }
    public func convertIdToToken(_ id: Int) -> String? { inner.convertIdToToken(id) }
    public func convertTokensToIds(_ tokens: [String]) -> [Int?] { inner.convertTokensToIds(tokens) }
    public func convertIdsToTokens(_ ids: [Int]) -> [String?] { inner.convertIdsToTokens(ids) }

    public func encode(text: String) -> [Int] { inner.encode(text: text) }
    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        inner.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    public func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] {
        inner.callAsFunction(text, addSpecialTokens: addSpecialTokens)
    }
    public func decode(tokens: [Int]) -> String { inner.decode(tokens: tokens) }
    public func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        inner.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens)
    }
    public func tokenize(text: String) -> [String] { inner.tokenize(text: text) }

    public func applyChatTemplate(messages: [Message]) throws -> [Int] {
        try inner.applyChatTemplate(messages: messages)
    }

    /// The captured overload: records `messages`/`tools` and returns a fixed token.
    public func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] {
        capturedMessages = messages
        capturedTools = tools
        return [1]
    }

    /// Captured overload for callers that thread reasoning kwargs through
    /// `additionalContext` (the FM executor's makeTokens path).
    public func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        capturedMessages = messages
        capturedTools = tools
        capturedAdditionalContext = additionalContext
        return [1]
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] {
        try inner.applyChatTemplate(messages: messages, chatTemplate: chatTemplate)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] {
        try inner.applyChatTemplate(messages: messages, chatTemplate: chatTemplate)
    }

    public func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] {
        try inner.applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt,
            truncation: truncation, maxLength: maxLength, tools: tools)
    }

    public func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try inner.applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt,
            truncation: truncation, maxLength: maxLength, tools: tools, additionalContext: additionalContext)
    }

    public func applyChatTemplate(messages: [[String: String]]) throws -> [Int] {
        try inner.applyChatTemplate(messages: messages)
    }
}

// MARK: - Image Test Helpers

/// Create a solid-color CGImage for use in tests.
public func makeSolidCGImage(r: UInt8, g: UInt8, b: UInt8, side: Int) -> CGImage? {
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
        let ctx = CGContext(
            data: nil, width: side, height: side,
            bitsPerComponent: 8, bytesPerRow: 4 * side,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
        let ptr = ctx.data?.bindMemory(to: UInt8.self, capacity: side * side * 4)
    else { return nil }
    for i in 0..<(side * side) {
        ptr[i * 4 + 0] = r
        ptr[i * 4 + 1] = g
        ptr[i * 4 + 2] = b
        ptr[i * 4 + 3] = 255
    }
    return ctx.makeImage()
}
