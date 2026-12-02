// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// `LatentReasoningTextCodec` over a swift-transformers tokenizer.
package struct LatentReasoningTokenizerCodec: LatentReasoningTextCodec, @unchecked Sendable {
    let tokenizer: any Tokenizer

    package init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    package func decode(_ tokens: [Int32]) -> String {
        tokenizer.decode(tokens: tokens.map(Int.init), skipSpecialTokens: false)
    }

    package func encode(_ text: String) -> [Int32] {
        tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
    }
}

extension LatentReasoningConfig {
    /// The chat-formatted prompt of `question` (the bundle's system prompt + user turn, generation
    /// prompt appended) and whether it ends inside a `<think>` block, as the reference engine builds
    /// it (`_build_prompt` / `_init_generation`).
    package func promptTokens(question: String, tokenizer: any Tokenizer) throws -> (
        tokens: [Int32], endsInThink: Bool
    ) {
        let messages: [Message] = [
            ["role": "system", "content": systemPrompt],
            ["role": "user", "content": question],
        ]
        let ids = try tokenizer.applyChatTemplate(
            messages: messages, chatTemplate: nil, addGenerationPrompt: true, truncation: false,
            maxLength: nil, tools: nil)
        let text = tokenizer.decode(tokens: ids, skipSpecialTokens: false)
        return (ids.map(Int32.init), Self.endsInThink(text))
    }

    /// Whether a decoded prompt ends inside a `<think>` block: `<think>` last, trailing newlines aside
    /// (a prompt that closes an empty block, `<think>\n\n</think>\n\n`, does not).
    package static func endsInThink(_ decoded: String) -> Bool {
        var text = decoded[...]
        while text.hasSuffix("\n") { text = text.dropLast() }
        return text.hasSuffix("<think>")
    }
}
