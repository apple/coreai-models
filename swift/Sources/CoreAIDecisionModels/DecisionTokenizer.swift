// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Hub
import Tokenizers

/// Loads a decision bundle's tokenizer.
enum DecisionTokenizer {
    /// Tokenizer classes whose `tokenizer.json` is a SentencePiece Unigram model, loaded through
    /// swift-transformers' Unigram class (registered as `XLMRobertaTokenizer`).
    static let unigramClasses: Set<String> = ["DebertaV2Tokenizer", "DebertaV2TokenizerFast"]

    /// The tokenizer in `folder` (`tokenizer.json`, `tokenizer_config.json`).
    ///
    /// GLiNER2.5-Decide ships DeBERTa-v3's `DebertaV2Tokenizer`, which swift-transformers does not
    /// register; its `tokenizer.json` is a Unigram model, so it loads through the Unigram class.
    /// That class gives added tokens no ids, which is why the encoder writes every added token by
    /// id (C5 for the markers; `addedTokens` for the rest).
    static func load(from folder: URL) throws -> (tokenizer: any Tokenizer, addedTokens: AddedTokens) {
        do {
            var config = try json(folder.appending(path: "tokenizer_config.json"))
            if let name = config["tokenizer_class"] as? String, unigramClasses.contains(name) {
                config["tokenizer_class"] = "XLMRobertaTokenizer"
            }
            let data = try json(folder.appending(path: "tokenizer.json"))
            let tokenizer = try PreTrainedTokenizer(
                tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
            return (tokenizer, try addedTokens(data))
        } catch {
            throw DecisionError.tokenizerFailed("\(folder.path): \(error)")
        }
    }

    /// The `added_tokens` of a `tokenizer.json`.
    ///
    /// The Hugging Face tokenizer matches each in the text, by exact content, before the model
    /// splits the rest. An added token that strips the whitespace around it or matches only whole
    /// words is matched differently, so the tokenizer is refused. A `normalized` one is matched
    /// after the whole text is normalized, which leaves a space before it that a separately
    /// tokenized piece loses, so a piece holding one is refused (`AddedTokens.unmatched`).
    static func addedTokens(_ data: [String: Any]) throws -> AddedTokens {
        var tokens = AddedTokens()
        for entry in data["added_tokens"] as? [[String: Any]] ?? [] {
            guard let content = entry["content"] as? String, !content.isEmpty, let id = entry["id"] as? Int else {
                throw DecisionError.tokenizerFailed("malformed added token \(entry)")
            }
            for flag in ["lstrip", "rstrip", "single_word"] where entry[flag] as? Bool == true {
                throw DecisionError.tokenizerFailed(
                    "added token '\(content)' sets \(flag), which this runtime does not match")
            }
            if entry["normalized"] as? Bool == true {
                tokens.unmatched.insert(content)
            } else {
                tokens.ids[content] = id
            }
        }
        return tokens
    }

    private static func json(_ url: URL) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw DecisionError.tokenizerFailed("\(url.lastPathComponent) is not a JSON object")
        }
        return object
    }
}

/// A tokenizer's added tokens: those written by id, and those a piece may not hold.
struct AddedTokens: Sendable, Equatable {
    /// Content to id, for the added tokens the runtime writes by id.
    var ids: [String: Int] = [:]
    /// Added tokens this runtime cannot tokenize as the Hugging Face tokenizer does.
    var unmatched: Set<String> = []
}
