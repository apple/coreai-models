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
    /// That class gives added tokens no ids, which is why the encoder writes markers by id (C5).
    static func load(from folder: URL) throws -> any Tokenizer {
        do {
            var config = try json(folder.appending(path: "tokenizer_config.json"))
            if let name = config["tokenizer_class"] as? String, unigramClasses.contains(name) {
                config["tokenizer_class"] = "XLMRobertaTokenizer"
            }
            let data = try json(folder.appending(path: "tokenizer.json"))
            return try PreTrainedTokenizer(
                tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
        } catch {
            throw DecisionError.tokenizerFailed("\(folder.path): \(error)")
        }
    }

    private static func json(_ url: URL) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw DecisionError.tokenizerFailed("\(url.lastPathComponent) is not a JSON object")
        }
        return object
    }
}
