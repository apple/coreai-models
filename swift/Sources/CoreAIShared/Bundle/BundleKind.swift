// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

/// Top-level model categories the runner ecosystem knows about.
///
/// The bundle's `kind` selects which kind-specific config block (and which
/// kind-specific Swift type — `LanguageModelBundle`, `DiffusionBundle`, etc.) is
/// expected on top of the common `ModelBundle`.
public enum BundleKind: String, Codable, Sendable, CaseIterable {
    case llm
    case vlm
    case diffusion
    /// Video diffusion (Wan). Its own kind tag, but decoded by the same
    /// `DiffusionBundle` as image diffusion — mirroring how `.vlm` shares its
    /// bundle with `.llm`.
    case videoDiffusion = "video-diffusion"
    case segmenter
    /// Text-promptable video segmentation (SAM 3 video). Its own kind because the bundle
    /// carries a `runtime` block with the memory-bank geometry.
    case videoSegmenter = "video_segmenter"
    case speechRecognizer = "speech_recognizer"
    /// Embedding models (CLIP, CLAP, EmbeddingGemma 2): one vector per input.
    case embedding
    /// Decision models (GLiNER2.5-Decide): a text and named tasks in, a probability per label out.
    case decision
    /// Diffusion language models (DiffusionGemma): text made by denoising a canvas of tokens.
    case diffusionLLM = "diffusion_llm"

    /// The kind that `metadata.json` names, or `nil` if this runtime does not know it.
    /// `dllm`, which some published bundles use, is another name for `diffusion_llm`.
    init?(metadataValue: String) {
        self.init(rawValue: metadataValue == "dllm" ? Self.diffusionLLM.rawValue : metadataValue)
    }
}
