# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Per-model AIModel asset metadata for model exports.

Maps a HuggingFace model id to author/license/description fields. The pipeline
calls :func:`build_aimodel_metadata` and passes the result to
``AIProgram.save_asset``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from coreai.runtime import AIModelAssetMetadata

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AIModelMetadataFields:
    """Static metadata fields for a single HuggingFace model."""

    author: str
    license: str
    model_description: str


# Keyed by HuggingFace model id (as it appears in `ExportConfig.hf_model_id`).
# When you add a new model to one of the preset tables in
# `coreai_models.model_registry`, add a matching entry here.
_METADATA: dict[str, AIModelMetadataFields] = {
    # ---- LLMs ----
    "allenai/OLMo-2-0425-1B-Instruct": AIModelMetadataFields(
        author="Allen Institute for AI",
        license="Apache-2.0",
        model_description=(
            "OLMo-2-0425-1B-Instruct is a 1B-parameter instruction-tuned causal "
            "language model from Allen Institute for AI's OLMo 2 family. "
            "Source: https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct"
        ),
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen2.5-1.5B-Instruct is a 1.5B-parameter instruction-tuned causal "
            "language model from the Qwen2.5 family. "
            "Source: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct"
        ),
    ),
    "Qwen/Qwen3-0.6B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-0.6B is a 0.6B-parameter causal language model from the Qwen3 "
            "family. Source: https://huggingface.co/Qwen/Qwen3-0.6B"
        ),
    ),
    "Qwen/Qwen3-1.7B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-1.7B is a 1.7B-parameter causal language model from the Qwen3 "
            "family. Source: https://huggingface.co/Qwen/Qwen3-1.7B"
        ),
    ),
    "Qwen/Qwen3-4B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-4B is a 4B-parameter causal language model from the Qwen3 "
            "family. Source: https://huggingface.co/Qwen/Qwen3-4B"
        ),
    ),
    "Qwen/Qwen3-8B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-8B is an 8B-parameter causal language model from the Qwen3 "
            "family. Source: https://huggingface.co/Qwen/Qwen3-8B"
        ),
    ),
    "togethercomputer/HybridAgent-8B-Agentic": AIModelMetadataFields(
        author="Together AI",
        license="MIT",
        model_description=(
            "HybridAgent-8B-Agentic is a Qwen3-8B based tool-using agent that "
            "interleaves text reasoning with latent steps fed back through a "
            "HybridLink adapter. "
            "Source: https://huggingface.co/togethercomputer/HybridAgent-8B-Agentic"
        ),
    ),
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-Coder-30B-A3B-Instruct is a 30B-parameter mixture-of-experts "
            "instruction-tuned coding model from the Qwen3 family. "
            "Source: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct"
        ),
    ),
    "Qwen/Qwen3.5-0.8B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-0.8B is a 0.8B-parameter causal language model from the "
            "Qwen3.5 family, using a hybrid decoder that interleaves full "
            "attention with gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-0.8B"
        ),
    ),
    "Qwen/Qwen3.5-2B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-2B is a 2B-parameter causal language model from the Qwen3.5 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-2B"
        ),
    ),
    "Qwen/Qwen3.5-4B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-4B is a 4B-parameter causal language model from the Qwen3.5 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-4B"
        ),
    ),
    "Qwen/Qwen3.5-9B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-9B is a 9B-parameter causal language model from the Qwen3.5 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-9B"
        ),
    ),
    "Qwen/Qwen3.5-27B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-27B is a 27B-parameter causal language model from the Qwen3.5 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-27B"
        ),
    ),
    "Qwen/Qwen3.5-35B-A3B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-35B-A3B is a 35B-parameter mixture-of-experts causal language "
            "model from the Qwen3.5 family with 3B active parameters per token, "
            "using a hybrid decoder that interleaves full attention with gated "
            "delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-35B-A3B"
        ),
    ),
    "Qwen/Qwen3.5-122B-A10B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.5-122B-A10B is a 122B-parameter mixture-of-experts causal "
            "language model from the Qwen3.5 family with 10B active parameters per "
            "token, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.5-122B-A10B"
        ),
    ),
    "Qwen/Qwen3.6-27B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.6-27B is a 27B-parameter causal language model from the Qwen3.6 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.6-27B"
        ),
    ),
    "Qwen/Qwen3.6-35B-A3B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.6-35B-A3B is a 35B-parameter mixture-of-experts causal language "
            "model from the Qwen3.6 family with 3B active parameters per token, "
            "using a hybrid decoder that interleaves full attention with gated "
            "delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.6-35B-A3B"
        ),
    ),
    "Qwen/Qwen3.8-27B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3.8-27B is a 27B-parameter causal language model from the Qwen3.8 "
            "family, using a hybrid decoder that interleaves full attention with "
            "gated delta-net layers. "
            "Source: https://huggingface.co/Qwen/Qwen3.8-27B"
        ),
    ),
    "Qwen/Qwen4-35B-A3B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen4-35B-A3B is a 35B-parameter mixture-of-experts causal language "
            "model from the Qwen4 family with 3B active parameters per token, "
            "using a hybrid decoder that interleaves full attention with gated "
            "delta-net layers, plus hyper-connections and an n-gram per-layer "
            "embedding. "
            "This export replaces the reference's sparse attention with dense attention, so "
            "its outputs can differ from the reference past 2,051 tokens. "
            "Source: https://huggingface.co/Qwen/Qwen4-35B-A3B"
        ),
    ),
    "google/gemma-3-4b-it": AIModelMetadataFields(
        author="Gemma Team",
        license="Gemma Terms of Use",
        model_description=(
            "Gemma 3 4B IT is a 4B-parameter instruction-tuned multimodal model "
            "from Google's Gemma 3 family; this export targets the text decoder. "
            "Source: https://huggingface.co/google/gemma-3-4b-it"
        ),
    ),
    "google/gemma-3-12b-it": AIModelMetadataFields(
        author="Gemma Team",
        license="Gemma Terms of Use",
        model_description=(
            "Gemma 3 12B IT is a 12B-parameter instruction-tuned multimodal model "
            "from Google's Gemma 3 family; this export targets the text decoder. "
            "Source: https://huggingface.co/google/gemma-3-12b-it"
        ),
    ),
    "google/gemma-3n-E2B-it": AIModelMetadataFields(
        author="Gemma Team",
        license="Gemma Terms of Use",
        model_description=(
            "Gemma 3n E2B is a ~5B-parameter on-device language model from Google's "
            "Gemma 3n family using AltUp for efficient inference. "
            "Source: https://huggingface.co/google/gemma-3n-E2B-it"
        ),
    ),
    "google/gemma-3n-E4B-it": AIModelMetadataFields(
        author="Gemma Team",
        license="Gemma Terms of Use",
        model_description=(
            "Gemma 3n E4B is a ~10B-parameter on-device language model from Google's "
            "Gemma 3n family using AltUp for efficient inference. "
            "Source: https://huggingface.co/google/gemma-3n-E4B-it"
        ),
    ),
    "google/gemma-4-E2B-it": AIModelMetadataFields(
        author="Google DeepMind",
        license="Apache-2.0",
        model_description=(
            "Gemma 4 E2B IT is a ~5B-parameter instruction-tuned on-device model from "
            "Google's Gemma 4 family using Per-Layer Embeddings; this export targets the "
            "text decoder. Source: https://huggingface.co/google/gemma-4-E2B-it"
        ),
    ),
    "google/gemma-4-E4B-it": AIModelMetadataFields(
        author="Google DeepMind",
        license="Apache-2.0",
        model_description=(
            "Gemma 4 E4B IT is a ~8B-parameter instruction-tuned on-device model from "
            "Google's Gemma 4 family using Per-Layer Embeddings; this export targets the "
            "text decoder. Source: https://huggingface.co/google/gemma-4-E4B-it"
        ),
    ),
    "google/gemma-4-E2B-it-qat-mobile-transformers": AIModelMetadataFields(
        author="Google DeepMind",
        license="Apache-2.0",
        model_description=(
            "Gemma 4 E2B IT QAT is a ~5B-parameter instruction-tuned on-device model from "
            "Google's Gemma 4 family using Per-Layer Embeddings, trained with quantization-aware "
            "training; this export targets the text decoder and keeps the checkpoint's own "
            "quantized weights and, unless exported weights-only, its static INT8 activation "
            "quantization. "
            "Source: https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers"
        ),
    ),
    "google/gemma-4-E4B-it-qat-mobile-transformers": AIModelMetadataFields(
        author="Google DeepMind",
        license="Apache-2.0",
        model_description=(
            "Gemma 4 E4B IT QAT is a ~8B-parameter instruction-tuned on-device model from "
            "Google's Gemma 4 family using Per-Layer Embeddings, trained with quantization-aware "
            "training; this export targets the text decoder and keeps the checkpoint's own "
            "quantized weights and, unless exported weights-only, its static INT8 activation "
            "quantization. "
            "Source: https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers"
        ),
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": AIModelMetadataFields(
        author="Mistral AI",
        license="Apache-2.0",
        model_description=(
            "Mistral 7B Instruct v0.3 is a 7B-parameter instruction-tuned causal "
            "language model from Mistral AI. "
            "Source: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3"
        ),
    ),
    "mistralai/Mixtral-8x7B-Instruct-v0.1": AIModelMetadataFields(
        author="Mistral AI",
        license="Apache-2.0",
        model_description=(
            "Mixtral 8x7B Instruct v0.1 is a sparse mixture-of-experts "
            "instruction-tuned causal language model from Mistral AI. "
            "Source: https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1"
        ),
    ),
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": AIModelMetadataFields(
        author="HuggingFace",
        license="Apache-2.0",
        model_description=(
            "SmolLM2-1.7B-Instruct is a 1.7B-parameter instruction-tuned causal "
            "language model from HuggingFace. "
            "Source: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct"
        ),
    ),
    "HuggingFaceTB/SmolLM2-360M-Instruct": AIModelMetadataFields(
        author="HuggingFace",
        license="Apache-2.0",
        model_description=(
            "SmolLM2-360M-Instruct is a 360M-parameter instruction-tuned causal "
            "language model from HuggingFace. "
            "Source: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"
        ),
    ),
    "HuggingFaceTB/SmolLM2-135M-Instruct": AIModelMetadataFields(
        author="HuggingFace",
        license="Apache-2.0",
        model_description=(
            "SmolLM2-135M-Instruct is a 135M-parameter instruction-tuned causal "
            "language model from HuggingFace. "
            "Source: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct"
        ),
    ),
    "HuggingFaceTB/SmolLM3-3B": AIModelMetadataFields(
        author="HuggingFace",
        license="Apache-2.0",
        model_description=(
            "SmolLM3-3B is a 3B-parameter instruction-tuned causal language model "
            "from HuggingFace, featuring hybrid NoPE/RoPE attention and "
            "long-context support. "
            "Source: https://huggingface.co/HuggingFaceTB/SmolLM3-3B"
        ),
    ),
    "HuggingFaceTB/SmolLM3-3B-Base": AIModelMetadataFields(
        author="HuggingFace",
        license="Apache-2.0",
        model_description=(
            "SmolLM3-3B-Base is a 3B-parameter base causal language model from "
            "HuggingFace, featuring hybrid NoPE/RoPE attention and long-context "
            "support. "
            "Source: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base"
        ),
    ),
    "openai/gpt-oss-20b": AIModelMetadataFields(
        author="OpenAI",
        license="Apache-2.0",
        model_description=(
            "gpt-oss-20b is a 20B-parameter open-weights causal language model "
            "released by OpenAI. "
            "Source: https://huggingface.co/openai/gpt-oss-20b"
        ),
    ),
    "meta-models/Muse-Glimmer-30B": AIModelMetadataFields(
        author="Meta",
        license="Apache-2.0",
        model_description=(
            "Muse Glimmer 30B is a 30B-parameter on-device agentic language model "
            "from Meta with sliding/global attention and gated attention. "
            "Source: https://huggingface.co/meta-models/Muse-Glimmer-30B"
        ),
    ),
    "meta-models/Muse-Glimmer-30B-assistant": AIModelMetadataFields(
        author="Meta",
        license="Apache-2.0",
        model_description=(
            "Muse Glimmer 30B assistant is a speculative-decoding drafter "
            "companion for Meta's Muse Glimmer 30B model (5 transformer layers, "
            "sliding-window only). "
            "Source: https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant"
        ),
    ),
    # ---- VLMs ----
    "apple/FastVLM-0.5B": AIModelMetadataFields(
        author="Apple",
        license="Apple Machine Learning Research Model License Agreement",
        model_description=(
            "FastVLM 0.5B is a 0.5B-parameter vision-language model from Apple "
            "using a FastViTHD image encoder optimized for efficient on-device "
            "inference. "
            "Source: https://huggingface.co/apple/FastVLM-0.5B"
        ),
    ),
    "apple/FastVLM-1.5B": AIModelMetadataFields(
        author="Apple",
        license="Apple Machine Learning Research Model License Agreement",
        model_description=(
            "FastVLM 1.5B is a 1.5B-parameter vision-language model from Apple "
            "using a FastViTHD image encoder optimized for efficient on-device "
            "inference. "
            "Source: https://huggingface.co/apple/FastVLM-1.5B"
        ),
    ),
    "apple/FastVLM-7B": AIModelMetadataFields(
        author="Apple",
        license="Apple Machine Learning Research Model License Agreement",
        model_description=(
            "FastVLM 7B is a 7B-parameter vision-language model from Apple "
            "using a FastViTHD image encoder optimized for efficient on-device "
            "inference. "
            "Source: https://huggingface.co/apple/FastVLM-7B"
        ),
    ),
    "Qwen/Qwen3-VL-2B-Instruct": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-VL-2B-Instruct is a 2B-parameter instruction-tuned "
            "vision-language model from the Qwen3-VL family. "
            "Source: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
        ),
    ),
    "PaddlePaddle/PaddleOCR-VL-1.6": AIModelMetadataFields(
        author="PaddlePaddle",
        license="Apache-2.0",
        model_description=(
            "PaddleOCR-VL-1.6 is a 0.9B-parameter vision-language model that recognizes "
            "text, tables, formulas and charts in document regions. "
            "Source: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6"
        ),
    ),
    "PaddlePaddle/PaddleOCR-VL-1.8": AIModelMetadataFields(
        author="PaddlePaddle",
        license="Apache-2.0",
        model_description=(
            "PaddleOCR-VL-1.8 is a 0.9B-parameter vision-language model that recognizes "
            "text, tables, formulas and charts in document regions, with the 1.6 "
            "architecture and updated weights. "
            "Source: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8"
        ),
    ),
    # ---- Document layout ----
    "PaddlePaddle/PP-DocLayoutV3_safetensors": AIModelMetadataFields(
        author="PaddlePaddle",
        license="Apache-2.0",
        model_description=(
            "PP-DocLayoutV3 detects document layout regions and their reading order. "
            "Source: https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors"
        ),
    ),
    "PaddlePaddle/PP-DocLayoutV4_safetensors": AIModelMetadataFields(
        author="PaddlePaddle",
        license="Apache-2.0",
        model_description=(
            "PP-DocLayoutV4 detects document layout regions as quadrilaterals, with "
            "their reading order. "
            "Source: https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors"
        ),
    ),
    # ---- Diffusion ----
    "black-forest-labs/FLUX.2-klein-4B": AIModelMetadataFields(
        author="Black Forest Labs",
        license="Apache-2.0",
        model_description=(
            "FLUX.2 [klein] 4B is a distilled, open-weights text-to-image "
            "rectified-flow transformer from Black Forest Labs. "
            "Source: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"
        ),
    ),
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": AIModelMetadataFields(
        author="Wan Team",
        license="Apache-2.0",
        model_description=(
            "Wan 2.1 T2V 1.3B is a 1.3B-parameter text-to-video diffusion "
            "transformer generating 480p video at up to 81 frames. "
            "Source: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        ),
    ),
    "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers": AIModelMetadataFields(
        author="NVIDIA, Sana",
        license="Apache-2.0",
        model_description=(
            "Sana Sprint 0.6B is a few-step (1-4) text-to-image linear-attention "
            "diffusion transformer distilled from Sana, generating 1024×1024 images. "
            "Source: https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
        ),
    ),
    "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers": AIModelMetadataFields(
        author="NVIDIA, Sana",
        license="Apache-2.0",
        model_description=(
            "Sana Sprint 1.6B is a few-step (1-4) text-to-image linear-attention "
            "diffusion transformer distilled from Sana, generating 1024×1024 images. "
            "Source: https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
        ),
    ),
    # ---- Segmentation ----
    "facebook/sam3": AIModelMetadataFields(
        author="N. Carion et al.",
        license="SAM License",
        model_description=(
            "SAM 3 is a unified foundation model for promptable segmentation in "
            "images and videos. It can detect, segment, and track objects using "
            "text or visual prompts such as points, boxes, and masks. "
            "Source: https://github.com/facebookresearch/sam3"
        ),
    ),
    # ---- Embedding ----
    "openai/clip-vit-base-patch32": AIModelMetadataFields(
        author="A. Radford et al.",
        license="MIT",
        model_description=(
            "CLIP (Contrastive Language-Image Pretraining) learns joint representations of "
            "images and text, enabling zero-shot image classification with natural language "
            "labels. Source: https://huggingface.co/openai/clip-vit-base-patch32"
        ),
    ),
    "laion/clap-htsat-unfused": AIModelMetadataFields(
        author="Y. Wu et al.",
        license="Apache-2.0",
        model_description=(
            "CLAP (Contrastive Language-Audio Pretraining) learns joint representations of "
            "audio and text, enabling zero-shot audio classification with natural language "
            "labels. Source: https://huggingface.co/laion/clap-htsat-unfused"
        ),
    ),
    "google/embeddinggemma-2": AIModelMetadataFields(
        author="Google DeepMind",
        license="Apache-2.0",
        model_description=(
            "EmbeddingGemma 2 is a multimodal retrieval embedding model from Google DeepMind "
            "producing 768-d L2-normalized vectors (Matryoshka prefixes 512/256/128) for text "
            "and images in one space. "
            "Source: https://huggingface.co/google/embeddinggemma-2"
        ),
    ),
    "Qwen/Qwen3-Embedding-0.6B": AIModelMetadataFields(
        author="Qwen Team",
        license="Apache-2.0",
        model_description=(
            "Qwen3-Embedding-0.6B is a multilingual text embedding model from the Qwen3 family "
            "producing 1024-d L2-normalized vectors (Matryoshka prefixes down to 32) from the "
            "last token. Source: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B"
        ),
    ),
    "fastino/GLiNER2.5-Decide": AIModelMetadataFields(
        author="Fastino AI",
        license="Apache-2.0",
        model_description=(
            "GLiNER2.5-Decide is an English zero-shot decision model on a DeBERTa-v3-large "
            "encoder: given a text and caller-named tasks and labels, one forward pass returns a "
            "logit per label. Source: https://huggingface.co/fastino/GLiNER2.5-Decide"
        ),
    ),
}


def build_aimodel_metadata(hf_model_id: str, component: str | None = None) -> AIModelAssetMetadata:
    """Build an :class:`AIModelAssetMetadata` for ``hf_model_id``.

    Stamps the current time as ``creation_date``. If ``component`` is given
    (e.g. ``"TextEncoder"``, ``"VAEDecoder"``, ``"vision"``), it is appended
    to ``model_description`` so multi-component bundles can identify which
    sub-model an asset is. If no metadata entry is registered for the given
    id, logs a loud warning and returns metadata with only ``creation_date``
    populated (author/license/description left blank), so the export still
    completes.
    """
    fields = _METADATA.get(hf_model_id)
    if fields is None:
        banner = "!" * 80
        logger.warning(
            "\n%s\n"
            "WARNING: No AIModel metadata registered for hf_model_id '%s'.\n"
            "         The exported asset will ship without author/license/"
            "description fields.\n"
            "         Add an entry to coreai_models/export/metadata.py.\n"
            "%s",
            banner,
            hf_model_id,
            banner,
        )

    metadata = AIModelAssetMetadata()
    if fields is not None:
        metadata.author = fields.author
        metadata.license = fields.license
        description = fields.model_description
        if component:
            description = f"{description} — {component} component."
        metadata.model_description = description
    metadata.creation_date = int(time.time())
    return metadata
