# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export a PaddleOCR-VL region recognizer as a ``kind: vlm`` bundle.

Both platforms write ``vision.aimodel``, one ``encode_image_<size>`` function per canvas
size (``vision.image_sizes``), and the text decoder as ``<name>.aimodel``:

  - macOS: the GPU decoder over ``inputs_embeds`` plus ``embed.aimodel``
    (``vision.token_merge: separate_embedding``).
  - iOS: the Neural Engine decoder in the iOS LLM contract of ``export/ios.py``, which
    embeds its own tokens (``vision.token_merge: decoder_gather``).

The decoders take M-RoPE cos/sin (``language.mrope``) in place of ``position_ids``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
from coreai_torch import TorchConverter
from huggingface_hub import snapshot_download
from transformers import PaddleOCRVLConfig

from coreai_models._constants import EXTEND_FUNCTION_NAME
from coreai_models._hf import resolve_rope_theta
from coreai_models.export.bundle import bundle_llm_asset, staged_bundle_dir
from coreai_models.export.gemma4_vision import _patch_metadata
from coreai_models.export.ios import export_ios_model
from coreai_models.export.metadata import build_aimodel_metadata
from coreai_models.models.base import TraceSpec, read_checkpoint_tensors
from coreai_models.models.ios.paddleocr_vl import PaddleOCRVLForCausalLMForiOS
from coreai_models.models.macos.paddleocr_vl import PaddleOCRVLDecoderForMacOS
from coreai_models.models.paddleocr_vl import TEXT_PREFIXES, VISION_PREFIXES

from . import compression, macos
from .config import (
    CHECKPOINT_REVISIONS,
    COMPRESSION_BITS,
    IMAGE_SIZES,
    MAX_CONTEXT,
    require_model_config,
)
from .vision import export_vision

logger = logging.getLogger(__name__)

#: Compression preset -> bundle directory suffix.
COMPRESSION_PRESETS = {"none": "_fp16", "int8": "", "int4": "_int4"}

PLATFORMS = ("macOS", "iOS")


def bundle_name(model_id: str, preset: str) -> str:
    return (
        model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        + (COMPRESSION_PRESETS[preset])
    )


def export_bundle(
    parent: Path,
    preset: str = "int8",
    *,
    include_debug_info: bool = False,
    platform: str = "macOS",
    model_id: str = "PaddlePaddle/PaddleOCR-VL-1.6",
) -> Path:
    if preset not in COMPRESSION_PRESETS:
        raise ValueError(f"Unknown PaddleOCR compression preset: {preset}")
    if platform not in PLATFORMS:
        raise ValueError(f"Unknown PaddleOCR platform: {platform}")
    name = bundle_name(model_id, preset)
    bundle = parent / platform.lower() / name
    if bundle.exists():
        raise FileExistsError(bundle)
    bundle.parent.mkdir(parents=True, exist_ok=True)

    revision = CHECKPOINT_REVISIONS[model_id]
    checkpoint = Path(
        snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=["*.json", "*.jinja", "tokenizer.model", "model.safetensors"],
        )
    )
    vl_config = PaddleOCRVLConfig.from_pretrained(checkpoint)
    require_model_config(vl_config)
    text_config = vl_config.text_config
    text_config.max_position_embeddings = MAX_CONTEXT
    bits = COMPRESSION_BITS[preset]
    mode = TorchConverter.Mode.DEBUG if include_debug_info else TorchConverter.Mode.RELEASE

    with staged_bundle_dir(bundle) as output:
        image_sizes = export_vision(
            vl_config,
            read_checkpoint_tensors(checkpoint, VISION_PREFIXES, torch.float16),
            output / "vision.aimodel",
            image_sizes=IMAGE_SIZES,
            palette_bits=bits,
            hf_model_id=model_id,
            mode=mode,
        )
        decoder_path = output / f"{name}.aimodel"
        if platform == "macOS":
            _export_macos_text(
                checkpoint, text_config, output, decoder_path, bits, include_debug_info, model_id
            )
        else:
            _export_ios_text(
                checkpoint, text_config, decoder_path, bits, include_debug_info, model_id
            )
        _write_metadata(
            output, checkpoint, vl_config, model_id, revision, preset, platform, name, image_sizes
        )
    return bundle


def _export_macos_text(
    checkpoint, config, output, decoder_path, bits, include_debug_info, model_id
):
    tensors = read_checkpoint_tensors(checkpoint, TEXT_PREFIXES, torch.float16)
    macos.export_embedding(
        tensors["model.embed_tokens.weight"],
        output / "embed.aimodel",
        bits=bits,
        max_context=MAX_CONTEXT,
        hf_model_id=model_id,
        include_debug_info=include_debug_info,
    )
    decoder = PaddleOCRVLDecoderForMacOS(config).half().load_checkpoint(tensors).eval()
    del tensors
    if bits:
        example = tuple(macos.decoder_reference_inputs(config, MAX_CONTEXT).values())
        decoder = compression.quantize_weights(decoder, example, bits)
    macos.export_mac_decoder(
        decoder,
        decoder_path,
        max_context=MAX_CONTEXT,
        hf_model_id=model_id,
        include_debug_info=include_debug_info,
    )


def _export_ios_text(checkpoint, config, decoder_path, bits, include_debug_info, model_id):
    model = PaddleOCRVLForCausalLMForiOS.from_checkpoint(
        checkpoint,
        config,
        max_context_length=MAX_CONTEXT,
        # The float16 preset keeps a float16 table; compressed presets store it as INT8.
        disable_embedding_quantization=not bits,
    )
    if bits:
        spec = TraceSpec(max_context_length=MAX_CONTEXT, cache_seq_len=MAX_CONTEXT)
        reference = model.build_reference_inputs(config, torch.float16, spec)
        example = tuple(reference[EXTEND_FUNCTION_NAME].values())
        model.extend = compression.palettize_neural_engine_decoder(model.extend, example, bits)
    export_config = SimpleNamespace(
        max_context_length=MAX_CONTEXT, include_debug_info=include_debug_info
    )
    program = asyncio.run(export_ios_model(model, config, export_config))
    program.save_asset(decoder_path, build_aimodel_metadata(model_id))


def _write_metadata(
    output: Path,
    checkpoint: Path,
    vl_config,
    model_id: str,
    revision: str,
    preset: str,
    platform: str,
    name: str,
    image_sizes: tuple[int, ...],
) -> None:
    text_config, vision_config = vl_config.text_config, vl_config.vision_config
    bundle_llm_asset(
        bundle_path=output,
        hf_model_id=model_id,
        hf_config=text_config,
        compression=preset,
        name=name,
        tokenizer_model_id=str(checkpoint),  # the pinned snapshot
        extra_language={
            "mrope": {
                "rope_theta": float(resolve_rope_theta(text_config)),
                "mrope_section": list(text_config.rope_parameters["mrope_section"]),
                "head_dim": text_config.head_dim,
            }
        },
    )
    macos = platform == "macOS"
    _patch_metadata(
        output,
        patch_size=vision_config.patch_size,
        pooling_kernel_size=vision_config.spatial_merge_size,
        image_sizes=image_sizes,
        image_token_id=vl_config.image_token_id,
        boi_token_id=getattr(vl_config, "vision_start_token_id", None),
        eoi_token_id=getattr(vl_config, "vision_end_token_id", None),
        pad_token_id=getattr(text_config, "pad_token_id", None),
        token_merge="separate_embedding" if macos else "decoder_gather",
    )
    path = output / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["source"]["revision"] = revision
    if macos:
        metadata["assets"]["embedding"] = "embed.aimodel"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
