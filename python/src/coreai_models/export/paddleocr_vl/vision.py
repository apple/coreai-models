# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export the PaddleOCR-VL vision encoder and projector as ``vision.aimodel``.

One ``encode_image_<size>`` function per canvas size, written by the Gemma 4 vision
writer, so the bundle follows the size-ladder contract the Swift runtime reads
(``vision.image_sizes``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from coreai_torch import TorchConverter

from coreai_models.export.gemma4_vision import _validated_image_sizes, _write_vision_asset
from coreai_models.models.ios.paddleocr_vl_vision import PaddleOCRVisionEncoderForiOS

from . import compression

logger = logging.getLogger(__name__)


def build_vision_encoder(
    vl_config, tensors: dict[str, torch.Tensor], image_size: int
) -> PaddleOCRVisionEncoderForiOS:
    """The float16 vision encoder and projector, loaded from checkpoint-named tensors."""
    encoder = PaddleOCRVisionEncoderForiOS(
        vl_config.vision_config, vl_config.text_config.hidden_size, image_size
    )
    return encoder.load_checkpoint(tensors).half().eval()


def export_vision(
    vl_config,
    tensors: dict[str, torch.Tensor],
    output: Path,
    *,
    image_sizes: tuple[int, ...],
    palette_bits: int,
    hf_model_id: str,
    mode: TorchConverter.Mode,
) -> tuple[int, ...]:
    """Write ``output`` and return the validated, ascending ``image_sizes``."""
    vision = vl_config.vision_config
    image_sizes = _validated_image_sizes(
        image_sizes, patch_size=vision.patch_size, pooling_kernel_size=vision.spatial_merge_size
    )
    encoder = build_vision_encoder(vl_config, tensors, image_sizes[0])
    if palette_bits:
        # Only the projector MLP is palettized; the encoder stays float16.
        merged = vision.hidden_size * vision.spatial_merge_size**2
        example = torch.randn(1, merged, 1, encoder.num_soft_tokens, dtype=torch.float16)
        logger.info(f"Palettizing the projector MLP to {palette_bits} bits...")
        mlp = compression.palettize(encoder.projector.mlp, (example,), palette_bits)
        encoder.projector.mlp = mlp
    _write_vision_asset(
        encoder,
        encoder,
        image_sizes,
        target_dtype=torch.float16,
        vision_path=output,
        hf_model_id=hf_model_id,
        overwrite=False,
        mode=mode,
    )
    return image_sizes
