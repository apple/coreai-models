# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Checkpoint names and multimodal RoPE shared by the macOS and iOS PaddleOCR-VL models.

PaddleOCR-VL's text decoder uses three-axis multimodal RoPE (M-RoPE): an image token's
position is (time, row, column) and a text token's is the same index on all three axes.
The Core AI graphs take the selected cos/sin as ``rope_cos``/``rope_sin`` inputs rather
than gathering them from ``position_ids`` in the graph, as ``primitives/ios/rope.py``
describes for multi-position models.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from coreai_models._hf import resolve_rope_theta

#: Prefixes of the text decoder and the vision tower in the original checkpoint.
TEXT_PREFIXES = ("model.layers.", "model.norm.", "model.embed_tokens.", "lm_head.")
VISION_PREFIXES = ("visual.vision_model.", "mlp_AR.")

# Transformers module names -> original checkpoint names, for state dicts taken from
# ``PaddleOCRVLForConditionalGeneration`` rather than read from the safetensors files.
_HF_MODULE_PREFIXES = (
    ("model.visual.", "visual."),
    ("model.projector.", "mlp_AR."),
    ("model.language_model.", "model."),
)


def to_checkpoint_names(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename a Transformers ``PaddleOCRVLForConditionalGeneration`` state dict to the
    checkpoint's own tensor names. Names already in checkpoint form pass through."""
    renamed = {}
    for name, tensor in state_dict.items():
        for module_prefix, checkpoint_prefix in _HF_MODULE_PREFIXES:
            if name.startswith(module_prefix):
                name = checkpoint_prefix + name.removeprefix(module_prefix)
                break
        renamed[name] = tensor
    return renamed


def mrope_position_ids(
    prompt_ids: Sequence[int], image_token_id: int, grid: tuple[int, int] | None
) -> torch.Tensor:
    """``[L, 3]`` (time, row, column) positions of a prompt with at most one image.

    ``grid`` is the image's merged-token grid ``(rows, columns)``; the prompt must hold
    ``rows * columns`` consecutive ``image_token_id`` placeholders. Text after the image
    continues from ``max(rows, columns)`` past the image's first position, as in
    ``PaddleOCRVLModel.get_rope_index``.
    """
    ids = list(prompt_ids)
    count = ids.count(image_token_id)
    if grid is None:
        if count:
            raise ValueError(f"prompt has {count} image tokens but no image grid")
        return torch.arange(len(ids)).unsqueeze(-1).expand(-1, 3)
    rows, columns = grid
    if count != rows * columns:
        raise ValueError(f"prompt has {count} image tokens, expected {rows} x {columns}")
    start = ids.index(image_token_id)
    if ids[start : start + count] != [image_token_id] * count:
        raise ValueError("image tokens must be consecutive")
    row, column = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    image = torch.stack((torch.zeros(count, dtype=torch.long), row.flatten(), column.flatten()), -1)
    after = torch.arange(len(ids) - start - count) + start + max(rows, columns)
    return torch.cat(
        (
            torch.arange(start).unsqueeze(-1).expand(-1, 3),
            image + start,
            after.unsqueeze(-1).expand(-1, 3),
        )
    )


def mrope_cos_sin(
    positions: torch.Tensor,
    *,
    head_dim: int,
    rope_theta: float,
    mrope_section: Sequence[int],
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rope_cos``/``rope_sin`` ``[1, L, head_dim]`` for ``[L, 3]`` M-RoPE positions.

    Frequency band ``i`` takes its angle from axis ``axes[i]``, where the bands are split
    by ``mrope_section`` (time, row, column), and the half-dim table is doubled for
    rotate-half, matching ``apply_multimodal_rotary_pos_emb``.
    """
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if sum(mrope_section) != inv_freq.numel():
        raise ValueError(f"mrope_section {list(mrope_section)} does not cover head_dim {head_dim}")
    axes = torch.repeat_interleave(torch.arange(3), torch.tensor(list(mrope_section)))
    angles = positions.float()[:, axes] * inv_freq  # [L, head_dim / 2]
    angles = torch.cat((angles, angles), -1).unsqueeze(0)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def mrope_config(config: Any) -> dict[str, Any]:
    """M-RoPE parameters of a PaddleOCR-VL text config, written as ``language.overrides.mrope``.

    This is the block Qwen3.5 ``--host-rope`` writes, from which the runner builds the
    ``rope_cos``/``rope_sin`` rows. PaddleOCR-VL rotates the whole head, so ``rotary_dim`` is
    ``head_dim``, and gives each axis a contiguous chunk of ``mrope_section`` frequencies
    (``apply_multimodal_rotary_pos_emb``), so ``mrope_interleaved`` is false.
    """
    return {
        "rotary_dim": int(config.head_dim),
        "rope_theta": float(resolve_rope_theta(config)),
        "mrope_section": [int(s) for s in config.rope_parameters["mrope_section"]],
        "mrope_interleaved": False,
    }
