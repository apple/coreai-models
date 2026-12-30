# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""PaddleOCR-VL vision encoder and projector as one static-shape graph per canvas size.

The ``encode_image_<size>`` contract of ``export/gemma4_vision.py``, which the Swift
``CoreAIStaticShapeEngine`` drives:

  - ``pixel_values [1, 3, S, S]`` float16 in ``[0, 1]``: the image letterboxed into the
    top-left of the canvas in whole ``patch_size * spatial_merge_size`` blocks.
  - ``attn_mask [1, N, 1, N]`` float16 over the ``N = (S / patch_size)**2`` patches, key
    then query, ``0`` for real keys and a large negative value for padding keys.
  - output ``[1, T, text_hidden_size]`` with ``T = N / spatial_merge_size**2`` merged tokens
    in row-major order over the canvas; the runner keeps the top-left real rectangle.

Everything else is in the graph, in the channels-first (BC1S) layout with 1x1 Conv2d
projections the Neural Engine runs well: normalization to ``[-1, 1]``, patch embedding,
the learned position table bilinearly resized to the image's real patch grid (read from
the mask, as Transformers resizes it to each image's grid), 2D RoPE, the encoder, the
projector's LayerNorm, the 2x2 patch merge and the projector MLP. The RoPE and
resize tables depend only on the canvas size and are baked per size by ``resize_to``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_models.primitives.ios.layer_norm import LayerNormReauthored
from coreai_models.primitives.ios.rope import apply_rope


def _conv1x1(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)


class VisionAttention(nn.Module):
    """Head-batched bidirectional attention over query chunks, as in
    ``models/ios/embedding_gemma2_vision.py``, with an additive key bias."""

    def __init__(self, hidden_size: int, num_heads: int, query_chunk: int = 512) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query_chunk = query_chunk
        self.q_proj = _conv1x1(hidden_size, hidden_size)
        self.k_proj = _conv1x1(hidden_size, hidden_size)
        self.v_proj = _conv1x1(hidden_size, hidden_size)
        self.out_proj = _conv1x1(hidden_size, hidden_size)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], self.num_heads, self.head_dim, x.shape[-1])

    def forward(self, x, rope_cos, rope_sin, key_bias) -> torch.Tensor:
        batch, channels, _, patches = x.shape
        query = apply_rope(self._heads(self.q_proj(x)), rope_cos, rope_sin, head_axis=None, dim=2)
        key = apply_rope(self._heads(self.k_proj(x)), rope_cos, rope_sin, head_axis=None, dim=2)
        value = self._heads(self.v_proj(x)).transpose(2, 3)  # (B, H, P, hd)
        # Scale the query first so float16 scores stay in range.
        query = (query * self.head_dim**-0.5).transpose(2, 3)  # (B, H, P, hd)
        chunks = []
        for start in range(0, patches, self.query_chunk):
            scores = query[:, :, start : start + self.query_chunk] @ key + key_bias
            chunks.append(scores.softmax(-1) @ value)
        out = torch.cat(chunks, 2) if len(chunks) > 1 else chunks[0]  # (B, H, P, hd)
        return self.out_proj(out.transpose(2, 3).reshape(batch, channels, 1, patches))


class VisionEncoderLayer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        dim, eps = config.hidden_size, config.layer_norm_eps
        self.layer_norm1 = LayerNormReauthored(dim, eps=eps)
        self.self_attn = VisionAttention(dim, config.num_attention_heads)
        self.layer_norm2 = LayerNormReauthored(dim, eps=eps)
        self.fc1 = _conv1x1(dim, config.intermediate_size)
        self.fc2 = _conv1x1(config.intermediate_size, dim)

    def forward(self, x, rope_cos, rope_sin, key_bias) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), rope_cos, rope_sin, key_bias)
        return x + self.fc2(F.gelu(self.fc1(self.layer_norm2(x)), approximate="tanh"))


class ProjectorMLP(nn.Module):
    """``linear_1 -> GELU -> linear_2`` over merged patches, ``(B, 4C, 1, T) -> (B, D, 1, T)``.

    Kept apart from the merge so compression can replace it without touching shapes.
    """

    def __init__(self, merged_size: int, text_hidden_size: int) -> None:
        super().__init__()
        self.linear_1 = _conv1x1(merged_size, merged_size)
        self.linear_2 = _conv1x1(merged_size, text_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(x)))


class Projector(nn.Module):
    """``PaddleOCRProjector``: LayerNorm, ``merge x merge`` patch merge, then the MLP.

    ``(B, C, 1, G * G)`` row-major patches -> ``(B, text_hidden, 1, (G / merge)**2)``.
    """

    def __init__(self, vision_hidden_size: int, text_hidden_size: int, merge: int) -> None:
        super().__init__()
        self.merge = merge
        self.pre_norm = LayerNormReauthored(vision_hidden_size, eps=1e-5)
        self.mlp = ProjectorMLP(vision_hidden_size * merge * merge, text_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre_norm(x)
        channels, patches, m = x.shape[1], x.shape[-1], self.merge
        grid = math.isqrt(patches)
        blocks = grid // m
        # (C, rows, dy, cols, dx) -> (dy, dx, C, rows, cols): the (dy, dx, C) feature order
        # of PaddleOCRProjector's reshape.
        x = x.reshape(channels, blocks, m, blocks, m).permute(2, 4, 0, 1, 3)
        return self.mlp(x.reshape(1, m * m * channels, 1, blocks * blocks))


class PaddleOCRVisionEncoderForiOS(nn.Module):
    """``(pixel_values [1, 3, S, S], attn_mask [1, N, 1, N]) -> [1, T, text_hidden_size]``."""

    def __init__(self, vision_config, text_hidden_size: int, image_size: int) -> None:
        super().__init__()
        self.patch_size = vision_config.patch_size
        self.merge = vision_config.spatial_merge_size
        self.hidden_size = vision_config.hidden_size
        self.head_dim = vision_config.hidden_size // vision_config.num_attention_heads
        # Side of the learned position grid that is resized to each image (27 for 384 / 14).
        self.table_side = vision_config.image_size // vision_config.patch_size

        self.patch_embedding = nn.Conv2d(
            3, self.hidden_size, kernel_size=self.patch_size, stride=self.patch_size, bias=True
        )
        self.layers = nn.ModuleList(
            [VisionEncoderLayer(vision_config) for _ in range(vision_config.num_hidden_layers)]
        )
        self.post_layernorm = LayerNormReauthored(
            self.hidden_size, eps=vision_config.layer_norm_eps
        )
        self.projector = Projector(self.hidden_size, text_hidden_size, self.merge)
        # [side, side * C]: the learned table, one table row per position-grid row.
        self.register_buffer(
            "position_table",
            torch.zeros(self.table_side, self.table_side * self.hidden_size),
            persistent=False,
        )
        self.resize_to(image_size)

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid * self.grid

    @property
    def num_soft_tokens(self) -> int:
        return self.num_patches // (self.merge * self.merge)

    @torch.no_grad()
    def resize_to(self, image_size: int) -> None:
        """Bake the RoPE and position-resize tables for an ``image_size`` canvas."""
        block = self.patch_size * self.merge
        if image_size <= 0 or image_size % block:
            raise ValueError(f"image_size {image_size} is not a positive multiple of {block}")
        self.image_size = image_size
        grid, side = self.grid, self.table_side
        dtype = self.patch_embedding.weight.dtype
        device = self.patch_embedding.weight.device

        # 2D RoPE as PaddleOCRVisionRotaryEmbedding: half the head dim per axis, (row, col).
        rotary_dim = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
        rows, cols = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        angles = torch.cat(
            (rows.reshape(-1, 1) * inv_freq, cols.reshape(-1, 1) * inv_freq), dim=-1
        ).repeat(1, 2)  # [N, head_dim]
        rope = angles.t().reshape(1, 1, self.head_dim, grid * grid)
        self.register_buffer("rope_cos", rope.cos().to(device, dtype), persistent=False)
        self.register_buffer("rope_sin", rope.sin().to(device, dtype), persistent=False)

        # resize_table[n - 1] is the [grid, side] bilinear (align_corners=False) weight
        # matrix that resizes `side` table rows to `n` output rows, zero beyond row n.
        # Bilinear resizing is separable, so the same table serves both axes.
        table = torch.zeros(grid, grid, side)
        eye = torch.eye(side).unsqueeze(0)  # [1, side, side]: one basis vector per channel
        for n in range(1, grid + 1):
            weights = F.interpolate(eye, size=n, mode="linear", align_corners=False)
            table[n - 1, :n] = weights[0].t()
        self.register_buffer(
            "resize_table", table.reshape(grid, grid * side).to(device, dtype), persistent=False
        )
        self.register_buffer(
            "grid_sizes", torch.arange(1, grid + 1).to(device, dtype), persistent=False
        )

    def _position_embedding(self, valid: torch.Tensor) -> torch.Tensor:
        """The learned table resized to the real ``rows x cols`` grid, ``(1, C, 1, N)``."""
        grid, side, dtype = self.grid, self.table_side, valid.dtype
        valid = valid.reshape(grid, grid)
        rows = valid[:, :1].sum(0, keepdim=True)  # [1, 1]
        cols = valid[:1, :].sum(1, keepdim=True)
        # Exact one-hot of the real size over 1..grid, so the lookup is a matmul.
        sizes = self.grid_sizes.to(dtype)
        resize_rows = (
            torch.relu(1.0 - (rows - sizes).abs()) @ self.resize_table.to(dtype)
        ).reshape(grid, side)
        resize_cols = (
            torch.relu(1.0 - (cols - sizes).abs()) @ self.resize_table.to(dtype)
        ).reshape(grid, side)
        by_row = resize_rows @ self.position_table.to(dtype)  # [grid, side * C]
        by_row = by_row.reshape(grid, side, self.hidden_size).permute(2, 0, 1)  # [C, grid, side]
        pos = by_row @ resize_cols.t()  # [C, grid, grid]
        return pos.reshape(1, self.hidden_size, 1, grid * grid)

    def forward(self, pixel_values: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        dtype = self.patch_embedding.weight.dtype
        patches = self.num_patches
        # Padding keys are masked for every query, so the first query's column is the key bias.
        key_bias = attn_mask.to(dtype)[:, :, :, :1].reshape(1, 1, 1, patches)
        valid = (key_bias + 1.0).clamp(0.0, 1.0)  # 1 for real patches, 0 for padding

        x = self.patch_embedding(pixel_values.to(dtype) * 2.0 - 1.0)  # [-1, 1] as the processor
        x = x.reshape(1, self.hidden_size, 1, patches) + self._position_embedding(valid)
        cos, sin = self.rope_cos.to(dtype), self.rope_sin.to(dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, key_bias)
        x = self.projector(self.post_layernorm(x))  # (1, text_hidden, 1, T)
        return x.squeeze(2).transpose(1, 2)

    @torch.no_grad()
    def load_checkpoint(self, tensors: dict[str, torch.Tensor]) -> PaddleOCRVisionEncoderForiOS:
        """Load checkpoint-named vision and projector tensors (see ``VISION_PREFIXES``)."""
        prefix = "visual.vision_model."
        state = {}
        for name, tensor in tensors.items():
            if name.startswith("mlp_AR.pre_norm."):
                name = "projector." + name.removeprefix("mlp_AR.")
            elif name.startswith("mlp_AR."):
                name = "projector.mlp." + name.removeprefix("mlp_AR.")
            elif name.startswith(prefix):
                name = name.removeprefix(prefix)
                name = name.replace("embeddings.patch_embedding.", "patch_embedding.")
                name = name.replace("encoder.layers.", "layers.").replace("mlp.", "")
            else:
                continue
            state[name] = tensor

        table = state.pop("embeddings.position_embedding.weight")
        state.pop("embeddings.packing_position_embedding.weight", None)
        for name in [n for n in state if n.startswith(("head.", "embeddings."))]:
            state.pop(name)  # pooling head and packing table, unused by PaddleOCR
        own = self.state_dict()
        for name, tensor in state.items():
            if name in own and own[name].dim() == 4 and tensor.dim() < 4:
                state[name] = tensor.reshape(own[name].shape)
        self.load_state_dict(state, strict=True)
        self.position_table.copy_(table.reshape(self.table_side, -1))
        return self
