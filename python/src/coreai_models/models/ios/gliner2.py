# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Neural Engine float16 GLiNER2 classifier, channels-first (BC1S) conv layout.

The macOS model (``coreai_models.models.macos.gliner2``) rewritten for static shapes: hidden
states are ``(B, C, 1, L)``, every linear is a 1x1 ``Conv2d``, LayerNorms divide by the max
magnitude first so float16 cannot overflow, and the GELU is the sigmoid form.

Attention runs through :class:`BidirectionalSDPA` with an additive per-head mask ``(B, H, L, L)``
that holds DeBERTa's content-to-position and position-to-content scores plus the padding mask. The
relative position keys and queries depend only on the weights: for each layer they are stored
once, already gathered to one column per relative offset of the longest row
(``max_position_embeddings``). The scores against those offsets are realigned to ``(L, L)`` with
the same reshape (``skew``) as the macOS model, in blocks of rows the Neural Engine compiler can
allocate, so the graph has no gather besides the token embedding lookup. The DeBERTa scale
``1 / sqrt(3 * head_dim)`` is folded into the query projection and the relative position queries.

The classification head reads the ``[L]`` token states with a one-hot matmul built from
``label_positions`` and runs in float16; the logits are returned as float32. The inputs keep the
macOS int32 types, so the token embedding lookup and the int32 casts compile outside the Neural
Engine region; everything from the embedding LayerNorm to the logits compiles into it.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_models._constants import MASK_NEG
from coreai_models.models.macos.gliner2 import (
    DebertaV2EncoderConfig,
    GLiNER2Classifier,
    GLiNER2Config,
    load_gliner2_classifier,
    relative_index,
)
from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA
from coreai_models.primitives.ios.gelu import gelu_ane
from coreai_models.primitives.ios.layer_norm import MaxAbsLayerNorm

# Largest ``rows * width`` a realigned block of relative scores flattens to. The Neural Engine
# compiler failed to allocate the whole ``[L, 2L - 1]`` flattening at 256 tokens but not at 128
# (``128 * 255``), so longer rows are realigned in blocks of rows.
SKEW_BLOCK_ELEMENTS = 32768


def skew_rows(scores: torch.Tensor, length: int) -> torch.Tensor:
    """``[..., R, L + R - 1] -> [..., R, L]``: ``out[..., i, j] = scores[..., i, j - i + R - 1]``.

    The macOS ``skew`` for a block of ``R`` rows: once the first ``R - 1`` elements of the
    flattened scores are dropped, row ``i`` starts ``L + R - 2`` elements after row ``i - 1``.
    """
    *lead, rows, width = scores.shape
    if width != length + rows - 1:
        raise ValueError(f"skew_rows needs [..., R, L + R - 1], got {tuple(scores.shape)}")
    if rows == 1:
        return scores
    flat = scores.reshape(*lead, rows * width)[..., rows - 1 : rows - 1 + rows * (width - 1)]
    return flat.reshape(*lead, rows, width - 1)[..., :length]


def skew_block_rows(length: int) -> int:
    """Rows per realigned block: ``length`` halved until a block fits ``SKEW_BLOCK_ELEMENTS``."""
    rows = length
    while rows > 1 and rows * (length + rows - 1) > SKEW_BLOCK_ELEMENTS:
        rows //= 2
    return rows


def relative_scores(x: torch.Tensor, table: torch.Tensor, max_length: int) -> torch.Tensor:
    """``out[..., i, j] = x[..., i, :] . table[..., max_length - 1 + (j - i)]`` as ``[..., L, L]``.

    ``x`` is ``[B, heads, L, head_dim]`` and ``table`` ``[heads, head_dim, 2 max_length - 1]``
    holds one column per offset ``-(max_length - 1) .. max_length - 1``. ``x`` is scored against
    the whole table, and each block of rows ``r0 .. r0 + R`` slices the ``L + R - 1`` offsets it
    needs, ``-(r0 + R - 1) .. L - 1 - r0``, and is realigned with ``skew_rows``. Slicing the
    scores rather than the table keeps the table one shared constant: the converter folds a
    slice of a constant into a new constant per function.
    """
    length = x.shape[-2]
    if length > max_length:
        raise ValueError(f"length {length} exceeds max_position_embeddings {max_length}")
    scores = x @ table  # [B, heads, L, 2 max_length - 1]
    rows = skew_block_rows(length)
    blocks = []
    for r0 in range(0, length, rows):
        r = min(rows, length - r0)
        start = max_length - r0 - r
        block = scores[..., r0 : r0 + r, start : start + length + r - 1]
        blocks.append(skew_rows(block, length))
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-2)


def conv1x1(cin: int, cout: int, bias: bool = True) -> nn.Conv2d:
    """1x1 ``Conv2d``, the BC1S form of a ``Linear``."""
    return nn.Conv2d(cin, cout, kernel_size=1, bias=bias)


class DisentangledSelfAttention(nn.Module):
    """DeBERTa-v2 self-attention over ``(B, C, 1, L)`` with the position terms in the mask.

    ``pos_key`` and ``pos_query`` ``[heads, head_dim, 2 N - 1]`` hold the relative position keys
    and queries of offsets ``-(N - 1) .. N - 1`` for ``N = max_position_embeddings``, in the
    order ``skew`` reads them (``c2p`` reversed, ``p2c`` not); ``pos_query`` carries the score
    scale.
    """

    pos_key: torch.Tensor
    pos_query: torch.Tensor

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.max_length = config.max_position_embeddings
        self.query_proj = conv1x1(hidden, hidden)
        self.key_proj = conv1x1(hidden, hidden)
        self.value_proj = conv1x1(hidden, hidden)
        offsets = 2 * self.max_length - 1
        shape = (self.num_heads, self.head_dim, offsets)
        self.register_buffer("pos_key", torch.zeros(shape))
        self.register_buffer("pos_query", torch.zeros(shape))
        self.sdpa = BidirectionalSDPA(
            self.num_heads, self.head_dim, query_chunk_size=self.max_length, scale=1.0
        )

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, 1, L) -> (B, heads, L, head_dim)``."""
        b, _, _, length = x.shape
        return x.reshape(b, self.num_heads, self.head_dim, length).transpose(-1, -2)

    def position_bias(
        self, query: torch.Tensor, key: torch.Tensor, key_bias: torch.Tensor
    ) -> torch.Tensor:
        """``c2p + p2c + key_bias`` as ``(B, heads, L, L)``, query first."""
        length = query.shape[-1]
        if length > self.max_length:
            raise ValueError(f"length {length} exceeds max_position_embeddings {self.max_length}")
        c2p = relative_scores(self._heads(query), self.pos_key, self.max_length)
        p2c = relative_scores(self._heads(key), self.pos_query, self.max_length)
        return c2p + p2c.transpose(-1, -2) + key_bias

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        query = self.query_proj(x)
        key = self.key_proj(x)
        value = self.value_proj(x)
        return self.sdpa(query, key, value, self.position_bias(query, key, key_bias))


class DebertaV2Layer(nn.Module):
    """``LayerNorm(x + attention)`` then ``LayerNorm(h + MLP(h))``, over ``(B, C, 1, L)``."""

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.layer_norm_eps
        self.attention = DisentangledSelfAttention(config)
        self.attention_output = conv1x1(hidden, hidden)
        self.attention_norm = MaxAbsLayerNorm(hidden, eps)
        self.intermediate = conv1x1(hidden, config.intermediate_size)
        self.output = conv1x1(config.intermediate_size, hidden)
        self.output_norm = MaxAbsLayerNorm(hidden, eps)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        x = self.attention_norm(self.attention_output(self.attention(x, key_bias)) + x)
        return self.output_norm(self.output(gelu_ane(self.intermediate(x))) + x)


class GLiNER2ClassifierForNeuralEngine(nn.Module):
    """``(input_ids, attention_mask, label_positions) -> logits`` ``[B, K]`` float32.

    The same inputs as the macOS ``GLiNER2Classifier``: ``input_ids`` and ``attention_mask``
    ``[B, L]`` int32 (``L <= max_position_embeddings``), ``label_positions`` ``[B, K]`` int32.
    """

    def __init__(self, config: GLiNER2Config) -> None:
        super().__init__()
        self.config = config
        enc = config.encoder
        hidden, eps = enc.hidden_size, enc.layer_norm_eps
        self.word_embeddings = nn.Embedding(enc.vocab_size, hidden)
        self.embedding_norm = MaxAbsLayerNorm(hidden, eps)
        self.layers = nn.ModuleList(DebertaV2Layer(enc) for _ in range(enc.num_hidden_layers))
        self.classifier_hidden = conv1x1(hidden, 2 * hidden)
        self.classifier_out = conv1x1(2 * hidden, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        label_positions: torch.Tensor,
    ) -> torch.Tensor:
        b, length = input_ids.shape
        dtype = self.word_embeddings.weight.dtype
        x = self.word_embeddings(input_ids).transpose(1, 2).unsqueeze(2)  # (B, C, 1, L)
        mask = attention_mask.to(dtype).reshape(b, 1, 1, length)
        x = self.embedding_norm(x) * mask
        key_bias = (1.0 - mask) * MASK_NEG  # (B, 1, 1, L): broadcast over heads and queries
        for layer in self.layers:
            x = layer(x, key_bias)
        # One-hot rows select the label marker states: (B, K, L) @ (B, L, C) -> (B, K, C).
        positions = torch.arange(length, device=x.device, dtype=dtype)
        one_hot = (label_positions.to(dtype).unsqueeze(-1) == positions).to(dtype)
        labels = (one_hot @ x.squeeze(2).transpose(1, 2)).transpose(1, 2).unsqueeze(2)
        logits = self.classifier_out(torch.relu(self.classifier_hidden(labels)))  # (B, 1, 1, K)
        return logits.reshape(b, -1).to(torch.float32)


def _conv_weight(linear: nn.Linear, scale: float = 1.0) -> dict[str, torch.Tensor]:
    weight = linear.weight.detach().float() * scale
    out = {"weight": weight.reshape(*weight.shape, 1, 1)}
    if linear.bias is not None:
        out["bias"] = linear.bias.detach().float() * scale
    return out


def _layer_norm(norm: nn.LayerNorm) -> dict[str, torch.Tensor]:
    dim = norm.normalized_shape[0]
    return {
        "weight": norm.weight.detach().float().reshape(1, dim, 1, 1),
        "bias": norm.bias.detach().float().reshape(1, dim, 1, 1),
    }


def _prefixed(prefix: str, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {f"{prefix}.{name}": value for name, value in tensors.items()}


@torch.no_grad()
def from_macos(
    mac: GLiNER2Classifier, dtype: torch.dtype = torch.float16
) -> GLiNER2ClassifierForNeuralEngine:
    """Build the Neural Engine classifier from a loaded macOS ``GLiNER2Classifier``.

    The macOS model's weights are read in float32 and the model is left unchanged; its relative
    projections are recomputed from the float32 weights.

    Raises:
        RuntimeError: if the converted weights miss a parameter or buffer of the Neural Engine
            model (other than the attention scale buffers) or hold a key it does not have.
    """
    config = mac.config
    enc = config.encoder
    scale = 1.0 / math.sqrt(3 * enc.head_dim)
    length = enc.max_position_embeddings
    c2p_index = relative_index(length, enc, flip=True)
    p2c_index = relative_index(length, enc, flip=False)
    encoder = mac.encoder
    norm = encoder.encoder.LayerNorm
    rel = F.layer_norm(
        encoder.encoder.rel_embeddings.weight.float(),
        norm.normalized_shape,
        norm.weight.float(),
        norm.bias.float(),
        norm.eps,
    )
    state: dict[str, torch.Tensor] = {
        "word_embeddings.weight": encoder.embeddings.word_embeddings.weight.float(),
        **_prefixed("embedding_norm", _layer_norm(encoder.embeddings.LayerNorm)),
    }
    for i, layer in enumerate(encoder.encoder.layer):
        attn = layer.attention.self
        # [heads, 2 span, head_dim], as the macOS ``relative_projections``.
        pos_key, pos_query = (
            F.linear(rel, proj.weight.float(), proj.bias.float())
            .reshape(rel.shape[0], attn.num_heads, attn.head_dim)
            .transpose(0, 1)
            for proj in (attn.key_proj, attn.query_proj)
        )
        p = f"layers.{i}"
        state.update(_prefixed(f"{p}.attention.query_proj", _conv_weight(attn.query_proj, scale)))
        state.update(_prefixed(f"{p}.attention.key_proj", _conv_weight(attn.key_proj)))
        state.update(_prefixed(f"{p}.attention.value_proj", _conv_weight(attn.value_proj)))
        state[f"{p}.attention.pos_key"] = pos_key[:, c2p_index].transpose(1, 2)
        state[f"{p}.attention.pos_query"] = (pos_query[:, p2c_index] * scale).transpose(1, 2)
        out = layer.attention.output
        state.update(_prefixed(f"{p}.attention_output", _conv_weight(out.dense)))
        state.update(_prefixed(f"{p}.attention_norm", _layer_norm(out.LayerNorm)))
        state.update(_prefixed(f"{p}.intermediate", _conv_weight(layer.intermediate.dense)))
        state.update(_prefixed(f"{p}.output", _conv_weight(layer.output.dense)))
        state.update(_prefixed(f"{p}.output_norm", _layer_norm(layer.output.LayerNorm)))
    state.update(_prefixed("classifier_hidden", _conv_weight(mac.classifier[0])))
    state.update(_prefixed("classifier_out", _conv_weight(mac.classifier[2])))
    model = GLiNER2ClassifierForNeuralEngine(config)
    # Only each attention's ``sdpa._scale`` buffer keeps its value from construction.
    result = model.load_state_dict(state, strict=False)
    missing = [key for key in result.missing_keys if not key.endswith(".sdpa._scale")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"the Neural Engine state dict lacks {missing} and has unexpected "
            f"{result.unexpected_keys}"
        )
    return model.to(dtype).eval()


def load_gliner2_classifier_for_neural_engine(
    model_dir: str | Path, dtype: torch.dtype = torch.float16
) -> GLiNER2ClassifierForNeuralEngine:
    """Build the Neural Engine classifier from a GLiNER2 snapshot dir.

    Raises:
        ValueError: on an unsupported config (``GLiNER2Config.from_pretrained``).
        RuntimeError: if the checkpoint lacks a parameter of the model.
    """
    return from_macos(load_gliner2_classifier(model_dir, torch.float32), dtype)


__all__ = [
    "GLiNER2ClassifierForNeuralEngine",
    "from_macos",
    "load_gliner2_classifier_for_neural_engine",
]
