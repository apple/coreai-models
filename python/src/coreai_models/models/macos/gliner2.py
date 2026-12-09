# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""GLiNER2 classification model for Core AI export.

A DeBERTa-v2/v3 encoder followed by GLiNER2's classification head. The host writes each task as
``( [P] task ( [L] label [L] label ... ) )`` in front of the text and passes the positions of the
``[L]`` tokens; the model returns one logit per position. The host turns a task's logits into
probabilities with a softmax (single-label) or a sigmoid (multi-label).

The encoder uses DeBERTa's disentangled attention: content-to-content, content-to-position and
position-to-content scores over log-bucketed relative positions. The relative position keys and
queries depend only on the weights, so ``fold_relative_projections`` computes them once. The
content-to-position and position-to-content terms are computed against one key (query) per
relative offset and realigned to ``[L, L]`` with a reshape (the Transformer-XL "skew"), so the
graph has no data-dependent gather. Masks come from ``attention_mask``; padded keys are excluded.

Parameter names mirror the GLiNER2 checkpoint (``encoder.*`` is Hugging Face's
``DebertaV2Model``; ``classifier.*`` the head), so the checkpoint loads without renames.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_models.models.base import read_checkpoint_tensors

ENCODER_PREFIX = "encoder."
CLASSIFIER_PREFIX = "classifier."


@dataclass(frozen=True)
class DebertaV2EncoderConfig:
    """The DeBERTa-v2 settings the encoder supports, read from ``encoder_config``.

    Only the v3 layout is supported: shared attention keys, ``c2p`` and ``p2c`` position terms,
    no absolute position embeddings, no token types, no convolution layer and layer-normalized
    relative embeddings.
    """

    vocab_size: int = 128_011
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    layer_norm_eps: float = 1e-7
    max_position_embeddings: int = 512
    max_relative_positions: int = -1
    position_buckets: int = 256
    pad_token_id: int = 0
    pos_att_type: tuple[str, ...] = ("p2c", "c2p")
    hidden_act: str = "gelu"
    share_att_key: bool = True
    relative_attention: bool = True
    position_biased_input: bool = False
    type_vocab_size: int = 0
    norm_rel_ebd: str = "layer_norm"
    conv_kernel_size: int = 0

    def __post_init__(self) -> None:
        problems = []
        if self.hidden_size % self.num_attention_heads:
            problems.append("hidden_size is not a multiple of num_attention_heads")
        if not (self.share_att_key and self.relative_attention):
            problems.append("share_att_key and relative_attention must be true")
        if sorted(self.pos_att_type) != ["c2p", "p2c"]:
            problems.append(f"pos_att_type {list(self.pos_att_type)} != ['c2p', 'p2c']")
        if self.position_biased_input or self.type_vocab_size:
            problems.append("absolute position or token type embeddings are not supported")
        if self.norm_rel_ebd != "layer_norm":
            problems.append(f"norm_rel_ebd {self.norm_rel_ebd!r} != 'layer_norm'")
        if self.conv_kernel_size:
            problems.append("the convolution layer is not supported")
        if self.hidden_act != "gelu":
            problems.append(f"hidden_act {self.hidden_act!r} != 'gelu'")
        if problems:
            raise ValueError(f"Unsupported DeBERTa-v2 config: {problems}")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def max_relative(self) -> int:
        """The largest relative distance (``max_relative_positions``, else the position limit)."""
        if self.max_relative_positions >= 1:
            return self.max_relative_positions
        return self.max_position_embeddings

    @property
    def attention_span(self) -> int:
        """Relative embeddings per direction: ``position_buckets``, else ``max_relative``."""
        return self.position_buckets if self.position_buckets > 0 else self.max_relative

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> DebertaV2EncoderConfig:
        """Build from an HF ``DebertaV2Config`` dict; unknown keys are ignored.

        ``pos_att_type`` may be a list or a ``"p2c|c2p"`` string.

        Raises:
            ValueError: if the config uses a setting the encoder does not support.
        """
        names = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in config.items() if k in names and v is not None}
        pos = kwargs.get("pos_att_type")
        if isinstance(pos, str):
            kwargs["pos_att_type"] = tuple(p.strip() for p in pos.lower().split("|"))
        elif pos is not None:
            kwargs["pos_att_type"] = tuple(pos)
        if isinstance(kwargs.get("norm_rel_ebd"), str):
            kwargs["norm_rel_ebd"] = kwargs["norm_rel_ebd"].strip().lower()
        return cls(**kwargs)


@dataclass(frozen=True)
class GLiNER2Config:
    """A GLiNER2 checkpoint's ``config.json``: the encoder settings. Only first-token pooling
    checkpoints load, so the pooling is not a setting."""

    encoder: DebertaV2EncoderConfig = field(default_factory=DebertaV2EncoderConfig)

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> GLiNER2Config:
        """Read ``config.json`` (``encoder_config`` block) of a GLiNER2 snapshot.

        Raises:
            ValueError: if the checkpoint is not a GLiNER2 span model with first-token pooling, or
                the encoder is not a supported DeBERTa-v2.
        """
        config = json.loads((Path(model_dir) / "config.json").read_text())
        problems = []
        if config.get("model_type") != "gliner2":
            problems.append(f"model_type {config.get('model_type')!r} != 'gliner2'")
        if config.get("architecture", "span") != "span":
            problems.append(f"architecture {config.get('architecture')!r} != 'span'")
        if config.get("token_pooling", "first") != "first":
            problems.append(f"token_pooling {config.get('token_pooling')!r} != 'first'")
        encoder = config.get("encoder_config") or {}
        if encoder.get("model_type") != "deberta-v2":
            problems.append(f"encoder model_type {encoder.get('model_type')!r} != 'deberta-v2'")
        if problems:
            raise ValueError(f"Unsupported GLiNER2 checkpoint: {problems}")
        return cls(encoder=DebertaV2EncoderConfig.from_dict(encoder))


def log_bucket_position(
    relative: torch.Tensor, bucket_size: int, max_position: int
) -> torch.Tensor:
    """DeBERTa's log-bucketed relative position: exact within ``bucket_size // 2``, log beyond.

    Computed in float32, as the reference implementation does, so the buckets match exactly.
    """
    mid = bucket_size // 2
    relative = relative.to(torch.int64)
    sign = torch.sign(relative)
    near = (relative < mid) & (relative > -mid)
    abs_pos = torch.where(near, torch.full_like(relative, mid - 1), relative.abs())
    scale = torch.log(torch.tensor((max_position - 1) / mid, dtype=torch.float32))
    log_pos = torch.ceil(torch.log(abs_pos / mid) / scale * (mid - 1)) + mid
    return torch.where(abs_pos <= mid, relative.to(log_pos.dtype), log_pos * sign).to(torch.int64)


def relative_index(length: int, config: DebertaV2EncoderConfig, *, flip: bool) -> torch.Tensor:
    """Row of the relative embedding table for each offset ``k`` in ``[0, 2 * length - 1)``.

    Offset ``k`` stands for the relative position ``r = k - (length - 1)`` (``flip=False``) or
    ``r = (length - 1) - k`` (``flip=True``); the row is ``clamp(bucket(r) + span, 0, 2 span - 1)``.
    """
    offsets = torch.arange(2 * length - 1, dtype=torch.int64) - (length - 1)
    relative = -offsets if flip else offsets
    if config.position_buckets > 0:
        relative = log_bucket_position(relative, config.position_buckets, config.max_relative)
    span = config.attention_span
    return torch.clamp(relative + span, 0, 2 * span - 1)


def skew(scores: torch.Tensor) -> torch.Tensor:
    """``[..., L, 2L - 1] -> [..., L, L]`` with ``out[..., i, j] = scores[..., i, j - i + L - 1]``.

    Row ``i`` of the flattened scores starts ``2L - 2`` elements after row ``i - 1`` once the
    first ``L - 1`` elements are dropped, so a slice and two reshapes realign it.
    """
    *lead, length, width = scores.shape
    if width != 2 * length - 1 or length < 2:
        raise ValueError(f"skew needs [..., L, 2L - 1] with L >= 2, got {tuple(scores.shape)}")
    flat = scores.reshape(*lead, length * width)
    flat = flat[..., length - 1 : length - 1 + length * (width - 1)]
    return flat.reshape(*lead, length, width - 1)[..., :length]


class DisentangledSelfAttention(nn.Module):
    """DeBERTa-v2 self-attention with shared keys for the ``c2p`` and ``p2c`` terms."""

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.query_proj = nn.Linear(hidden, hidden)
        self.key_proj = nn.Linear(hidden, hidden)
        self.value_proj = nn.Linear(hidden, hidden)
        # Three score terms, each scaled by 1/sqrt(3 * head_dim).
        self.scale = 1.0 / math.sqrt(self.head_dim * 3)
        self.register_buffer("pos_key", None, persistent=False)
        self.register_buffer("pos_query", None, persistent=False)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., N, hidden] -> [..., heads, N, head_dim]``."""
        *lead, n, _ = x.shape
        x = x.reshape(*lead, n, self.num_heads, self.head_dim)
        return x.transpose(-3, -2)

    def relative_projections(
        self, rel_embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(pos_key, pos_query)`` ``[heads, 2 span, head_dim]``: the shared projections of the
        normalized relative embeddings, folded ones when present."""
        if self.pos_key is not None and self.pos_query is not None:
            return self.pos_key, self.pos_query
        return self._heads(self.key_proj(rel_embeddings)), self._heads(
            self.query_proj(rel_embeddings)
        )

    def forward(
        self,
        hidden: torch.Tensor,
        key_bias: torch.Tensor,
        rel_embeddings: torch.Tensor,
        c2p_index: torch.Tensor,
        p2c_index: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = hidden.shape
        query = self._heads(self.query_proj(hidden))
        key = self._heads(self.key_proj(hidden))
        value = self._heads(self.value_proj(hidden))

        pos_key, pos_query = self.relative_projections(rel_embeddings)
        # c2p[i, j] = q_i . pos_key[bucket(i - j)]; p2c[i, j] = k_j . pos_query[bucket(i - j)].
        c2p = skew(query @ pos_key.index_select(-2, c2p_index).transpose(-1, -2))
        p2c = skew(key @ pos_query.index_select(-2, p2c_index).transpose(-1, -2))
        # Inline attention: the content and position scores are summed and scaled, and the
        # additive key_bias (the dtype's minimum on padded keys, 0 elsewhere) masks the softmax.
        scores = (query @ key.transpose(-1, -2) + c2p + p2c.transpose(-1, -2)) * self.scale
        out = torch.softmax(scores + key_bias, dim=-1) @ value
        return out.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)


class DebertaV2DenseNorm(nn.Module):
    """``LayerNorm(dense(x) + residual)``, the output block of attention and the MLP."""

    def __init__(self, in_features: int, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(in_features, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.dense(x) + residual)


class DebertaV2Attention(nn.Module):
    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.self = DisentangledSelfAttention(config)
        self.output = DebertaV2DenseNorm(config.hidden_size, config)

    def forward(self, hidden: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        return self.output(self.self(hidden, *args), hidden)


class DebertaV2Intermediate(nn.Module):
    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(x))


class DebertaV2Layer(nn.Module):
    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.attention = DebertaV2Attention(config)
        self.intermediate = DebertaV2Intermediate(config)
        self.output = DebertaV2DenseNorm(config.intermediate_size, config)

    def forward(self, hidden: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        attended = self.attention(hidden, *args)
        return self.output(self.intermediate(attended), attended)


class DebertaV2Embeddings(nn.Module):
    """Word embeddings, LayerNorm, then padded positions zeroed."""

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeddings = self.LayerNorm(self.word_embeddings(input_ids))
        return embeddings * attention_mask.unsqueeze(-1).to(embeddings.dtype)


class DebertaV2Stack(nn.Module):
    """The layers plus the shared, layer-normalized relative position embeddings."""

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.layer = nn.ModuleList(DebertaV2Layer(config) for _ in range(config.num_hidden_layers))
        self.rel_embeddings = nn.Embedding(2 * config.attention_span, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)


class DebertaV2Encoder(nn.Module):
    """``(input_ids, attention_mask) -> last_hidden_state`` ``[B, L, hidden]``.

    Inputs are ``[B, L]`` with ``L >= 2``; ``attention_mask`` is 1 for real tokens. Hidden states
    of real tokens do not depend on what padded positions hold.
    """

    def __init__(self, config: DebertaV2EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = DebertaV2Embeddings(config)
        self.encoder = DebertaV2Stack(config)

    def rel_embeddings(self) -> torch.Tensor:
        return self.encoder.LayerNorm(self.encoder.rel_embeddings.weight)

    @torch.no_grad()
    def fold_relative_projections(self) -> None:
        """Store each layer's relative position keys and queries as buffers.

        They depend only on the weights; folding saves two ``[2 span, hidden] x [hidden, hidden]``
        products per layer and call. Call after the weights are loaded and cast.
        """
        rel = self.rel_embeddings()
        for layer in self.encoder.layer:
            attn = layer.attention.self
            attn.pos_key = None
            attn.pos_query = None
            attn.pos_key, attn.pos_query = attn.relative_projections(rel)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch, length = input_ids.shape
        hidden = self.embeddings(input_ids, attention_mask)
        key_bias = (1.0 - attention_mask.to(hidden.dtype)) * torch.finfo(hidden.dtype).min
        key_bias = key_bias.reshape(batch, 1, 1, length)
        rel = self.rel_embeddings()
        c2p_index = relative_index(length, self.config, flip=True).to(input_ids.device)
        p2c_index = relative_index(length, self.config, flip=False).to(input_ids.device)
        for layer in self.encoder.layer:
            hidden = layer(hidden, key_bias, rel, c2p_index, p2c_index)
        return hidden


def classification_head(hidden_size: int) -> nn.Sequential:
    """GLiNER2's classifier: ``Linear(h, 2h) -> ReLU -> Linear(2h, 1)``."""
    return nn.Sequential(
        nn.Linear(hidden_size, 2 * hidden_size), nn.ReLU(), nn.Linear(2 * hidden_size, 1)
    )


class GLiNER2Classifier(nn.Module):
    """``(input_ids, attention_mask, label_positions) -> logits`` ``[B, K]`` float32.

    ``label_positions`` ``[B, K]`` int32 are the positions of the ``[L]`` tokens; unused slots may
    hold any valid position and their logits are ignored. The head runs in float32 on the
    encoder's ``[L]`` hidden states, whatever the encoder's dtype.
    """

    def __init__(self, config: GLiNER2Config) -> None:
        super().__init__()
        self.config = config
        self.encoder = DebertaV2Encoder(config.encoder)
        self.classifier = classification_head(config.encoder.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        label_positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encoder(input_ids, attention_mask)
        batch, slots = label_positions.shape
        index = label_positions.to(torch.int64).reshape(batch, slots, 1)
        labels = hidden.gather(1, index.expand(batch, slots, hidden.shape[-1]))
        return self.classifier(labels.to(torch.float32)).squeeze(-1)


def load_gliner2_classifier(
    model_dir: str | Path, dtype: torch.dtype = torch.float32
) -> GLiNER2Classifier:
    """Build the classifier from a GLiNER2 snapshot dir (``config.json`` + safetensors).

    The encoder is cast to ``dtype`` with its relative projections folded; the head stays float32.
    The checkpoint's span and count heads are not loaded.

    Raises:
        ValueError: on an unsupported config (``GLiNER2Config.from_pretrained``).
        RuntimeError: if the checkpoint lacks a parameter of the model.
    """
    config = GLiNER2Config.from_pretrained(model_dir)
    model = GLiNER2Classifier(config)
    tensors = read_checkpoint_tensors(model_dir, (ENCODER_PREFIX, CLASSIFIER_PREFIX), torch.float32)
    expected = set(model.state_dict())
    missing = sorted(expected - set(tensors))
    if missing:
        raise RuntimeError(f"checkpoint {model_dir} lacks {missing[:5]} ({len(missing)} total)")
    model.load_state_dict({k: v for k, v in tensors.items() if k in expected})
    model.encoder.to(dtype)
    model.encoder.fold_relative_projections()
    return model.eval()


__all__ = [
    "DebertaV2Encoder",
    "DebertaV2EncoderConfig",
    "GLiNER2Classifier",
    "GLiNER2Config",
    "load_gliner2_classifier",
    "log_bucket_position",
    "relative_index",
    "skew",
]
