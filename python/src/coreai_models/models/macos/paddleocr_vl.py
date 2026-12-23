# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""PaddleOCR-VL text decoder for the macOS GPU.

Takes ``inputs_embeds`` like the other macOS VLM decoders (``qwen3_vl.py``), with the
selected M-RoPE cos/sin as inputs (see ``models/paddleocr_vl.py``). The KV write offset
comes from the shapes: ``position_ids`` covers the cached prefix plus the query.
"""

from __future__ import annotations

import torch
from torch import nn

from coreai_models.primitives.macos.cache import KVCache
from coreai_models.primitives.macos.mlp import MLP
from coreai_models.primitives.macos.rms_norm import RMSNorm
from coreai_models.primitives.macos.sdpa import SDPA


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Attention(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        dim, bias = config.hidden_size, bool(config.use_bias)
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=bias)
        self.sdpa = SDPA(scale=self.head_dim**-0.5, is_causal=True)

    def _heads(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        return x.reshape(1, x.shape[1], heads, self.head_dim).transpose(1, 2)

    def forward(self, x, cos, sin, cache: KVCache, offset, length) -> torch.Tensor:
        query_len = x.shape[1]
        q = self._heads(self.q_proj(x), self.n_heads)
        k = self._heads(self.k_proj(x), self.n_kv_heads)
        v = self._heads(self.v_proj(x), self.n_kv_heads)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        k, v = cache.update_and_fetch(self.layer_idx, offset, k, v, length, query_len)
        out = self.sdpa(q, k, v).transpose(1, 2).reshape(1, query_len, -1)
        return self.o_proj(out)


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config.hidden_size, config.intermediate_size, bias=bool(config.use_bias))
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, cos, sin, cache: KVCache, offset, length) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, offset, length)
        return x + self.mlp(self.post_attention_layernorm(x))


class PaddleOCRTextModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class PaddleOCRVLDecoderForMacOS(nn.Module):
    """``(inputs_embeds [1, Q, D], rope_cos/rope_sin [1, Q, head_dim], position_ids [1, L],
    k_cache, v_cache) -> logits [1, 1, vocab]`` for the last query row."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.model = PaddleOCRTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, inputs_embeds, rope_cos, rope_sin, position_ids, k_cache, v_cache):
        length = position_ids.shape[1]
        offset = length - inputs_embeds.shape[1]
        torch._check_is_size(offset)
        cache = KVCache(k_cache, v_cache)
        cos, sin = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
        x = inputs_embeds
        for layer in self.model.layers:
            x = layer(x, cos, sin, cache, offset, length)
        return self.lm_head(self.model.norm(x)[:, -1:])

    def load_checkpoint(self, tensors: dict[str, torch.Tensor]) -> PaddleOCRVLDecoderForMacOS:
        """Load the text tensors read with ``TEXT_PREFIXES`` (checkpoint names)."""
        state = {k: v for k, v in tensors.items() if k.startswith(("model.layers.", "model.norm."))}
        # The released checkpoints ship an untied LM head; see the iOS model's from_checkpoint.
        state["lm_head.weight"] = tensors.get(
            "lm_head.weight", tensors["model.embed_tokens.weight"]
        )
        self.load_state_dict(state, strict=True)
        return self
