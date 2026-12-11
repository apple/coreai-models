"""Mac GPU decoder with shape-derived offsets and a populated-prefix KV cache."""

import torch
from torch import nn

from coreai_models.models.paddleocr_vl import apply_selected_mrope
from coreai_models.primitives.macos.cache import KVCache
from coreai_models.primitives.macos.sdpa import SDPA


class MacDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.layers = decoder.layers
        self.norm = decoder.norm
        self.lm_head = decoder.lm_head
        self.sdpa = SDPA(scale=decoder.head_dim**-0.5, is_causal=True)

    @staticmethod
    def _project(projection, normalized, heads, head_dim):
        projected = projection(normalized)
        return projected.reshape(1, projected.shape[1], heads, head_dim).transpose(1, 2)

    def forward(self, transformer_input, rope_cos, rope_sin, position_ids, key_cache, value_cache):
        # The input already contains PaddleOCR's three-axis rotary embeddings.
        # As in Qwen3 for macOS, the position input shape determines the KV offset.
        length = position_ids.shape[1]
        q_len = transformer_input.shape[1]
        offset = length - q_len
        torch._check_is_size(offset)
        cache = KVCache(key_cache, value_cache)
        x = transformer_input
        for layer in self.layers:
            attn = layer.self_attn
            normalized = layer.input_layernorm(x)

            q = self._project(attn.q_proj, normalized, attn.num_attention_heads, attn.head_dim)
            k = self._project(attn.k_proj, normalized, attn.num_key_value_heads, attn.head_dim)
            v = self._project(attn.v_proj, normalized, attn.num_key_value_heads, attn.head_dim)
            q, k = apply_selected_mrope(q, k, rope_cos, rope_sin)
            k, v = cache.update_and_fetch(attn.layer_idx, offset, k, v, length, q_len)
            scores = self.sdpa(q, k, v).transpose(1, 2).reshape(1, q_len, 1, attn.q_dim)
            x = x + attn.o_proj(scores)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.lm_head(self.norm(x)[:, -1:, 0, :])
