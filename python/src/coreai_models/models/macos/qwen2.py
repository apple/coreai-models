# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import torch
import torch.nn as nn
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config,
)
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM as HFQwen2ForCausalLM,
)
from typing_extensions import Self, override

from coreai_models._hf import is_default_rope_scaling, resolve_rope_theta
from coreai_models.models.base import BaseForCausalLM
from coreai_models.primitives.macos.cache import KVCache
from coreai_models.primitives.macos.mlp import MLP
from coreai_models.primitives.macos.rms_norm import RMSNorm
from coreai_models.primitives.macos.rope import initialize_rope
from coreai_models.primitives.macos.sdpa import SDPA

USE_FUSED_KV = True


class Attention(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads
        self.head_dim = head_dim = getattr(config, "head_dim", dim // n_heads)
        self.attention_bias = getattr(config, "attention_bias", True)

        self.qkv_proj = nn.Linear(
            dim,
            n_heads * head_dim + n_kv_heads * head_dim + n_kv_heads * head_dim,
            bias=self.attention_bias,
        )
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.sdpa = SDPA(is_causal=True)
        assert is_default_rope_scaling(config), f"unsupported rope_scaling: {config.rope_scaling}"
        self.rope = initialize_rope(base=resolve_rope_theta(config))

        no_rope_layers = getattr(config, "no_rope_layers", None)
        no_rope_interval = getattr(config, "no_rope_layer_interval", None)
        if no_rope_layers is not None and layer_idx < len(no_rope_layers):
            self.use_rope = bool(no_rope_layers[layer_idx])
        elif no_rope_interval is not None and no_rope_interval > 0:
            self.use_rope = (layer_idx + 1) % no_rope_interval != 0
        else:
            self.use_rope = True

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        batch_size, query_len, _ = x.shape
        n_heads, n_kv_heads = self.n_heads, self.n_kv_heads

        qkv = (
            self.qkv_proj(x)
            .reshape(batch_size, query_len, n_heads + 2 * n_kv_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )

        if USE_FUSED_KV:
            query_key = qkv.narrow(1, 0, n_heads + n_kv_heads)
        else:
            query = qkv.narrow(1, 0, n_heads)
            key = qkv.narrow(1, n_heads, n_kv_heads)

        value = qkv.narrow(1, n_heads + n_kv_heads, n_kv_heads)

        seq_len = position_ids.shape[-1]
        torch._check_is_size(query_len)
        torch._check_is_size(seq_len)
        offset = seq_len - query_len
        torch._check_is_size(offset)
        rope_positions = position_ids.narrow(-1, offset, query_len)

        if USE_FUSED_KV:
            if self.use_rope:
                query_key = self.rope(query_key, position_ids=rope_positions)
            query = query_key.narrow(1, 0, n_heads)
            key = query_key.narrow(1, n_heads, n_kv_heads)
        else:
            if self.use_rope:
                query = self.rope(query, position_ids=rope_positions)
                key = self.rope(key, position_ids=rope_positions)

        if cache is not None:
            key, value = cache.update_and_fetch(
                self.layer_idx, offset, key, value, seq_len=seq_len, query_len=query_len
            )

        output = (
            self.sdpa(query, key, value)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, query_len, self.n_heads * self.head_dim)
        )
        return self.o_proj(output)


class TransformerBlock(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.self_attn = Attention(config, layer_idx=layer_idx)
        self.mlp = MLP(hidden_size, config.intermediate_size)

        self.input_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        r = self.self_attn(self.input_layernorm(x), position_ids, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        return h + r


class Qwen2Model(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, position_ids, cache)
        return self.norm(h)


def fuse_qkv_proj(state_dict: dict[str, torch.Tensor], expects_bias: bool) -> None:
    """Fuse each layer's ``q_proj``, ``k_proj`` and ``v_proj`` into ``qkv_proj``, in place.

    Keys must be in ``model.layers.N.self_attn.*`` form. With ``expects_bias`` false, any
    projection biases are dropped.
    """
    max_layer = -1
    for k in state_dict:
        name_split = k.split(".")
        if len(name_split) != 6:
            continue
        if not k.startswith("model.layers."):
            continue
        max_layer = max(max_layer, int(name_split[2]))

    if max_layer < 0:
        err = "invalid state_dict"
        raise ValueError(err)

    for i in range(max_layer + 1):
        combined_weight = []
        combined_bias = []
        has_weights = True
        has_bias = True
        for proj in ["q_proj", "k_proj", "v_proj"]:
            weight_key = f"model.layers.{i}.self_attn.{proj}.weight"
            bias_key = f"model.layers.{i}.self_attn.{proj}.bias"
            if weight_key not in state_dict:
                has_weights = False
                continue
            combined_weight.append(state_dict[weight_key])
            del state_dict[weight_key]
            if bias_key in state_dict:
                if expects_bias:
                    combined_bias.append(state_dict[bias_key])
                del state_dict[bias_key]
            else:
                has_bias = False
        if has_weights and combined_weight:
            state_dict[f"model.layers.{i}.self_attn.qkv_proj.weight"] = torch.concat(
                combined_weight, axis=0
            )
            if expects_bias and has_bias and combined_bias:
                state_dict[f"model.layers.{i}.self_attn.qkv_proj.bias"] = torch.concat(
                    combined_bias, axis=0
                )


class Qwen2ForCausalLM(BaseForCausalLM):
    _HF_MODEL_CLASS = HFQwen2ForCausalLM

    # Emit a second, prefill-only ``prefill`` entrypoint beside ``main``.
    exports_prefill_graph = True

    @override
    def _init_model(self, config: Qwen2Config) -> None:
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor | tuple:
        cache = KVCache(k_cache, v_cache)
        out = self.model(input_ids, position_ids, cache)
        if self.prefill_mode:
            # A bare `return` causes torch export to trace a leaf node with value
            # `None` rather than having no leaf nodes whatsoever. Remedied with
            # empty tuple.
            return ()
        return self.lm_head(out)

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        fuse_qkv_proj(state_dict, expects_bias=getattr(self.config, "attention_bias", True))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        super().load_state_dict(state_dict, strict=strict, assign=assign)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
