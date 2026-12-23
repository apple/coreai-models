# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""PaddleOCR-VL text decoder for the Neural Engine.

The iOS LLM contract of ``BaseForCausalLMForiOS`` (``load_embeddings``,
``gather_embeddings``, ``extend``, ``prompt_opt``), with 1x1 Conv2d projections in the
channels-first layout of ``models/ios/mistral.py``. One difference: M-RoPE needs three
positions per token, which the graph cannot gather from ``position_ids`` (see
``primitives/ios/rope.py``), so ``extend`` takes the selected ``rope_cos``/``rope_sin``
``[1, Q, head_dim]`` in place of ``position_ids``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from typing_extensions import override

from coreai_models._constants import (
    CAUSAL_MASK_INPUT_NAME,
    EMBEDDING_TABLE_INPUT_NAME,
    EXTEND_FUNCTION_NAME,
    IN_STEP_INPUT_NAME,
    POSITION_IDS_INPUT_NAME,
    TRANSFORMER_INPUT_NAME,
)
from coreai_models._hf import resolve_rope_theta
from coreai_models.models.base import BaseForCausalLMForiOS, TraceSpec, read_checkpoint_tensors
from coreai_models.models.paddleocr_vl import TEXT_PREFIXES, mrope_cos_sin
from coreai_models.primitives.ios.cache import KVCacheHandler, causal_mask
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.quantization import dequantize_per_tensor, quantize_per_tensor
from coreai_models.primitives.ios.rms_norm import RMSNorm
from coreai_models.primitives.ios.rope import apply_rope
from coreai_models.primitives.ios.sdpa import SDPA

ROPE_COS_INPUT_NAME = "rope_cos"
ROPE_SIN_INPUT_NAME = "rope_sin"


class Attention(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        dim, bias = config.hidden_size, bool(config.use_bias)
        self.q_proj = nn.Conv2d(dim, self.n_heads * self.head_dim, kernel_size=1, bias=bias)
        self.k_proj = nn.Conv2d(dim, self.n_kv_heads * self.head_dim, kernel_size=1, bias=bias)
        self.v_proj = nn.Conv2d(dim, self.n_kv_heads * self.head_dim, kernel_size=1, bias=bias)
        self.o_proj = nn.Conv2d(self.n_heads * self.head_dim, dim, kernel_size=1, bias=bias)
        self.sdpa = SDPA(head_dim=self.head_dim)

    def _rotate(self, x: torch.Tensor, heads: int, cos, sin) -> torch.Tensor:
        # (B, heads*hd, 1, Q) -> (B, heads, Q, hd), rotate, -> (B, heads*hd, 1, Q)
        batch, _, _, query_len = x.shape
        x = x.transpose(-3, -1).reshape(batch, query_len, heads, self.head_dim).transpose(1, 2)
        x = apply_rope(x, cos, sin)
        return x.transpose(1, 2).reshape(batch, query_len, 1, -1).transpose(-3, -1)

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache: KVCacheHandler):
        query_len = x.shape[1]
        torch._check_is_size(query_len)
        x = x.transpose(-3, -1)  # (B, Q, 1, D) -> (B, D, 1, Q)
        query = self._rotate(self.q_proj(x), self.n_heads, rope_cos, rope_sin)
        key = self._rotate(self.k_proj(x), self.n_kv_heads, rope_cos, rope_sin)
        key, value = cache.update_and_fetch(self.layer_idx, in_step, key, self.v_proj(x), query_len)
        output = self.o_proj(self.sdpa(query, key, value, causal_mask))
        return output.transpose(-3, -1)


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config.hidden_size, config.intermediate_size, bias=bool(config.use_bias))
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache) -> torch.Tensor:
        r = self.self_attn(self.input_layernorm(x), rope_cos, rope_sin, in_step, causal_mask, cache)
        x = x + r
        return x + self.mlp(self.post_attention_layernorm(x))


class PaddleOCRTextModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, in_step, causal_mask, cache)
        return self.norm(x)


class PaddleOCRVLExtend(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.model = PaddleOCRTextModel(config)
        self.emb_zero_point = nn.Parameter(torch.zeros([], dtype=torch.int8), requires_grad=False)
        self.emb_scale = nn.Parameter(torch.ones([], dtype=torch.float16), requires_grad=False)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.kv_cache = KVCacheHandler(config.num_hidden_layers, config.hidden_size)
        self.prefill_mode = False

    def forward(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.IntTensor,
        causal_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        embedding_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        out = self.model(transformer_input, rope_cos, rope_sin, in_step, causal_mask, self.kv_cache)
        if self.prefill_mode:
            return self.kv_cache.k_cache[0, 0, 0, 0, 0] + self.kv_cache.v_cache[0, 0, 0, 0, 0]
        if self.lm_head is not None:
            return self.lm_head(out.transpose(-2, -3))

        batch_size, query_len, _, hidden_dim = out.shape
        if embedding_table.dtype == torch.int8:
            embedding_table = dequantize_per_tensor(
                embedding_table, self.emb_scale, self.emb_zero_point, out.dtype
            )
        embedding_table = embedding_table.reshape(
            embedding_table.shape[1], embedding_table.shape[0], embedding_table.shape[2]
        )
        out = out.transpose(-3, -1).reshape(batch_size, 1, hidden_dim, query_len)
        return (embedding_table @ out).permute(0, 3, 1, 2)


class PaddleOCRVLForCausalLMForiOS(BaseForCausalLMForiOS):
    """The PaddleOCR-VL text decoder in the iOS LLM contract, with M-RoPE inputs."""

    def _init_model(self, config) -> None:
        self.extend = PaddleOCRVLExtend(config)

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        config,
        *,
        max_context_length: int,
        dtype: torch.dtype = torch.float16,
        disable_embedding_quantization: bool = False,
    ) -> PaddleOCRVLForCausalLMForiOS:
        """Build from the checkpoint's text tensors. ``config`` is the ``text_config``.

        Whether the LM head is tied is read from the checkpoint: the released checkpoints
        ship ``lm_head.weight`` and set ``tie_word_embeddings: false``, but Transformers
        parses their flat config into a ``text_config`` with the default ``True``.
        """
        tensors = read_checkpoint_tensors(model_dir, TEXT_PREFIXES, dtype)
        config.tie_word_embeddings = "lm_head.weight" not in tensors
        config.max_position_embeddings = max_context_length
        model = cls(
            config,
            model_device="meta",
            disable_embedding_quantization=disable_embedding_quantization,
        )
        model.to(dtype)
        return model.load_checkpoint(tensors)

    def load_checkpoint(self, tensors: dict[str, torch.Tensor]) -> PaddleOCRVLForCausalLMForiOS:
        """Load checkpoint-named text tensors (see ``TEXT_PREFIXES``)."""
        state = dict(tensors)
        self._mutate_state_dict(state)
        self.load_state_dict(state, strict=True, assign=True)
        return self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.IntTensor,
        causal_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        table = self.load_embeddings.embedding_table
        return self.extend(
            self.gather_embeddings(input_ids, table),
            rope_cos,
            rope_sin,
            in_step,
            causal_mask,
            key_cache,
            value_cache,
            table,
        )

    def _mutate_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        # Linear weights of the attention and MLP projections -> 1x1 Conv2d weights.
        for name in list(state_dict):
            projection = ".self_attn." in name or ".mlp." in name
            if name.startswith("model.layers.") and name.endswith(".weight") and projection:
                state_dict[name] = state_dict[name][:, :, None, None]

        embedding_table = state_dict.pop("model.embed_tokens.weight").unsqueeze(1)
        if self.disable_embedding_quantization:
            scale = torch.tensor(1.0, dtype=torch.float16)
            zero_point = torch.tensor(0, dtype=torch.int8)
        else:
            embedding_table, scale, zero_point = quantize_per_tensor(
                embedding_table, nbits=8, symmetric=True
            )
        state_dict["load_embeddings.embedding_table"] = embedding_table
        for owner in ("gather_embeddings", "extend"):
            prefix = "" if owner == "gather_embeddings" else "emb_"
            state_dict[f"{owner}.{prefix}scale"] = scale
            state_dict[f"{owner}.{prefix}zero_point"] = zero_point

        for name in [n for n in state_dict if n.startswith("model.")]:
            state_dict[f"extend.{name}"] = state_dict.pop(name)
        lm_head = state_dict.pop("lm_head.weight", None)
        if self.extend.lm_head is not None:
            state_dict["extend.lm_head.weight"] = lm_head

    # ------------------------------------------------------------------
    # Export contract: the base contract with rope_cos/rope_sin for position_ids.
    # ------------------------------------------------------------------

    @classmethod
    def _with_rope(cls, entries: dict[str, Any], rope: Any) -> dict[str, Any]:
        replaced = {}
        for name, value in entries.items():
            if name == POSITION_IDS_INPUT_NAME:
                replaced[ROPE_COS_INPUT_NAME] = rope
                replaced[ROPE_SIN_INPUT_NAME] = rope
            else:
                replaced[name] = value
        return replaced

    @classmethod
    @override
    def export_input_names(cls) -> dict[str, tuple[str, ...]]:
        names = super().export_input_names()
        names[EXTEND_FUNCTION_NAME] = (
            TRANSFORMER_INPUT_NAME,
            ROPE_COS_INPUT_NAME,
            ROPE_SIN_INPUT_NAME,
            IN_STEP_INPUT_NAME,
            CAUSAL_MASK_INPUT_NAME,
            EMBEDDING_TABLE_INPUT_NAME,
        )
        return names

    @override
    def build_reference_inputs(
        self, config, target_dtype: torch.dtype, spec: TraceSpec
    ) -> dict[str, dict[str, Any]]:
        inputs = super().build_reference_inputs(config, target_dtype, spec)
        extend = inputs[EXTEND_FUNCTION_NAME]
        query_len = extend[TRANSFORMER_INPUT_NAME].shape[1]
        cos, sin = mrope_cos_sin(
            torch.arange(query_len).unsqueeze(-1).expand(-1, 3),
            head_dim=self._head_dim(config),
            rope_theta=float(resolve_rope_theta(config)),
            mrope_section=config.rope_parameters["mrope_section"],
        )
        extend = self._with_rope(extend, None)
        extend[ROPE_COS_INPUT_NAME], extend[ROPE_SIN_INPUT_NAME] = cos, sin
        inputs[EXTEND_FUNCTION_NAME] = extend
        return inputs

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        shapes = super().build_dynamic_shapes(config, spec)
        extend = shapes[EXTEND_FUNCTION_NAME]
        shapes[EXTEND_FUNCTION_NAME] = self._with_rope(extend, extend[TRANSFORMER_INPUT_NAME])
        return shapes

    @classmethod
    @override
    def export_static_shape_configs(
        cls, config, max_context_length: int
    ) -> dict[str, dict[str, dict[str, tuple[int, ...]]]]:
        configs = super().export_static_shape_configs(config, max_context_length)
        head_dim = cls._head_dim(config)
        for label, shapes in configs[EXTEND_FUNCTION_NAME].items():
            query_len = shapes[TRANSFORMER_INPUT_NAME][1]
            configs[EXTEND_FUNCTION_NAME][label] = cls._with_rope(shapes, (1, query_len, head_dim))
        return configs

    @override
    def eager_forward_args(self, input_ids: torch.Tensor, state) -> tuple[Any, ...]:
        """Text-only eager step: every axis of a text token's M-RoPE position is its index."""
        query_len, device = input_ids.shape[1], input_ids.device
        positions = torch.arange(state.offset, state.offset + query_len)
        cos, sin = mrope_cos_sin(
            positions.unsqueeze(-1).expand(-1, 3),
            head_dim=self._head_dim(self.config),
            rope_theta=float(resolve_rope_theta(self.config)),
            mrope_section=self.config.rope_parameters["mrope_section"],
            dtype=state.tensors[0].dtype,
        )
        in_step = torch.tensor([state.offset], dtype=torch.int32, device=device)
        mask = causal_mask(
            self.config.max_position_embeddings,
            query_len,
            state.offset,
            dtype=state.tensors[0].dtype,
            device=device,
        )
        return (input_ids, cos.to(device), sin.to(device), in_step, mask, *state.tensors)
