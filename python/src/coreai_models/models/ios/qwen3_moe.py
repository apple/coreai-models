# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Qwen3-MoE for iOS with the routed experts streamed in as program inputs.

The program holds every weight except the routed experts, which an app keeps in a host cache
backed by an expert sidecar file (``write_expert_sidecar``). Each token runs as one call per
layer, and the host routes between calls:

* ``moe_block_0`` takes the token embeddings and runs layer 0's attention.
* ``moe_block_<L>`` (``1 <= L < num_layers``) first adds layer ``L - 1``'s feed-forward output,
  then runs layer ``L``'s attention. When layer ``L - 1`` is a mixture-of-experts layer, its
  ``top_k`` selected experts and their route weights are inputs; a dense layer's MLP is baked in.
* ``moe_head`` adds the last layer's feed-forward output, then the final norm and the LM head.

Every block returns ``hidden_out`` (the residual stream after attention) and ``expert_in`` (its
post-attention norm, the input of the layer's feed-forward network and router). The host computes
the router logits from ``expert_in`` in float32, picks the experts with
``coreai_models.primitives.moe_routing.route``, and passes them to the next call. All blocks bind
the same ``key_cache`` / ``value_cache`` states (the layout of the dense iOS export, every layer);
block ``L`` reads and writes only layer ``L``, rewriting its whole row with the new position
blended in (``SinglePositionKVCacheHandler``), so any position works on the Neural Engine.

Expert weights are passed in one of these formats (``ExpertFormat``):

* ``INT4_AFFINE``: 4-bit codes, one per int8 element, with a float16 scale and bias per group of
  ``group_size`` input elements, ``w = q * scale + bias`` (the MLX affine layout). The program
  dequantizes them in float16.
* ``INT4_AFFINE_CENTERED``: the same with the codes centered on the host (``q - 8``); the program
  multiplies the codes without dequantizing them (``codes_affine_matmul``), the fastest form on
  the Neural Engine.
* ``INT4_AFFINE_PACKED``: two codes per byte, as the sidecar stores them (GPU programs).
* ``FLOAT16``: the dequantized float16 weights.

``forward`` runs the same functions eagerly with host routing over an ``ExpertSidecar``, so it is
the PyTorch reference for an exported program over the same weights.

The blocks are built for the Neural Engine. ``set_compute_target(ComputeTarget.GPU)`` switches
them to a form that a GPU program runs with fewer ops per call: all attention heads in batched
matmuls (``BatchedSDPA``) and the RoPE rows selected by a one-hot matmul instead of a gather
(which a GPU program runs on the CPU); the export then also drops the KV cache's Neural Engine
layout. Inputs, outputs and math are the same.
"""

import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeForCausalLM as HFQwen3MoeForCausalLM,
)
from typing_extensions import Self, override

from coreai_models._hf import is_default_rope_scaling, resolve_rope_theta
from coreai_models.models.base import BaseForCausalLMForiOS, write_safetensors_streaming
from coreai_models.models.ios.qwen3 import Attention
from coreai_models.primitives.ios.cache import SinglePositionKVCacheHandler
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.moe import (
    CENTERED_CODE_OFFSET,
    SelectedExpertsSwiGLU,
    dequantize_affine_groups,
    pack_nibbles,
    quantize_affine_groups,
    unpack_nibbles,
)
from coreai_models.primitives.ios.quantization import (
    BlockedPalettizedLinear,
    PalettizedConv1x1,
    dequantize_per_tensor,
    quantize_per_tensor,
)
from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
from coreai_models.primitives.ios.rope import RoPECache
from coreai_models.primitives.ios.sdpa import SDPA, BatchedSDPA
from coreai_models.primitives.moe_routing import RouterConfig, route

MOE_HEAD_FUNCTION_NAME = "moe_head"
HIDDEN_INPUT_NAME = "hidden"
EXPERT_IN_INPUT_NAME = "expert_in"
ROUTE_WEIGHTS_INPUT_NAME = "route_weights"
HIDDEN_OUTPUT_NAME = "hidden_out"
EXPERT_IN_OUTPUT_NAME = "expert_in_out"
LOGITS_OUTPUT_NAME = "logits"

#: Expert projections, in the order of the expert inputs and the sidecar parts.
EXPERT_PROJECTIONS = ("gate", "up", "down")

SIDECAR_WEIGHTS_FILE = "experts.safetensors"
SIDECAR_CONFIG_FILE = "experts.json"


def moe_block_function_name(index: int) -> str:
    """Name of the block function that runs layer ``index``'s attention."""
    return f"moe_block_{index}"


class ComputeTarget(str, Enum):
    """The compute unit a streaming program is built for."""

    NEURAL_ENGINE = "neural_engine"
    GPU = "gpu"


class ExpertFormat(str, Enum):
    """How a block takes its selected experts' weights."""

    #: 4-bit codes (one per int8 element) + float16 scale and bias per group.
    INT4_AFFINE = "int4_affine"
    #: As ``INT4_AFFINE`` with two codes per uint8 element, low nibble first (the sidecar's
    #: bytes), multiplied without unpacking them into input order (``packed_affine_matmul``).
    #: Half the input bytes, so a host cache holds twice the experts and a call copies half as
    #: much; built for GPU programs (``ComputeTarget.GPU``).
    INT4_AFFINE_PACKED = "int4_affine_packed"
    #: As ``INT4_AFFINE`` with each code centered, ``q - 8`` (``-8..7``, one per int8 element),
    #: multiplied without forming the dequantized weights (``codes_affine_matmul``), which takes
    #: less time than an ``INT4_AFFINE`` expert block on the Neural Engine.
    #: The host writes the centered codes (offset-8 decoding of the sidecar's nibbles); scales
    #: and biases are the sidecar's.
    INT4_AFFINE_CENTERED = "int4_affine_centered"
    #: Dequantized float16 weights.
    FLOAT16 = "float16"


def expert_input_names(expert_format: ExpertFormat) -> tuple[str, ...]:
    """Graph input names of a block's expert weights, in ``forward``'s ``experts`` order."""
    if expert_format is ExpertFormat.FLOAT16:
        return tuple(f"expert_{p}_w" for p in EXPERT_PROJECTIONS)
    return tuple(f"expert_{p}_{kind}" for kind in ("q", "s", "b") for p in EXPERT_PROJECTIONS)


def moe_layer_indices(config: Qwen3MoeConfig) -> list[int]:
    """Indices of the layers whose feed-forward network is a sparse MoE block (as in HF)."""
    mlp_only = set(getattr(config, "mlp_only_layers", None) or [])
    step = getattr(config, "decoder_sparse_step", 1)
    return [
        i
        for i in range(config.num_hidden_layers)
        if i not in mlp_only and config.num_experts > 0 and (i + 1) % step == 0
    ]


def _norm(dim: int, eps: float) -> MaxAbsRMSNorm:
    """RMSNorm that does not overflow float16 and keeps ``eps`` exact.

    Large MoE models carry residual activations far above 256 (over 1000 on the first token of
    Qwen3-30B-A3B), where a float16 ``x * x`` overflows and a plain RMSNorm returns zeros. Their
    token embeddings are small (an RMS near 0.01 on Qwen3-30B-A3B), so ``eps`` matters there; with
    ``scaled_eps`` every float16 constant folded from it stays a normal value, since some backends
    do not honor float16 subnormals.
    """
    return MaxAbsRMSNorm(dim, eps=eps, axis=-1, floor="add", scaled_eps=True)


class StreamingBlock(nn.Module):
    """One block function: layer ``index - 1``'s feed-forward tail, then layer ``index``'s
    attention.

    ``index == num_hidden_layers`` is the head: the last feed-forward tail, the final norm and the
    LM head.
    """

    def __init__(self: Self, config: Qwen3MoeConfig, index: int) -> None:
        super().__init__()
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size
        self.index = index
        self.is_head = index == num_layers
        self.hidden_size = hidden_size
        self.expert_format = ExpertFormat.INT4_AFFINE
        #: Undoes ``rescale_attention_inputs`` (a power of two, so exact in float16).
        self.attention_output_scale = 1.0
        #: Select the RoPE rows with the KV write one-hot instead of gathering them; see
        #: ``Qwen3MoeStreamingForCausalLMForiOS.set_compute_target``.
        self.rope_from_mask = False

        moe_layers = set(moe_layer_indices(config))
        if index == 0:
            self.prev_kind = "none"
        elif index - 1 in moe_layers:
            self.prev_kind = "moe"
            self.experts = SelectedExpertsSwiGLU(hidden_size, config.num_experts_per_tok)
        else:
            self.prev_kind = "dense"
            self.mlp = MLP(dim=hidden_size, hidden_dim=config.intermediate_size)

        if self.is_head:
            self.norm = _norm(hidden_size, config.rms_norm_eps)
            self.tied = bool(config.tie_word_embeddings)
            if self.tied:
                self.emb_zero_point = nn.Parameter(
                    torch.zeros([], dtype=torch.int8), requires_grad=False
                )
                self.emb_scale = nn.Parameter(
                    torch.ones([], dtype=torch.float16), requires_grad=False
                )
            else:
                self.lm_head = nn.Linear(hidden_size, config.vocab_size, bias=False)
        else:
            self.input_layernorm = _norm(hidden_size, config.rms_norm_eps)
            self.self_attn = Attention(config, layer_idx=index)
            head_dim = self.self_attn.head_dim
            self.self_attn.q_norm = _norm(head_dim, config.rms_norm_eps)
            self.self_attn.k_norm = _norm(head_dim, config.rms_norm_eps)
            self.post_attention_layernorm = _norm(hidden_size, config.rms_norm_eps)
            self.kv_cache = SinglePositionKVCacheHandler(num_layers, hidden_size)
            assert is_default_rope_scaling(config), (
                f"unsupported rope_scaling: {config.rope_scaling}"
            )
            self.rope = RoPECache(
                head_dim, config.max_position_embeddings, resolve_rope_theta(config)
            )

    def _expert_weights(
        self: Self, experts: tuple[torch.Tensor, ...], dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        if self.expert_format is ExpertFormat.FLOAT16:
            return tuple(e.to(dtype) for e in experts)
        q, s, b = experts[0:3], experts[3:6], experts[6:9]
        return tuple(dequantize_affine_groups(q[i], s[i], b[i], dtype) for i in range(3))

    def forward(
        self: Self,
        hidden: torch.Tensor,
        expert_in: torch.Tensor | None = None,
        experts: tuple[torch.Tensor, ...] = (),
        route_weights: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        in_step: torch.Tensor | None = None,
        causal_mask: torch.Tensor | None = None,
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
        embedding_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Run the block on one token.

        Args:
            hidden: ``(1, 1, 1, hidden_size)`` residual stream (block 0: the token embeddings).
            expert_in: The previous block's ``expert_in`` (not for block 0).
            experts: The previous layer's selected experts (MoE layers only), named by
                ``expert_input_names``: ``[top_k, intermediate, hidden]`` gate and up,
                ``[top_k, hidden, intermediate]`` down, and for ``INT4_AFFINE`` their scales and
                biases with the last dim divided by the group size.
            route_weights: ``(1, top_k)`` weights of those experts (MoE layers only).
            position_ids, in_step, causal_mask, key_cache, value_cache: As in the dense iOS
                export, for one query position (attention blocks only).
            embedding_table: The tied embedding table (head of a tied model only).

        Returns:
            ``(hidden_out, expert_in)`` for an attention block, the logits ``(1, 1, vocab)`` for
            the head.
        """
        if self.prev_kind == "moe" and self.expert_format is ExpertFormat.INT4_AFFINE_PACKED:
            q, sc, b = experts[0:3], experts[3:6], experts[6:9]
            hidden = hidden + self.experts.forward_packed_affine(expert_in, q, sc, b, route_weights)
        elif self.prev_kind == "moe" and self.expert_format is ExpertFormat.INT4_AFFINE_CENTERED:
            q, sc, b = experts[0:3], experts[3:6], experts[6:9]
            hidden = hidden + self.experts.forward_codes_affine(expert_in, q, sc, b, route_weights)
        elif self.prev_kind == "moe":
            gate, up, down = self._expert_weights(experts, hidden.dtype)
            hidden = hidden + self.experts(expert_in, gate, up, down, route_weights)
        elif self.prev_kind == "dense":
            hidden = hidden + self.mlp(expert_in)

        if self.is_head:
            return self._head(hidden, embedding_table)

        self.kv_cache.register_kv_cache(key_cache, value_cache)
        self.kv_cache.set_write_position(causal_mask)
        if self.rope_from_mask:
            rope_cos, rope_sin = self._rope_rows(self.kv_cache.write_onehot)
        else:
            rope_cos, rope_sin = self.rope.gather_cos_sin(position_ids)
        r = self.self_attn(
            self.input_layernorm(hidden), rope_cos, rope_sin, in_step, causal_mask, self.kv_cache
        )
        if self.attention_output_scale != 1.0:
            r = r * self.attention_output_scale
        hidden_out = hidden + r
        return hidden_out, self.post_attention_layernorm(hidden_out)

    def _rope_rows(self: Self, onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The cos/sin rows of the position that ``onehot`` ``(1, 1, 1, max_seq)`` selects, as
        ``gather_cos_sin`` returns them; exact, as the one-hot holds only 0 and 1.
        """
        keys = onehot.shape[-1]
        row = onehot.reshape(1, 1, keys)
        cos, sin = self.rope.cos_cached[:keys], self.rope.sin_cached[:keys]
        return row.to(cos.dtype) @ cos, row.to(sin.dtype) @ sin

    def _head(
        self: Self, hidden: torch.Tensor, embedding_table: torch.Tensor | None
    ) -> torch.Tensor:
        out = self.norm(hidden)  # (1, 1, 1, D)
        if not self.tied:
            return self.lm_head(out).reshape(1, 1, -1)
        if embedding_table.dtype == torch.int8:
            embedding_table = dequantize_per_tensor(
                embedding_table, self.emb_scale, self.emb_zero_point, out.dtype
            )
        # (V, 1, D) -> (1, V, D) @ (1, D, 1) -> (1, V, 1)
        table = embedding_table.reshape(1, embedding_table.shape[0], embedding_table.shape[2])
        logits = table @ out.reshape(1, self.hidden_size, 1)
        return logits.reshape(1, 1, -1)


class Qwen3MoeStreamingForCausalLMForiOS(BaseForCausalLMForiOS):
    """Qwen3-MoE as streaming block functions; see the module docstring.

    Loading from Hugging Face moves the routed experts and routers out of the module into
    :attr:`routed_experts` (float weights, for ``write_expert_sidecar``). ``forward`` needs an
    expert source attached with :meth:`attach_experts`.
    """

    _HF_MODEL_CLASS = HFQwen3MoeForCausalLM
    supports_graph_quantization = False

    def _init_model(self: Self, config: Qwen3MoeConfig) -> None:
        # HF Qwen3MoeConfig keeps sliding_window only when use_sliding_window is set, and then
        # applies it to every layer. The blocks attend over the whole context, so a window
        # narrower than the context is refused (same predicate as the macOS Qwen3-MoE model).
        window = getattr(config, "sliding_window", None)
        if window and window < config.max_position_embeddings:
            msg = f"unsupported sliding_window: {window} < {config.max_position_embeddings}"
            raise ValueError(msg)
        self.blocks = nn.ModuleList(
            [StreamingBlock(config, i) for i in range(config.num_hidden_layers + 1)]
        )
        self.moe_layers = moe_layer_indices(config)
        #: ``{layer: {"gate", "up", "down", "router"}}`` float weights taken from the checkpoint.
        self.routed_experts: dict[int, dict[str, torch.Tensor]] = {}
        self.expert_source: ExpertSidecar | None = None
        self._compute_target = ComputeTarget.NEURAL_ENGINE

    @property
    def head(self: Self) -> StreamingBlock:
        return self.blocks[-1]

    def set_expert_format(self: Self, expert_format: ExpertFormat) -> None:
        """Choose how the blocks take expert weights (affects ``forward`` and export)."""
        for block in self.blocks:
            block.expert_format = expert_format

    @property
    def expert_format(self: Self) -> ExpertFormat:
        return self.blocks[0].expert_format

    def set_compute_target(self: Self, target: ComputeTarget) -> None:
        """Build the blocks for ``target`` (the Neural Engine by default).

        For the GPU: every head in two batched matmuls (``BatchedSDPA``) instead of one matmul
        pair per head, and the RoPE rows selected by a one-hot matmul from the causal mask instead
        of a gather. A GPU program encodes each op on the CPU on every call and runs a gather on the
        CPU, so at one query position those, not the arithmetic, set the cost of a call. The
        Neural Engine form is the one the Neural Engine compiler places whole.
        """
        target = ComputeTarget(target)
        for block in self.blocks:
            if block.is_head:
                continue
            attn = block.self_attn
            sdpa = (
                BatchedSDPA(attn.head_dim)
                if target is ComputeTarget.GPU
                else SDPA(head_dim=attn.head_dim)
            )
            # In the model's dtype: a float32 scale on a float16 model adds casts that the
            # Neural Engine compiler rejects, and the program then runs on the GPU.
            attn.sdpa = sdpa.to(attn.sdpa._scale_factor.dtype)
            block.rope_from_mask = target is ComputeTarget.GPU
        self._compute_target = target

    @property
    def compute_target(self: Self) -> ComputeTarget:
        return self._compute_target

    def palettize_dense(self: Self, nbits: int = 4) -> None:
        """Replace the attention projections and the LM head with per-row ``nbits`` LUT weights.

        The program's constant weights then take ``nbits / 16`` of their float16 size; large
        models need this for every block to fit on the Neural Engine. ``forward`` uses the
        palettized weights too, so it stays the reference of the exported program.
        """
        for block in self.blocks:
            if block.is_head:
                if not block.tied:
                    block.lm_head = BlockedPalettizedLinear.from_weight(
                        block.lm_head.weight.data, nbits
                    )
                continue
            attn = block.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                conv = getattr(attn, name)
                if conv.bias is not None:
                    raise ValueError("palettize_dense supports bias-free projections only")
                setattr(attn, name, PalettizedConv1x1.from_weight(conv.weight.data, nbits))

    def rescale_attention_inputs(self: Self, target: float = 32.0, max_shift: int = 10) -> None:
        """Scale each attention input up by a power of two, and its output back down.

        Some checkpoints carry tiny ``input_layernorm`` weights (Qwen3-30B-A3B: a median of 0.001
        in layer 0), so the attention projections multiply values in the float16 subnormal range,
        which the Neural Engine flushes to zero. This multiplies each norm weight by
        ``2**s``, with ``s`` the largest shift that keeps its largest weight below ``target``,
        scales the q/k norms' epsilon by ``4**s`` (they normalize the scaled q and k, so the
        result is unchanged), and multiplies the attention output by ``2**-s``. The model's
        function is unchanged up to float16 rounding.
        """
        with torch.no_grad():
            for block in self.blocks:
                if block.is_head:
                    continue
                weight = block.input_layernorm.weight
                peak = float(weight.abs().max())
                if peak <= 0:
                    continue
                shift = max(0, min(max_shift, int(math.floor(math.log2(target / peak)))))
                if shift == 0:
                    continue
                factor = float(2**shift)
                weight.mul_(factor)
                for norm in (block.self_attn.q_norm, block.self_attn.k_norm):
                    norm.set_eps(norm.eps * factor * factor)
                block.attention_output_scale = 1.0 / factor

    def attach_experts(self: Self, source: "ExpertSidecar") -> None:
        self.expert_source = source

    @override
    def set_prefill_mode(self: Self, prefill_mode: bool) -> None:
        if prefill_mode:
            raise NotImplementedError("the streaming MoE export is decode-only")

    def router_config(self: Self) -> RouterConfig:
        return RouterConfig(
            num_experts=self.config.num_experts,
            top_k=self.config.num_experts_per_tok,
            scoring="softmax",
            normalize_top_k=bool(self.config.norm_topk_prob),
        )

    def forward(
        self: Self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        in_step: torch.IntTensor,
        causal_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Logits ``(1, 1, vocab)`` for one token, with host routing between the blocks."""
        if input_ids.shape[-1] != 1:
            raise ValueError("the streaming blocks run one token per call")
        if self.expert_source is None:
            raise ValueError("attach an expert source first (attach_experts)")
        hidden = self.gather_embeddings(input_ids, self.load_embeddings.embedding_table)
        attention = (position_ids, in_step, causal_mask, key_cache, value_cache)
        hidden, expert_in = self.blocks[0](hidden, None, (), None, *attention)
        for index in range(1, len(self.blocks)):
            block = self.blocks[index]
            experts, weights = (), None
            if block.prev_kind == "moe":
                experts, weights = self.expert_source.select(
                    index - 1, expert_in, self.router_config(), self.expert_format
                )
                experts = tuple(t.to(hidden.device) for t in experts)
                weights = weights.to(hidden.dtype)
            if block.is_head:
                return block(
                    hidden,
                    expert_in,
                    experts,
                    weights,
                    embedding_table=self.load_embeddings.embedding_table,
                )
            hidden, expert_in = block(hidden, expert_in, experts, weights, *attention)
        raise AssertionError("unreachable")

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        num_layers = self.config.num_hidden_layers
        moe_layers = set(self.moe_layers)
        renamed: dict[str, torch.Tensor] = {}
        for i in range(num_layers):
            src = f"model.layers.{i}"
            attn = f"blocks.{i}"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                weight = state_dict.pop(f"{src}.self_attn.{proj}.weight")
                renamed[f"{attn}.self_attn.{proj}.weight"] = weight[:, :, None, None]
                bias = state_dict.pop(f"{src}.self_attn.{proj}.bias", None)
                if bias is not None and getattr(self.config, "attention_bias", False):
                    renamed[f"{attn}.self_attn.{proj}.bias"] = bias
            for norm in ("q_norm", "k_norm"):
                renamed[f"{attn}.self_attn.{norm}.weight"] = state_dict.pop(
                    f"{src}.self_attn.{norm}.weight"
                )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                renamed[f"{attn}.{norm}.weight"] = state_dict.pop(f"{src}.{norm}.weight")

            # The feed-forward network of layer i runs at the start of block i + 1.
            tail = f"blocks.{i + 1}"
            if i in moe_layers:
                experts = _pop_hf_experts(state_dict, f"{src}.mlp")
                if experts is not None:
                    self.routed_experts[i] = experts
            else:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    weight = state_dict.pop(f"{src}.mlp.{proj}.weight")
                    renamed[f"{tail}.mlp.{proj}.weight"] = weight[:, :, None, None]

        renamed[f"blocks.{num_layers}.norm.weight"] = state_dict.pop("model.norm.weight")

        embedding_table = state_dict.pop("model.embed_tokens.weight").unsqueeze(1)
        if not self.disable_embedding_quantization:
            embedding_table, scale, zero_point = quantize_per_tensor(
                embedding_table, nbits=8, symmetric=True
            )
        else:
            scale = torch.tensor(1.0, dtype=embedding_table.dtype)
            zero_point = torch.tensor(0, dtype=torch.int8)
        renamed["load_embeddings.embedding_table"] = embedding_table
        renamed["gather_embeddings.scale"] = scale
        renamed["gather_embeddings.zero_point"] = zero_point
        lm_head = state_dict.pop("lm_head.weight", None)
        if self.config.tie_word_embeddings:
            renamed[f"blocks.{num_layers}.emb_scale"] = scale
            renamed[f"blocks.{num_layers}.emb_zero_point"] = zero_point
        else:
            renamed[f"blocks.{num_layers}.lm_head.weight"] = lm_head

        leftover = [k for k in state_dict if not k.startswith("model.rotary_emb")]
        if leftover:
            raise ValueError(f"unexpected checkpoint tensors: {leftover[:8]}")
        state_dict.clear()
        state_dict.update(renamed)


def _pop_hf_experts(
    state_dict: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor] | None:
    """Take one MoE layer's experts and router out of an HF state dict.

    Returns ``{"gate", "up": [E, F, D], "down": [E, D, F], "router": [E, D]}``, or ``None`` when
    the state dict carries no experts for the layer (they are supplied as a sidecar instead).
    Handles the fused layout of transformers >= 5 and the per-expert layout of older checkpoints.
    """
    router = state_dict.pop(f"{prefix}.gate.weight", None)
    if router is None:
        return None
    fused = state_dict.pop(f"{prefix}.experts.gate_up_proj", None)
    if fused is not None:
        gate, up = fused.chunk(2, dim=1)
        down = state_dict.pop(f"{prefix}.experts.down_proj")
    else:
        parts: dict[str, list[torch.Tensor]] = {"gate": [], "up": [], "down": []}
        e = 0
        while f"{prefix}.experts.{e}.gate_proj.weight" in state_dict:
            for name in parts:
                parts[name].append(state_dict.pop(f"{prefix}.experts.{e}.{name}_proj.weight"))
            e += 1
        gate, up, down = (torch.stack(parts[n]) for n in ("gate", "up", "down"))
    return {"gate": gate, "up": up, "down": down, "router": router}


# ---------------------------------------------------------------------------------------------
# Expert sidecar
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorRef:
    """Where one sidecar tensor's bytes are.

    Expert ``e``'s record is ``nbytes`` bytes at ``offset + e * expert_stride`` in ``file``
    (relative to the sidecar's directory). ``shape`` is the whole tensor's, expert first, and
    ``dtype`` a NumPy dtype name. Records may be strided, so a sidecar can point into a
    checkpoint that interleaves an expert's parts instead of copying them.
    """

    file: str
    offset: int
    expert_stride: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str

    def to_json(self) -> dict[str, Any]:
        return {**self.__dict__, "shape": list(self.shape)}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "TensorRef":
        return cls(**{**data, "shape": tuple(data["shape"])})


@dataclass(frozen=True)
class SidecarConfig:
    """Contents of ``experts.json``."""

    num_layers: int
    num_experts: int
    top_k: int
    norm_topk_prob: bool
    hidden: int
    expert_intermediate: int
    group: int
    #: Model layer of each sidecar layer (sidecar layers are numbered ``0 .. len - 1``). A file
    #: without ``moe_layers`` maps sidecar layer ``L`` to model layer ``L``.
    moe_layers: tuple[int, ...]
    #: Only affine quantization (unsigned codes, ``w = q * scale + bias``) is read here.
    quant: str = "int4g64_affine"
    #: ``layers.<i>.<part>`` -> where its bytes are. Always written; a reader needs no other
    #: knowledge of the files.
    tensors: dict[str, TensorRef] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["moe_layers"] = list(self.moe_layers)
        out["tensors"] = {name: ref.to_json() for name, ref in self.tensors.items()}
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "SidecarConfig":
        """Read ``experts.json``.

        Raises:
            ValueError: if the file sets something this reader would otherwise ignore and so
                compute different weights or routing from: a ``quant`` other than affine, an
                ``int4_encoding`` other than ``unsigned``, a ``scoring`` other than ``softmax``,
                a ``route_scale`` other than 1, a ``selection_bias`` or a separate ``routers``
                file; or if ``moe_layers`` does not list ``num_layers`` increasing layers.
        """
        _check_supported_sidecar(data)
        fields = {k: data[k] for k in cls.__dataclass_fields__ if data.get(k) is not None}
        num_layers = data["num_layers"]
        layers = tuple(fields.get("moe_layers", range(num_layers)))
        if (
            len(layers) != num_layers
            or list(layers) != sorted(set(layers))
            or min(layers, default=0) < 0
        ):
            msg = f"moe_layers must list {num_layers} increasing model layers, got {list(layers)}"
            raise ValueError(msg)
        fields["moe_layers"] = layers
        fields["tensors"] = {
            name: TensorRef.from_json(ref) for name, ref in fields.get("tensors", {}).items()
        }
        return cls(**fields)


def _check_supported_sidecar(data: dict[str, Any]) -> None:
    """Refuse the ``experts.json`` settings that ``ExpertSidecar`` does not implement. A key set
    to ``null`` counts as absent, as in the Swift reader."""
    quant = data.get("quant") or SidecarConfig.quant
    if not quant.endswith("affine"):
        raise ValueError(f"experts.json quant {quant!r}: only affine quantization is supported")
    encoding = data.get("int4_encoding") or "unsigned"
    if encoding != "unsigned":
        msg = f"experts.json int4_encoding {encoding!r}: only 'unsigned' codes are supported"
        raise ValueError(msg)
    scoring = data.get("scoring") or "softmax"
    if scoring != "softmax":
        raise ValueError(f"experts.json scoring {scoring!r}: only softmax is supported")
    route_scale = data.get("route_scale")
    if route_scale is not None and route_scale != 1.0:
        raise ValueError(f"experts.json route_scale {route_scale}: only 1 is supported")
    for key in ("selection_bias", "routers"):
        if data.get(key) is not None:
            raise ValueError(f"experts.json {key!r} is not supported")


def quantize_expert_layer(
    experts: dict[str, torch.Tensor], group_size: int = 64
) -> dict[str, torch.Tensor]:
    """Quantize one layer's float experts to sidecar parts.

    Args:
        experts: ``{"gate", "up": [E, F, D], "down": [E, D, F], "router": [E, D]}``.
        group_size: Elements per scale/bias group along each projection's input dim.

    Returns:
        ``{"<proj>_q": uint8 [E, out, in / 2] (two codes per byte, low nibble first),
        "<proj>_s", "<proj>_b": float16 [E, out, in / group_size], "router": float32 [E, D]}``.
    """
    parts: dict[str, torch.Tensor] = {}
    for proj in EXPERT_PROJECTIONS:
        q, s, b = quantize_affine_groups(experts[proj], bits=4, group_size=group_size)
        parts[f"{proj}_q"] = pack_nibbles(q)
        parts[f"{proj}_s"] = s
        parts[f"{proj}_b"] = b
    parts["router"] = experts["router"].to(torch.float32)
    return parts


def write_expert_sidecar(
    directory: str | os.PathLike[str],
    layers: list[dict[str, torch.Tensor | Sequence[torch.Tensor]]],
    config: SidecarConfig,
) -> Path:
    """Write ``experts.safetensors`` and ``experts.json`` to ``directory``.

    The file is written in a stream, so a part may also be a sequence of per-expert pieces
    (``[1, ...]`` each, for example views of a memory-mapped checkpoint) that are never joined.

    Args:
        directory: Output directory (created if needed).
        layers: Per sidecar layer, the parts from ``quantize_expert_layer`` (or their pieces).
        config: The sidecar description.

    Returns:
        The path of ``experts.safetensors``. Tensors are named ``layers.<i>.<part>``, each with the
        expert as its first dimension.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    if len(layers) != config.num_layers:
        raise ValueError(f"{len(layers)} layers for a sidecar of {config.num_layers}")
    tensors = {
        f"layers.{i}.{name}": tensor
        for i, parts in enumerate(layers)
        for name, tensor in parts.items()
    }
    path = out / SIDECAR_WEIGHTS_FILE
    write_safetensors_streaming(tensors, path)
    config = replace(config, tensors=_safetensors_refs(path, config.num_experts))
    (out / SIDECAR_CONFIG_FILE).write_text(json.dumps(config.to_json(), indent=2) + "\n")
    return path


_SAFETENSORS_DTYPES = {"U8": "uint8", "I8": "int8", "F16": "float16", "F32": "float32"}


def _safetensors_refs(path: Path, num_experts: int) -> dict[str, TensorRef]:
    """A ``TensorRef`` per tensor of a safetensors file (contiguous expert records)."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    refs = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        record = (end - start) // num_experts
        refs[name] = TensorRef(
            file=path.name,
            offset=8 + header_len + start,
            expert_stride=record,
            nbytes=record,
            shape=tuple(entry["shape"]),
            dtype=_SAFETENSORS_DTYPES[entry["dtype"]],
        )
    return refs


ROUTERS_FILE = "routers.bin"


def write_indexed_sidecar(
    directory: str | os.PathLike[str],
    expert_refs: dict[str, TensorRef],
    routers: list[torch.Tensor],
    config: SidecarConfig,
) -> Path:
    """Write ``experts.json`` for experts that stay in an existing file, plus ``routers.bin``.

    Args:
        directory: Output directory; every ``TensorRef.file`` is relative to it (a link or a
            copy-on-write clone of the checkpoint keeps the bytes where they are).
        expert_refs: ``layers.<i>.<proj>_{q,s,b}`` for every sidecar layer.
        routers: Per sidecar layer, the ``[num_experts, hidden]`` router, written as float32.
        config: The sidecar description (its ``tensors`` are replaced).

    Returns:
        The path of ``experts.json``.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    refs = dict(expert_refs)
    row = config.hidden * 4
    with (out / ROUTERS_FILE).open("wb") as f:
        for i, router in enumerate(routers):
            data = router.detach().to(torch.float32).contiguous().numpy()
            refs[f"layers.{i}.router"] = TensorRef(
                file=ROUTERS_FILE,
                offset=f.tell(),
                expert_stride=row,
                nbytes=row,
                shape=tuple(data.shape),
                dtype="float32",
            )
            f.write(data.tobytes())
    for name, ref in refs.items():
        if not (out / ref.file).exists():
            raise FileNotFoundError(f"{name} points at {out / ref.file}, which does not exist")
    config = replace(config, tensors=refs)
    path = out / SIDECAR_CONFIG_FILE
    path.write_text(json.dumps(config.to_json(), indent=2) + "\n")
    return path


class ExpertSidecar:
    """Reads an expert sidecar (memory-mapped) and builds a block's expert inputs.

    This is the host side of a decode step in Python: router logits in float32, ``route``, and
    the selected experts unpacked into the block's input layout.
    """

    def __init__(self: Self, directory: str | os.PathLike[str]) -> None:
        directory = Path(directory)
        self.config = SidecarConfig.from_json(
            json.loads((directory / SIDECAR_CONFIG_FILE).read_text())
        )
        refs = self.config.tensors or _safetensors_refs(
            directory / SIDECAR_WEIGHTS_FILE, self.config.num_experts
        )
        self._refs = refs
        self._files = {
            name: np.memmap(directory / name, dtype=np.uint8, mode="r")
            for name in sorted({ref.file for ref in refs.values()})
        }
        self._ordinal = {layer: i for i, layer in enumerate(self.config.moe_layers)}
        self._routers: dict[int, torch.Tensor] = {}
        #: Set to a list to record every routing decision (see :meth:`routing`).
        self.record: list[tuple[int, list[int], float]] | None = None

    def record_of(self: Self, name: str, expert: int) -> torch.Tensor:
        """Expert ``expert``'s record of sidecar tensor ``name``, shaped ``shape[1:]`` (a copy)."""
        ref = self._refs[name]
        start = ref.offset + expert * ref.expert_stride
        data = self._files[ref.file][start : start + ref.nbytes].view(np.dtype(ref.dtype))
        return torch.from_numpy(data.reshape(ref.shape[1:]).copy())

    def router(self: Self, layer: int) -> torch.Tensor:
        """Float32 ``[num_experts, hidden]`` router of model layer ``layer``."""
        if layer not in self._routers:
            name = f"layers.{self._ordinal[layer]}.router"
            rows = [self.record_of(name, e) for e in range(self._refs[name].shape[0])]
            self._routers[layer] = torch.stack(rows).to(torch.float32)
        return self._routers[layer]

    def expert_inputs(
        self: Self, layer: int, expert_ids: list[int], expert_format: ExpertFormat
    ) -> tuple[torch.Tensor, ...]:
        """The block inputs for ``expert_ids`` of model layer ``layer``, slot order = list order."""
        prefix = f"layers.{self._ordinal[layer]}"
        q, s, b = [], [], []
        for proj in EXPERT_PROJECTIONS:
            packed = [self.record_of(f"{prefix}.{proj}_q", e) for e in expert_ids]
            if expert_format is ExpertFormat.INT4_AFFINE_PACKED:
                q.append(torch.stack(packed).view(torch.uint8))
            elif expert_format is ExpertFormat.INT4_AFFINE_CENTERED:
                codes = torch.stack([unpack_nibbles(p) for p in packed]).to(torch.int16)
                q.append((codes - CENTERED_CODE_OFFSET).to(torch.int8))
            else:
                q.append(torch.stack([unpack_nibbles(p) for p in packed]).to(torch.int8))
            s.append(torch.stack([self.record_of(f"{prefix}.{proj}_s", e) for e in expert_ids]))
            b.append(torch.stack([self.record_of(f"{prefix}.{proj}_b", e) for e in expert_ids]))
        if expert_format is ExpertFormat.FLOAT16:
            return tuple(
                dequantize_affine_groups(q[i], s[i], b[i], torch.float16) for i in range(3)
            )
        return (*q, *s, *b)

    def routing(
        self: Self, layer: int, expert_in: torch.Tensor, router_config: RouterConfig
    ) -> tuple[list[int], torch.Tensor]:
        """Selected expert ids and float32 route weights ``(1, K)`` for ``expert_in`` ``(..., D)``.

        When :attr:`record` is a list, appends ``(layer, ids, gap)`` per call, ``gap`` being the
        router logit of the last selected expert minus the best unselected one.
        """
        logits = expert_in.reshape(1, -1).to(torch.float32) @ self.router(layer).T
        routing = route(logits, router_config)
        ids = [int(e) for e in routing.indices[0]]
        if self.record is not None:
            top = torch.sort(logits[0], descending=True).values
            k = router_config.top_k
            gap = float(top[k - 1] - top[k]) if k < top.numel() else float("inf")
            self.record.append((layer, ids, gap))
        return ids, routing.weights.reshape(1, -1)

    def select(
        self: Self,
        layer: int,
        expert_in: torch.Tensor,
        router_config: RouterConfig,
        expert_format: ExpertFormat,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Route ``expert_in`` and return ``(expert inputs, float32 route weights (1, K))``."""
        ids, weights = self.routing(layer, expert_in, router_config)
        return self.expert_inputs(layer, ids, expert_format), weights


def sidecar_from_model(
    model: Qwen3MoeStreamingForCausalLMForiOS,
    directory: str | os.PathLike[str],
    group_size: int = 64,
) -> Path:
    """Quantize ``model.routed_experts`` and write the sidecar."""
    config = model.config
    layers = [quantize_expert_layer(model.routed_experts[i], group_size) for i in model.moe_layers]
    sidecar = SidecarConfig(
        num_layers=len(layers),
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        norm_topk_prob=bool(config.norm_topk_prob),
        hidden=config.hidden_size,
        expert_intermediate=config.moe_intermediate_size,
        group=group_size,
        moe_layers=tuple(model.moe_layers),
    )
    return write_expert_sidecar(directory, layers, sidecar)
