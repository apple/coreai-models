from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from coreai_models.models.paddleocr_vl import DTYPE, apply_selected_mrope, copy_tensor_
from coreai_models.primitives.ios.cache import KVCacheHandler
from coreai_models.primitives.ios.rms_norm import RMSNorm
from coreai_models.primitives.ios.sdpa import SDPA
from coreai_models.primitives.macos.mlp import MLP


class DecoderAttentionCoreAI(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        use_bias: bool,
    ):
        super().__init__()

        self.layer_idx = int(layer_idx)

        self.hidden_size = int(hidden_size)

        self.num_attention_heads = int(num_attention_heads)

        self.num_key_value_heads = int(num_key_value_heads)

        self.head_dim = int(head_dim)

        self.q_dim = self.num_attention_heads * self.head_dim

        self.kv_dim = self.num_key_value_heads * self.head_dim

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.q_dim,
            bias=use_bias,
            dtype=DTYPE,
        )

        self.k_proj = nn.Linear(
            self.hidden_size,
            self.kv_dim,
            bias=use_bias,
            dtype=DTYPE,
        )

        self.v_proj = nn.Linear(
            self.hidden_size,
            self.kv_dim,
            bias=use_bias,
            dtype=DTYPE,
        )

        self.o_proj = nn.Linear(
            self.q_dim,
            self.hidden_size,
            bias=use_bias,
            dtype=DTYPE,
        )

        self.sdpa = SDPA(head_dim=self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        cache: KVCacheHandler,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        query_len = x.shape[1]

        query = (
            self.q_proj(x)
            .reshape(batch_size, query_len, self.num_attention_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            self.k_proj(x)
            .reshape(batch_size, query_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = self.v_proj(x).transpose(1, 3)

        (
            query,
            key,
        ) = apply_selected_mrope(
            query,
            key,
            rope_cos,
            rope_sin,
        )

        query = (
            query.transpose(
                -2,
                -3,
            )
            .reshape(
                batch_size,
                query_len,
                1,
                self.q_dim,
            )
            .transpose(
                -3,
                -1,
            )
        )

        key = (
            key.transpose(
                -3,
                -2,
            )
            .reshape(
                batch_size,
                query_len,
                1,
                self.kv_dim,
            )
            .transpose(
                -3,
                -1,
            )
        )

        (
            key,
            value,
        ) = cache.update_and_fetch(
            self.layer_idx,
            in_step,
            key,
            value,
            query_len,
        )

        output = self.sdpa(
            query,
            key,
            value,
            causal_mask,
        )

        return self.o_proj(output.transpose(1, 3))


class DecoderLayerCoreAI(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        use_bias: bool,
    ):
        super().__init__()

        self.self_attn = DecoderAttentionCoreAI(
            layer_idx,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            use_bias=use_bias,
        )

        self.input_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        ).half()

        self.post_attention_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        ).half()

        self.mlp = MLP(
            dim=hidden_size,
            hidden_dim=intermediate_size,
            bias=use_bias,
        ).half()

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        cache: KVCacheHandler,
    ) -> torch.Tensor:
        residual = hidden_states

        x = self.input_layernorm(hidden_states)

        x = self.self_attn(
            x,
            rope_cos,
            rope_sin,
            in_step,
            causal_mask,
            cache,
        )

        hidden_states = residual + x

        residual = hidden_states

        x = self.post_attention_layernorm(hidden_states)

        x = self.mlp(x)

        return residual + x


class PaddleOCRDecoderCoreAI(nn.Module):
    def __init__(
        self,
        config,
    ):
        super().__init__()

        self.hidden_size = int(config.hidden_size)

        self.intermediate_size = int(config.intermediate_size)

        self.num_layers = int(config.num_hidden_layers)

        self.num_attention_heads = int(config.num_attention_heads)

        self.num_key_value_heads = int(config.num_key_value_heads)

        self.head_dim = int(config.head_dim)

        self.vocab_size = int(config.vocab_size)

        self.rms_norm_eps = float(config.rms_norm_eps)

        self.use_bias = bool(config.use_bias)

        self.layers = nn.ModuleList(
            [
                DecoderLayerCoreAI(
                    layer_idx,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    num_attention_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    rms_norm_eps=self.rms_norm_eps,
                    use_bias=self.use_bias,
                )
                for layer_idx in range(self.num_layers)
            ]
        )

        self.norm = RMSNorm(
            self.hidden_size,
            eps=self.rms_norm_eps,
        ).half()

        self.lm_head = nn.Linear(
            self.hidden_size,
            self.vocab_size,
            bias=False,
            dtype=DTYPE,
        )

        self.kv_cache = KVCacheHandler(
            self.num_layers,
            self.hidden_size,
        )

        self.prefill_mode = False

    def set_prefill_mode(
        self,
        enabled: bool,
    ):
        self.prefill_mode = bool(enabled)

    def forward(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        self.kv_cache.register_kv_cache(
            key_cache,
            value_cache,
        )

        hidden_states = transformer_input

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                rope_cos,
                rope_sin,
                in_step,
                causal_mask,
                self.kv_cache,
            )

        hidden_states = self.norm(hidden_states)

        if self.prefill_mode:
            return (
                self.kv_cache.k_cache[
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
                + self.kv_cache.v_cache[
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            )

        # Keep logits for every physical Q row.
        #
        # The runtime selects row:
        #
        #     tokensInBatch - 1
        #
        # after padded/overlapping static execution.
        hidden_states = hidden_states[
            :,
            :,
            0,
            :,
        ]

        return self.lm_head(hidden_states)


def load_decoder_weights(
    decoder: PaddleOCRDecoderCoreAI,
    weights_path: Path,
):
    print("LOAD DECODER WEIGHTS")

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as f:
        keys = set(f.keys())

        def get(
            name: str,
        ):
            if name not in keys:
                raise RuntimeError(f"Missing tensor: {name}")

            return f.get_tensor(name)

        for i, layer in enumerate(decoder.layers):
            prefix = f"model.layers.{i}"

            attn = layer.self_attn

            copy_tensor_(
                attn.q_proj.weight,
                get(f"{prefix}.self_attn.q_proj.weight"),
            )

            copy_tensor_(
                attn.k_proj.weight,
                get(f"{prefix}.self_attn.k_proj.weight"),
            )

            copy_tensor_(
                attn.v_proj.weight,
                get(f"{prefix}.self_attn.v_proj.weight"),
            )

            copy_tensor_(
                attn.o_proj.weight,
                get(f"{prefix}.self_attn.o_proj.weight"),
            )

            mlp = layer.mlp

            copy_tensor_(
                mlp.gate_proj.weight,
                get(f"{prefix}.mlp.gate_proj.weight"),
            )

            copy_tensor_(
                mlp.up_proj.weight,
                get(f"{prefix}.mlp.up_proj.weight"),
            )

            copy_tensor_(
                mlp.down_proj.weight,
                get(f"{prefix}.mlp.down_proj.weight"),
            )

            copy_tensor_(
                layer.input_layernorm.weight,
                get(f"{prefix}.input_layernorm.weight"),
            )

            copy_tensor_(
                layer.post_attention_layernorm.weight,
                get(f"{prefix}.post_attention_layernorm.weight"),
            )

            if decoder.use_bias:
                copy_tensor_(
                    attn.q_proj.bias,
                    get(f"{prefix}.self_attn.q_proj.bias"),
                )

                copy_tensor_(
                    attn.k_proj.bias,
                    get(f"{prefix}.self_attn.k_proj.bias"),
                )

                copy_tensor_(
                    attn.v_proj.bias,
                    get(f"{prefix}.self_attn.v_proj.bias"),
                )

                copy_tensor_(
                    attn.o_proj.bias,
                    get(f"{prefix}.self_attn.o_proj.bias"),
                )

                copy_tensor_(
                    mlp.gate_proj.bias,
                    get(f"{prefix}.mlp.gate_proj.bias"),
                )

                copy_tensor_(
                    mlp.up_proj.bias,
                    get(f"{prefix}.mlp.up_proj.bias"),
                )

                copy_tensor_(
                    mlp.down_proj.bias,
                    get(f"{prefix}.mlp.down_proj.bias"),
                )

            print(f"decoder layer {i:02d} loaded")

        copy_tensor_(
            decoder.norm.weight,
            get("model.norm.weight"),
        )

        copy_tensor_(
            decoder.lm_head.weight,
            get("lm_head.weight"),
        )

    print("decoder final norm loaded")
    print("lm_head loaded")
