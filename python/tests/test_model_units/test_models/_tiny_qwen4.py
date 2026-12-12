# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""A tiny Qwen4 checkpoint, in the layout of the published one, for loader and export tests.

The published checkpoint stores the fused experts as ``experts.gate_up_proj`` /
``experts.down_proj``, the n-gram tables as shards of the heads laid back to back, and the
text model under ``model.language_model.``. It also carries vision and MTP weights, which the
loader must never read, and the sparse-attention indexer's weights, which it drops.
``save_tiny_qwen4_checkpoint`` writes all of that at a size a test can run.

Attention and delta-net projections are written already fused: the loader's fusion passes them
through unchanged, so only the parts that need a layout change are rewritten here.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM
from coreai_models.models.registry import _register_novel_configs

#: The prefix the published checkpoint's text model lives under.
HF_STATE_DICT_PREFIX = "model.language_model."

#: How many shards the joined n-gram table is cut into. The cut falls inside heads.
NGRAM_SHARDS = 8

#: The published joined table is padded to a multiple of ``make_ngram_vocab_size_divisible_by``
#: (64 in :func:`tiny_qwen4_config`), which is what the reference model allocates.
NGRAM_VOCAB_DIVISOR = 64


def tiny_qwen4_config(**overrides):  # type: ignore[no-untyped-def]
    """The Qwen4 text config with every feature the loader handles, at tiny size. Keyword
    ``overrides`` replace the fields they name."""
    _register_novel_configs()
    fields = dict(
        attention_bias=False,
        hidden_size=64,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=5000,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        vocab_size=200,
        eos_token_id=7,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    fields.update(overrides)
    return AutoConfig.for_model("qwen4_moe_text", **fields)


def random_tiny_qwen4(seed: int = 0, cls: type = Qwen4ForCausalLM):  # type: ignore[no-untyped-def]
    """A tiny Qwen4 (``cls``) with every parameter drawn at random, so equal weights are not all
    zeros."""
    torch.manual_seed(seed)
    model = cls(tiny_qwen4_config()).float().eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * (0.3 if param.ndim == 1 else 0.05))
    return model


def to_hf_layout(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rewrite a loaded Qwen4's state dict into the published checkpoint's key layout.

    The inverse of the loader's fusions for the pieces that change layout: the experts, the
    n-gram tables (joined and cut into ``NGRAM_SHARDS`` shards) and the PLE convolution. Every
    other key is written under ``HF_STATE_DICT_PREFIX`` as it is.
    """
    out: dict[str, torch.Tensor] = {}
    ngram_heads: dict[str, list[torch.Tensor]] = {}
    for key, value in state.items():
        if key == "lm_head.weight":
            out[key] = value.contiguous()
            continue
        if not key.startswith("model."):
            raise ValueError(f"Unexpected key {key!r} in the Qwen4 state dict.")
        local = key.removeprefix("model.")
        if local.endswith("mlp.switch_mlp.gate_up_proj.weight"):
            out[
                HF_STATE_DICT_PREFIX
                + local.replace("switch_mlp.gate_up_proj.weight", "experts.gate_up_proj")
            ] = value[0].contiguous()
        elif local.endswith("mlp.switch_mlp.down_proj.weight"):
            out[
                HF_STATE_DICT_PREFIX
                + local.replace("switch_mlp.down_proj.weight", "experts.down_proj")
            ] = value[0].contiguous()
        elif ".ple.ple_embedding.ngram_tables." in local:
            table_prefix, _, head = local.partition(".ngram_tables.")
            ngram_heads.setdefault(table_prefix, []).append((int(head.split(".")[0]), value))
        elif local.endswith(".ple.conv_weight"):
            # The loader turns conv1d.weight (C, 1, K) into conv_weight (K, C).
            out[HF_STATE_DICT_PREFIX + local.replace("conv_weight", "conv1d.weight")] = (
                value.transpose(0, 1).unsqueeze(1).contiguous()
            )
        else:
            out[HF_STATE_DICT_PREFIX + local] = value.contiguous()

    for table_prefix, heads in ngram_heads.items():
        heads.sort(key=lambda item: item[0])
        joined = torch.cat([table for _, table in heads])
        padded_rows = -(-joined.shape[0] // NGRAM_VOCAB_DIVISOR) * NGRAM_VOCAB_DIVISOR
        padded = torch.cat(
            [joined, joined.new_zeros(padded_rows - joined.shape[0], joined.shape[1])]
        )
        for n, shard in enumerate(padded.split(padded_rows // NGRAM_SHARDS)):
            name = f"{table_prefix}.ngram_embedding.shard_{n}.weight"
            out[HF_STATE_DICT_PREFIX + name] = shard.contiguous()
    return out


def save_tiny_qwen4_checkpoint(
    folder: Path, seed: int = 0, dtype: torch.dtype = torch.float32
) -> Qwen4ForCausalLM:
    """Write a tiny published-layout checkpoint into ``folder`` and return the model it encodes.

    The weights are stored in ``dtype``; a load at that dtype reads them without a cast.
    """
    folder.mkdir(parents=True, exist_ok=True)
    model = random_tiny_qwen4(seed)
    # The published config is the top-level "qwen4_moe" with the text config under "text_config".
    top = AutoConfig.for_model("qwen4_moe", text_config=tiny_qwen4_config().to_dict())
    top.save_pretrained(folder)
    tensors = to_hf_layout(model.state_dict())
    tensors["model.visual.blocks.0.weight"] = torch.randn(4, 4)
    tensors["mtp.layers.0.weight"] = torch.randn(4, 4)
    for i, layer in enumerate(model.model.layers):
        if layer.layer_type == "full_attention":
            indexer = f"{HF_STATE_DICT_PREFIX}layers.{i}.self_attn.indexer."
            tensors[f"{indexer}index_qk_proj.weight"] = torch.randn(48, 64)
            tensors[f"{indexer}k_layernorm.weight"] = torch.randn(16)
    save_file(
        {k: v.to(dtype).contiguous() for k, v in tensors.items()}, str(folder / "model.safetensors")
    )
    return model
