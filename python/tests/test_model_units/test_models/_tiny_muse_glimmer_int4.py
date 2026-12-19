# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""A tiny Muse Glimmer 1.5 INT4 checkpoint in the published packed layout, for loader and export
tests.

``quantize_fractional_q4`` is ``qat_quantization_spec.json``'s weight formula and ``pack_nibbles``
the packing of ``packed_quant_config.json`` (the even column in the low nibble), so the checkpoint
is laid out as the published one, at a size a test can run. Every quantized input width is a
multiple of the 256-weight group. It also carries one vision tensor in the published INT8 layout,
which the text loader must never read.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from coreai_models.models.macos import muse_glimmer
from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.primitives.macos.fractional_q4 import dequantize_fractional_q4

GROUP = 256
PREFIX = "model.language_model."
_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def tiny_text_config(**overrides) -> dict:
    """The Muse Glimmer text config at tiny size: one sliding and one global layer."""
    fields = dict(
        model_type="muse_glimmer_text",
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=32,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        output_multiplier=0.196,
        qk_scale_factor=3.87,
        attention_bias=False,
        hidden_activation="silu",
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
    )
    fields.update(overrides)
    return fields


def pack_nibbles(q: torch.Tensor) -> torch.Tensor:
    """Two codes per byte, the even column in the low nibble."""
    q = q.to(torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4)


def spec_unpack(packed: torch.Tensor) -> torch.Tensor:
    """``packed_quant_config.json``'s ``unpack``, as written there."""
    q_even = packed & 0x0F
    q_odd = packed >> 4
    return torch.stack([q_even, q_odd], -1).reshape(packed.shape[0], -1)


def quantize_fractional_q4(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(weight_packed, weight_scale, weight_offset)`` of ``weight`` ``[N, K]`` by the spec:
    ``span = where(high - low > 0, high - low, abs(high))``, ``scale = fp16(max(span / 15,
    2^-24))``, ``offset = fp16(low / scale)``, ``q = rtne(w / scale - offset).clamp(0, 15)``."""
    rows, cols = weight.shape
    groups = weight.float().view(rows, cols // GROUP, GROUP)
    low, high = groups.amin(-1), groups.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = torch.clamp(span / 15.0, min=2.0**-24).half()
    offset = (low / scale.float()).half()
    q = torch.round(groups / scale.float()[..., None] - offset.float()[..., None]).clamp(0, 15)
    return pack_nibbles(q.view(rows, cols)), scale, offset


def _module_shapes(cfg: dict) -> dict[str, tuple[int, int]]:
    """Checkpoint module name -> weight shape ``[N, K]`` of every quantized module."""
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    q_out = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_out = cfg["num_key_value_heads"] * cfg["head_dim"]
    shapes = {
        PREFIX + "embed_tokens": (cfg["vocab_size"], hidden),
        "lm_head": (cfg["vocab_size"], hidden),
    }
    for i in range(cfg["num_hidden_layers"]):
        attn, mlp = f"{PREFIX}layers.{i}.self_attn.", f"{PREFIX}layers.{i}.mlp."
        shapes |= {
            attn + "q_proj": (q_out, hidden),
            attn + "k_proj": (kv_out, hidden),
            attn + "v_proj": (kv_out, hidden),
            attn + "gate_proj": (q_out, hidden),
            attn + "o_proj": (hidden, q_out),
            mlp + "gate_proj": (inter, hidden),
            mlp + "up_proj": (inter, hidden),
            mlp + "down_proj": (hidden, inter),
        }
    return shapes


def save_tiny_int4_checkpoint(
    path: Path, *, quantized: bool = True, seed: int = 0, **text_overrides
) -> dict[str, torch.Tensor]:
    """Write ``config.json`` and ``model.safetensors`` to ``path``; return the tensors written.

    ``quantized=False`` leaves ``quantization_config`` out of the config (the refusal tests).
    ``text_overrides`` change the text config only (e.g. a longer ``max_position_embeddings``);
    the tensor shapes do not depend on them.
    """
    torch.manual_seed(seed)
    cfg = tiny_text_config(**text_overrides)
    tensors: dict[str, torch.Tensor] = {}
    for name, shape in _module_shapes(cfg).items():
        packed, scale, offset = quantize_fractional_q4(torch.randn(shape) * 0.05)
        tensors[f"{name}.weight_packed"] = packed
        tensors[f"{name}.weight_scale"] = scale
        tensors[f"{name}.weight_offset"] = offset
    hidden = cfg["hidden_size"]
    for i in range(cfg["num_hidden_layers"]):
        for norm in _NORMS:
            tensors[f"{PREFIX}layers.{i}.{norm}.weight"] = (torch.randn(hidden) * 0.1).bfloat16()
    tensors[PREFIX + "norm.weight"] = (1 + torch.randn(hidden) * 0.1).bfloat16()
    tensors["model.vision_tower.layers.0.attn.v_proj.weight"] = torch.randint(
        -127, 128, (32, 32), dtype=torch.int8
    )
    config: dict = {"model_type": "muse_glimmer", "text_config": cfg, "vision_config": {}}
    if quantized:
        config["quantization_config"] = {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": GROUP,
        }
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(path / "model.safetensors"))
    return tensors


class _LocalBackend:
    def snapshot(self, model_id: str, *, allow_patterns=None) -> str:
        return model_id


def use_local_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the Muse Glimmer text loaders read a local directory instead of downloading."""
    monkeypatch.setattr(muse_glimmer, "get_backend", lambda _name: _LocalBackend())


def load_int4_model(
    path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> MuseGlimmerForCausalLM:
    """The model the ``native_quantized`` export loads from the checkpoint at ``path``."""
    use_local_checkpoints(monkeypatch)
    return MuseGlimmerForCausalLM.from_hf_memory_efficient(
        str(path), target_dtype=dtype, checkpoint_quantization="fractional_q4"
    ).eval()


def _model_name(checkpoint_name: str) -> str:
    if checkpoint_name.startswith(PREFIX):
        return "model." + checkpoint_name[len(PREFIX) :]
    return checkpoint_name


def dense_reference_model(
    tensors: dict[str, torch.Tensor], text_config: dict, weight_dtype: torch.dtype
) -> MuseGlimmerForCausalLM:
    """A float32 Muse Glimmer with plain Linear/Embedding weights dequantized from ``tensors``:
    ``weight_dtype=torch.bfloat16`` gives the trained weights, ``torch.float32`` the exact
    products before that rounding."""
    config = MuseGlimmerForCausalLM._get_reauthored_config(SimpleNamespace(**text_config))
    model = MuseGlimmerForCausalLM(config, model_device="cpu").float().eval()
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in tensors.items():
        if key.startswith("model.vision_"):
            continue
        if key.endswith(".weight_packed"):
            name = key.removesuffix(".weight_packed")
            weight = dequantize_fractional_q4(
                tensor,
                tensors[f"{name}.weight_scale"],
                tensors[f"{name}.weight_offset"],
                weight_dtype,
            )
            state_dict[_model_name(name) + ".weight"] = weight.float()
        elif key.endswith(".weight"):
            state_dict[_model_name(key)] = tensor.float()
    result = nn.Module.load_state_dict(model, state_dict, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all("qk_norm" in key for key in result.missing_keys), result.missing_keys
    for layer in model.model.layers:
        nn.init.ones_(layer.self_attn.qk_norm.weight)
    return model


def zero_caches(config, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """``(global_k, global_v, sliding_k, sliding_v)`` at the exported sizes, all zero."""
    n_global = sum(t == "full_attention" for t in config.layer_types)
    n_sliding = len(config.layer_types) - n_global
    kv, head_dim = config.num_key_value_heads, config.head_dim
    full = (n_global, 1, kv, config.max_position_embeddings, head_dim)
    ring = (n_sliding, 1, kv, config.sliding_window, head_dim)
    return (
        torch.zeros(full, dtype=dtype),
        torch.zeros(full, dtype=dtype),
        torch.zeros(ring, dtype=dtype),
        torch.zeros(ring, dtype=dtype),
    )


def run_eager(model, ids: torch.Tensor, dtype: torch.dtype, chunk: int) -> torch.Tensor:
    """Prefill ``ids[:, :-1]`` in ring-aligned chunks of ``chunk``, then decode the last token;
    return its logits."""
    caches = zero_caches(model.config, dtype)
    prompt = ids.shape[1] - 1
    with torch.no_grad():
        model.set_prefill_mode(True)
        try:
            for start in range(0, prompt, chunk):
                end = start + chunk
                positions = torch.arange(end, dtype=torch.int32).unsqueeze(0)
                assert model(ids[:, start:end], positions, *caches) == ()
        finally:
            model.set_prefill_mode(False)
        positions = torch.arange(prompt + 1, dtype=torch.int32).unsqueeze(0)
        return model(ids[:, prompt:], positions, *caches)
