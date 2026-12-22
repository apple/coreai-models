# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``ExportConfig.from_preset`` and ``resolve_compression``."""

import dataclasses
from pathlib import Path

import pytest

from coreai_models.export.pipeline import ExportConfig
from coreai_models.llm.export import resolve_compression
from coreai_models.model_registry import LLM_PRESETS, lookup_preset


@pytest.mark.parametrize("preset", LLM_PRESETS, ids=lambda p: f"{p.short_name}-{p.variant}")
def test_every_registry_field_reaches_the_config(preset) -> None:
    config = ExportConfig.from_preset(
        preset, compute_precision=preset.compute_precision or "float16"
    )
    assert config.hf_model_id == preset.hf_id
    assert config.variant == preset.variant
    assert config.compression == preset.compression
    assert config.max_context_length == preset.max_context_length
    assert config.model_type_override == preset._model_type_override


def test_stated_values_win_over_the_preset() -> None:
    preset = lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS")
    config = ExportConfig.from_preset(
        preset, compression="none", compute_precision="float32", max_context_length=512
    )
    assert (config.compression, config.compute_precision, config.max_context_length) == (
        "none",
        "float32",
        512,
    )


def test_a_preset_without_a_precision_needs_one_stated() -> None:
    preset = dataclasses.replace(
        lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS"), compute_precision=None
    )
    with pytest.raises(ValueError, match="compute precision"):
        ExportConfig.from_preset(preset)


def test_a_missing_compression_yaml_exits_with_the_flags_message() -> None:
    with pytest.raises(SystemExit, match="--compression-config: file not found"):
        resolve_compression("macOS", compression_config=Path("does/not/exist.yaml"))


def test_preset_names_are_deterministic_and_sorted() -> None:
    """list_presets() and the "Available:" error order must not vary per run.

    ALL_PRESET_NAMES used to be built straight from a set, so the user-facing
    preset list changed order with every process's hash seed.
    """
    from coreai_models.export.presets import (
        ALL_PRESET_NAMES,
        IOS_PRESETS,
        MACOS_PRESETS,
        list_presets,
    )

    expected = sorted(set(MACOS_PRESETS) | set(IOS_PRESETS))
    assert list_presets() == expected
    assert list_presets() == ALL_PRESET_NAMES


def test_smollm3_mixed_compression_yaml_loads_untie_word_embeddings() -> None:
    preset = lookup_preset("smollm3-3b", model_type="llm", variant="macOS")
    assert preset is not None
    assert preset.compression_config == "models/smollm3/smollm3_mixed_4bit_8bit.yaml"
    compression, config_obj = resolve_compression(
        "macOS", registry_compression_config=preset.compression_config
    )
    assert compression == "smollm3_mixed_4bit_8bit"
    assert isinstance(config_obj, dict)
    assert config_obj.get("untie_word_embeddings") is True
    assert "lm_head" in config_obj["module_name_configs"]


@pytest.mark.parametrize("preset_name", ["4bit", "4bit_weights_8bit_kv_cache"])
def test_4bit_presets_leave_the_shared_expert_gate_unquantized(preset_name: str) -> None:
    """The gate stays bfloat16 under the INT4 presets; an attention projection is still INT4.

    The export hands the preset's torch config to coreai-opt, which resolves each module's config
    by name first. A tiny Qwen3.5 MoE (full attention in layer 1, so that projection exists) goes
    through the same resolution.
    """
    pytest.importorskip("coreai_opt")
    import torch
    from coreai_opt.quantization import QuantizerConfig
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    from coreai_models.export.presets import get_preset
    from coreai_models.models.macos.qwen3_5 import Qwen3_5ForCausalLM

    hf_config = Qwen3_5MoeTextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=100,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
    )
    hf_config.layer_types = ["linear_attention", "full_attention"]
    model = Qwen3_5ForCausalLM(hf_config).eval()
    modules = dict(model.named_modules())

    # The export pops this flag before it builds the coreai-opt config; name resolution ignores it.
    torch_config = dict(get_preset(preset_name)["torch_quantization_config"])
    torch_config.pop("calibrate_activations", None)
    resolver = QuantizerConfig.from_dict({"quantization_config": torch_config})

    def weight_spec(name: str):
        config = resolver.get_module_config(name, modules[name])
        return (config.op_state_spec or {}).get("weight")

    assert weight_spec("model.layers.0.mlp.shared_expert_gate") is None
    attention_spec = weight_spec("model.layers.1.self_attn.qkv_gate_proj")
    assert attention_spec is not None
    assert attention_spec.dtype == torch.int4
