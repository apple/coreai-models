# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""A packed ``fractional_q4`` checkpoint exports only through ``native_quantized``, and every
other reader refuses it rather than loading packed bytes as weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from coreai_models.export import pipeline as export_pipeline
from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
)

from ..test_models._tiny_muse_glimmer_int4 import save_tiny_int4_checkpoint, use_local_checkpoints

_INT4 = {"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256}


def _resolve(monkeypatch, *, quantization=_INT4, model_type="muse_glimmer", **options):
    hf_config = SimpleNamespace(
        model_type=model_type,
        text_config=SimpleNamespace(vocab_size=64),
        vocab_size=64,
        quantization_config=quantization,
    )
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    config = export_pipeline.ExportConfig(
        hf_model_id="meta-models/Muse-Glimmer-1.5-30B-INT4", **options
    )
    return export_pipeline.resolve_model(config)


@pytest.mark.parametrize("compression", ["4bit", "none", "4bit_weights_8bit_kv_cache"])
def test_packed_checkpoint_needs_native_quantized(monkeypatch, compression):
    with pytest.raises(ValueError, match="--compression native_quantized"):
        _resolve(monkeypatch, compression=compression)


def test_packed_checkpoint_refuses_a_yaml_recipe(monkeypatch):
    with pytest.raises(ValueError, match="--compression native_quantized"):
        _resolve(monkeypatch, compression="my_recipe", compression_config_object=object())


def test_native_quantized_resolves_the_import(monkeypatch):
    resolved = _resolve(monkeypatch, compression="native_quantized")
    assert resolved.checkpoint_quantization == "fractional_q4"
    assert resolved.quantization_config is None
    assert resolved.palettization_config is None
    assert resolved.model_class is MuseGlimmerForCausalLM


def test_native_quantized_refuses_a_float_checkpoint(monkeypatch):
    with pytest.raises(ValueError, match="declares quant_method None"):
        _resolve(monkeypatch, quantization=None, compression="native_quantized")


def test_native_quantized_refuses_a_model_without_an_import(monkeypatch):
    with pytest.raises(ValueError, match="Qwen3ForCausalLM imports none"):
        _resolve(monkeypatch, model_type="qwen3", compression="native_quantized")


@pytest.mark.parametrize(
    ("option", "match"),
    [
        ({"quantization_mode": "eager"}, "--quantization-mode does not apply"),
        ({"compute_precision": "bfloat16"}, "float16 or float32"),
        ({"with_drafter": True}, "--with-drafter"),
    ],
)
def test_native_quantized_refuses_options_it_cannot_honor(monkeypatch, option, match):
    with pytest.raises(ValueError, match=match):
        _resolve(monkeypatch, compression="native_quantized", **option)


def test_build_model_hands_the_import_to_the_loader(monkeypatch):
    seen: list[dict] = []

    def fake(cls, model_id, **kwargs):
        seen.append(kwargs)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(MuseGlimmerForCausalLM, "from_hf_memory_efficient", classmethod(fake))
    export_pipeline.build_model(_resolve(monkeypatch, compression="native_quantized"))
    export_pipeline.build_model(_resolve(monkeypatch, quantization=None, compression="none"))
    assert seen[0]["checkpoint_quantization"] == "fractional_q4"
    assert "checkpoint_quantization" not in seen[1]


def test_text_loader_refuses_a_packed_checkpoint_without_the_import(tmp_path, monkeypatch):
    save_tiny_int4_checkpoint(tmp_path)
    use_local_checkpoints(monkeypatch)
    with pytest.raises(ValueError, match="native_quantized"):
        MuseGlimmerForCausalLM.from_hf_memory_efficient(str(tmp_path))


def test_text_loader_refuses_the_import_on_a_float_checkpoint(tmp_path, monkeypatch):
    save_tiny_int4_checkpoint(tmp_path, quantized=False)
    use_local_checkpoints(monkeypatch)
    with pytest.raises(ValueError, match="declares quantization_config.quant_method None"):
        MuseGlimmerForCausalLM.from_hf_memory_efficient(
            str(tmp_path), checkpoint_quantization="fractional_q4"
        )


def test_vlm_text_decoder_loaders_refuse_a_packed_checkpoint(tmp_path, monkeypatch):
    from coreai_models.vlm.export import load_model_from_safetensors

    save_tiny_int4_checkpoint(tmp_path)
    use_local_checkpoints(monkeypatch)
    with pytest.raises(ValueError, match="fractional_q4"):
        MuseGlimmerForCausalLMEmbeddings.from_hf_memory_efficient(str(tmp_path))
    with pytest.raises(ValueError, match="fractional_q4"):
        load_model_from_safetensors(
            MuseGlimmerForCausalLMEmbeddings,
            SimpleNamespace(quantization_config=_INT4),
            str(tmp_path),
            128,
            None,
        )


def test_vision_loader_refuses_a_packed_checkpoint(tmp_path):
    from coreai_models.models.macos.muse_glimmer_vision import MuseGlimmerVisionModel

    save_tiny_int4_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="vision encoder"):
        MuseGlimmerVisionModel.from_pretrained(str(tmp_path))


def test_native_quantized_is_an_llm_export_option_only():
    """Only the LLM export reads ``native_quantized``: it is not a shared preset, so every other
    exporter's ``get_preset`` refuses it as unknown instead of exporting float weights under it."""
    from coreai_models.export.presets import (
        ALL_PRESET_NAMES,
        NATIVE_QUANTIZED_COMPRESSION,
        get_preset,
    )
    from coreai_models.llm.export import resolve_compression

    assert NATIVE_QUANTIZED_COMPRESSION not in ALL_PRESET_NAMES
    with pytest.raises(KeyError, match="Unknown compression preset"):
        get_preset(NATIVE_QUANTIZED_COMPRESSION)
    assert resolve_compression("macOS", compression=NATIVE_QUANTIZED_COMPRESSION) == (
        NATIVE_QUANTIZED_COMPRESSION,
        None,
    )
    with pytest.raises(RuntimeError, match="macOS only"):
        resolve_compression("iOS", compression=NATIVE_QUANTIZED_COMPRESSION)
