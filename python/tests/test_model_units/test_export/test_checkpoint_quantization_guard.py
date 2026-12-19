# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""A packed ``fractional_q4`` checkpoint exports only through ``native_quantized``; every other
path refuses it rather than reading packed bytes as weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from coreai_models.export import pipeline as export_pipeline
from coreai_models.export.presets import ALL_PRESET_NAMES, NATIVE_QUANTIZED_COMPRESSION, get_preset
from coreai_models.llm.export import resolve_compression
from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
)
from coreai_models.models.macos.muse_glimmer_vision import MuseGlimmerVisionModel
from coreai_models.vlm.export import load_model_from_safetensors

from ..test_models._tiny_muse_glimmer import (
    save_tiny_int4_checkpoint,
    tiny_int4_config,
    use_local_checkpoints,
)

_INT4 = {"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256}
_NATIVE = {"compression": "native_quantized"}


def _resolve(monkeypatch, *, quantization=_INT4, model_type="muse_glimmer", **options):  # type: ignore[no-untyped-def]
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


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"compression": "4bit"}, "--compression native_quantized"),
        ({"compression": "none"}, "--compression native_quantized"),
        (
            {"compression": "my_recipe", "compression_config_object": object()},
            "--compression native_quantized",
        ),
        ({**_NATIVE, "quantization": None}, "declares quant_method None"),
        ({**_NATIVE, "model_type": "qwen3"}, "Qwen3ForCausalLM imports none"),
        ({**_NATIVE, "quantization_mode": "eager"}, "--quantization-mode does not apply"),
        ({**_NATIVE, "compute_precision": "bfloat16"}, "float16 or float32"),
        ({**_NATIVE, "with_drafter": True}, "--with-drafter"),
    ],
    ids=["4bit", "none", "yaml", "float", "qwen3", "eager", "bf16", "drafter"],
)
def test_resolve_refuses(monkeypatch, options, match):
    with pytest.raises(ValueError, match=match):
        _resolve(monkeypatch, **options)


def test_native_quantized_resolves_and_hands_the_import_to_the_loader(monkeypatch):
    seen: list[dict] = []

    def fake(cls, model_id, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(kwargs)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(MuseGlimmerForCausalLM, "from_hf_memory_efficient", classmethod(fake))
    resolved = _resolve(monkeypatch, **_NATIVE)
    assert resolved.checkpoint_quantization == "fractional_q4"
    assert resolved.quantization_config is None and resolved.palettization_config is None
    assert resolved.model_class is MuseGlimmerForCausalLM
    export_pipeline.build_model(resolved)
    export_pipeline.build_model(_resolve(monkeypatch, quantization=None, compression="none"))
    assert seen[0]["checkpoint_quantization"] == "fractional_q4"
    assert "checkpoint_quantization" not in seen[1]


@pytest.mark.parametrize(
    ("load", "match"),
    [
        (MuseGlimmerForCausalLM.from_hf_memory_efficient, "native_quantized"),
        (MuseGlimmerForCausalLMEmbeddings.from_hf_memory_efficient, "fractional_q4"),
        (
            lambda path: load_model_from_safetensors(
                MuseGlimmerForCausalLMEmbeddings,
                SimpleNamespace(quantization_config=_INT4),
                path,
                128,
                None,
            ),
            "fractional_q4",
        ),
        (MuseGlimmerVisionModel.from_pretrained, "vision encoder"),
    ],
    ids=["text", "vl-text", "vl-safetensors", "vision"],
)
def test_loaders_refuse_a_packed_checkpoint(tmp_path, monkeypatch, load, match):
    save_tiny_int4_checkpoint(tmp_path, tiny_int4_config())
    use_local_checkpoints(monkeypatch)
    with pytest.raises(ValueError, match=match):
        load(str(tmp_path))


def test_native_quantized_is_an_llm_export_option_only():
    """Not a shared preset, so every other exporter refuses it as unknown; macOS LLM only."""
    assert NATIVE_QUANTIZED_COMPRESSION not in ALL_PRESET_NAMES
    with pytest.raises(KeyError, match="Unknown compression preset"):
        get_preset(NATIVE_QUANTIZED_COMPRESSION)
    assert resolve_compression("macOS", compression=NATIVE_QUANTIZED_COMPRESSION) == (
        NATIVE_QUANTIZED_COMPRESSION,
        None,
    )
    with pytest.raises(RuntimeError, match="macOS only"):
        resolve_compression("iOS", compression=NATIVE_QUANTIZED_COMPRESSION)
