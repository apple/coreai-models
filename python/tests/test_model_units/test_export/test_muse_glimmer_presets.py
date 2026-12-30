# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The Muse Glimmer 1.5 presets resolve against the published config, and the 1.0 drafter follows
the checkpoint's config, not the id it was loaded under."""

import dataclasses

import pytest
from transformers import AutoConfig

from coreai_models.export import pipeline as export_pipeline
from coreai_models.model_registry import lookup_preset
from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.models.registry import _register_novel_configs

from ..test_models._tiny_muse_glimmer import MUSE_GLIMMER_1_0_DIR, MUSE_GLIMMER_1_5_DIR

_PRESETS = {
    "1.0": "muse-glimmer-30b",
    "1.5": "muse-glimmer-1.5-30b",
    "1.5-int4": "muse-glimmer-1.5-30b-int4",
}
_INT4 = {"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256}


def _resolve(monkeypatch, release, *, hf_model_id=None, quantization=None, vision=True, **options):  # type: ignore[no-untyped-def]
    _register_novel_configs()
    directory = MUSE_GLIMMER_1_0_DIR if release == "1.0" else MUSE_GLIMMER_1_5_DIR
    hf_config = AutoConfig.from_pretrained(directory)
    if not vision:  # a text-only checkpoint: no vision_config at all
        del hf_config.vision_config
    if quantization is not None:  # the INT4 checkpoint declares its packed format
        hf_config.quantization_config = quantization
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    preset = lookup_preset(_PRESETS[release], model_type="llm", variant="macOS")
    config = export_pipeline.ExportConfig.from_preset(preset, **options)
    if hf_model_id is not None:  # a local snapshot or a mirror in place of the hub id
        config = dataclasses.replace(config, hf_model_id=hf_model_id)
    return export_pipeline.resolve_model(config)


def test_1_5_preset_resolves_at_131072(monkeypatch):
    resolved = _resolve(monkeypatch, "1.5")
    assert resolved.config.hf_model_id == "meta-models/Muse-Glimmer-1.5-30B"
    assert resolved.config.compression == "4bit"
    assert resolved.model_class is MuseGlimmerForCausalLM
    assert resolved.max_context_length == 131072
    assert resolved.hf_config.max_position_embeddings == 131072  # capped from 1048576


def test_int4_preset_imports_the_checkpoint_unchanged(monkeypatch):
    resolved = _resolve(monkeypatch, "1.5-int4", quantization=_INT4)
    assert resolved.config.compression == "native_quantized"
    assert resolved.checkpoint_quantization == "fractional_q4"
    assert resolved.model_class is MuseGlimmerForCausalLM
    assert resolved.max_context_length == 131072


@pytest.mark.parametrize("local_copy", [False, True], ids=["hub-id", "local-copy"])
@pytest.mark.parametrize("release", ["1.0", "1.5"])
def test_drafter_follows_the_checkpoint_config(monkeypatch, tmp_path, release, local_copy):
    hf_model_id = None
    if local_copy:  # a local copy under another name, read in place
        hf_model_id = str(tmp_path / "Muse-Glimmer-30B-copy")
        (tmp_path / "Muse-Glimmer-30B-copy").mkdir()
    if release == "1.5":
        with pytest.raises(ValueError, match="does not apply to a Muse Glimmer 1.5 checkpoint"):
            _resolve(monkeypatch, release, hf_model_id=hf_model_id, with_drafter=True)
        return
    resolved = _resolve(monkeypatch, release, hf_model_id=hf_model_id, with_drafter=True)
    assert resolved.entry.drafter_model_id == "meta-models/Muse-Glimmer-30B-assistant"


def test_drafter_refuses_a_text_only_checkpoint(monkeypatch):
    """Without a vision_config the checkpoint is not positively identified as 1.0, so no drafter."""
    with pytest.raises(
        ValueError, match="does not apply to a Muse Glimmer checkpoint not identified as 1.0"
    ):
        _resolve(monkeypatch, "1.5", vision=False, with_drafter=True)
