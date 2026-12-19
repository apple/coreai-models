# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The Muse Glimmer 1.5 preset resolves against the published config, and the 1.0 drafter is
refused for the 1.5 checkpoint."""

import dataclasses

import pytest
from transformers import AutoConfig

from coreai_models.export import pipeline as export_pipeline
from coreai_models.model_registry import lookup_preset
from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.models.registry import (
    _muse_glimmer_drafter_unsupported,
    _register_novel_configs,
)

from ..test_models._tiny_muse_glimmer import MUSE_GLIMMER_1_5_DIR


def _resolve(monkeypatch, short_name, *, checkpoint_1_5=True, hf_model_id=None, **options):  # type: ignore[no-untyped-def]
    _register_novel_configs()
    # 1.0 shares model_type and text architecture, so the 1.5 config stands in for both; the
    # 1.0 stand-in drops the 1.5-only vision flag.
    hf_config = AutoConfig.from_pretrained(MUSE_GLIMMER_1_5_DIR)
    if not checkpoint_1_5:
        vision = hf_config.vision_config
        if isinstance(vision, dict):
            vision["use_ij_pos_encoding"] = False
        else:
            vision.use_ij_pos_encoding = False
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    preset = lookup_preset(short_name, model_type="llm", variant="macOS")
    config = export_pipeline.ExportConfig.from_preset(preset, **options)
    if hf_model_id is not None:
        # A local snapshot directory or a mirror id in place of the preset's hub id.
        config = dataclasses.replace(config, hf_model_id=hf_model_id)
    return export_pipeline.resolve_model(config)


def test_1_5_preset_resolves_at_131072(monkeypatch):
    resolved = _resolve(monkeypatch, "muse-glimmer-1.5-30b")
    assert resolved.config.hf_model_id == "meta-models/Muse-Glimmer-1.5-30B"
    assert resolved.config.compression == "4bit"
    assert resolved.model_class is MuseGlimmerForCausalLM
    assert resolved.max_context_length == 131072
    assert resolved.hf_config.max_position_embeddings == 131072  # capped from 1048576


def test_1_5_preset_refuses_the_1_0_drafter(monkeypatch):
    with pytest.raises(ValueError, match="does not apply to a Muse Glimmer 1.5 checkpoint"):
        _resolve(monkeypatch, "muse-glimmer-1.5-30b", with_drafter=True)


def test_1_0_preset_keeps_its_drafter(monkeypatch):
    resolved = _resolve(monkeypatch, "muse-glimmer-30b", checkpoint_1_5=False, with_drafter=True)
    assert resolved.entry.drafter_model_id == "meta-models/Muse-Glimmer-30B-assistant"


@pytest.mark.parametrize("flag, refused", [(True, True), (False, False), (None, False)])
def test_drafter_reason_reads_the_vision_flag(flag, refused):
    vision = {} if flag is None else {"use_ij_pos_encoding": flag}
    reason = _muse_glimmer_drafter_unsupported(type("Cfg", (), {"vision_config": vision})())
    assert (reason is not None) is refused


@pytest.mark.parametrize(
    "hf_model_id",
    [
        "/cache/hub/models--meta-models--Muse-Glimmer-30B/snapshots/0123abcd",
        "/mirrors/Muse-Glimmer-30B-copy",
    ],
)
def test_1_0_drafter_is_kept_for_a_local_or_mirror_id(monkeypatch, hf_model_id):
    # The gate reads the checkpoint's config, so the id it was loaded under does not matter.
    resolved = _resolve(
        monkeypatch,
        "muse-glimmer-30b",
        checkpoint_1_5=False,
        with_drafter=True,
        hf_model_id=hf_model_id,
    )
    assert resolved.config.hf_model_id == hf_model_id
    assert resolved.entry.drafter_model_id == "meta-models/Muse-Glimmer-30B-assistant"


@pytest.mark.parametrize(
    "hf_model_id",
    [
        "/cache/hub/models--meta-models--Muse-Glimmer-30B/snapshots/fedcba98",
        "/mirrors/Muse-Glimmer-30B-copy",
    ],
)
def test_1_5_checkpoint_refuses_the_1_0_drafter_under_a_1_0_looking_id(monkeypatch, hf_model_id):
    with pytest.raises(ValueError, match="does not apply to a Muse Glimmer 1.5 checkpoint"):
        _resolve(monkeypatch, "muse-glimmer-1.5-30b", with_drafter=True, hf_model_id=hf_model_id)
