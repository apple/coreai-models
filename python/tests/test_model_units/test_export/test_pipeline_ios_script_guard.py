# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Standalone iOS export scripts resolve for eager runners but are refused by export_model."""

from types import SimpleNamespace

import pytest

from coreai_models.export import pipeline as export_pipeline


def test_ios_export_script_resolves_but_export_model_refuses_before_loading(monkeypatch):
    """resolve_model allows standalone iOS script entries; export_model refuses them."""
    hf_config = SimpleNamespace(
        model_type="qwen3_5",
        text_config=SimpleNamespace(max_position_embeddings=4096),
    )
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)

    def _fail_build(*_, **__):
        raise AssertionError("build_model must not be called for standalone iOS export scripts")

    monkeypatch.setattr(export_pipeline, "build_model", _fail_build)

    config = export_pipeline.ExportConfig(
        hf_model_id="Qwen/Qwen3.5-0.8B",
        variant="iOS",
        compression="none",
    )
    resolved = export_pipeline.resolve_model(config)
    assert resolved.entry.ios_export_script is not None
    assert resolved.model_class is resolved.entry.ios_class

    with pytest.raises(ValueError, match="exports to iOS through its own script"):
        export_pipeline.export_model(config)
