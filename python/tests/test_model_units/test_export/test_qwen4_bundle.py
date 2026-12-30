# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The Qwen4 export's metadata, and the tokenizer that ships in its bundle.

The whole-bundle export is covered by ``test_qwen4_stream_weights_export.py``; this file checks
the pieces the Qwen4 entry adds on top: the asset metadata, the shipped 4-bit recipe, and reading
the tokenizer from a checkpoint's ``tokenizer`` subfolder.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from coreai_models import hub
from coreai_models.export import bundle as export_bundle

_REPO = Path(__file__).resolve().parents[4]
_SWITCH_LINEAR = "coreai_models.primitives.macos.switch.SwitchLinear"


def test_asset_metadata():
    """Every Qwen4 preset credits the checkpoint's author and license (Apache-2.0)."""
    from coreai_models.export.metadata import build_aimodel_metadata
    from coreai_models.model_registry import LLM_PRESETS

    hf_ids = {p.hf_id for p in LLM_PRESETS if p.family == "qwen4"}
    assert hf_ids == {"Qwen/Qwen4-35B-A3B"}
    for hf_id in hf_ids:
        metadata = build_aimodel_metadata(hf_id)
        assert metadata.author == "Qwen Team"
        assert metadata.license == "Apache-2.0"
        assert metadata.model_description.endswith(f"https://huggingface.co/{hf_id}")
        assert "dense attention" in metadata.model_description


def test_shipped_recipe_quantizes_experts_in_blocks_of_64():
    """``qwen4_cfg.yaml``: experts 4-bit in blocks of 64, the rest as its comments say."""
    recipe = yaml.safe_load((_REPO / "models/qwen4/qwen4_cfg.yaml").read_text())
    config = recipe["quantization_config"]
    weight = config["module_type_configs"][_SWITCH_LINEAR]["module_state_spec"]["weight"]
    assert weight["dtype"] in ("uint4", "int4")
    assert weight["granularity"]["block_size"] == [1, 1, 1, 64]


def _tokenizer_folder(folder: Path) -> Path:
    """A tokenizer saved on its own in ``folder`` (no config.json, as in a tokenizer subfolder)."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "hello": 1, "world": 2}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(folder)
    return folder


@pytest.mark.parametrize("parent", ["{home}", "~"])
def test_write_tokenizer_reads_a_local_subfolder(tmp_path: Path, monkeypatch, parent: str):
    """A checkpoint directory whose tokenizer sits in a subfolder: the tokenizer is written."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _tokenizer_folder(tmp_path / "checkpoint" / "tokenizer-compat")
    checkpoint = parent.format(home=tmp_path) + "/checkpoint"
    dest = tmp_path / "bundle" / "tokenizer"

    export_bundle.write_tokenizer(dest, checkpoint, subfolder="tokenizer-compat")

    assert (dest / "tokenizer.json").is_file()
    assert (dest / "tokenizer_config.json").is_file()


def test_write_tokenizer_downloads_only_the_subfolder(tmp_path: Path, monkeypatch):
    """A hub id: the snapshot is limited to the subfolder, and the tokenizer is read from it."""
    source = _tokenizer_folder(tmp_path / "snapshot" / "tokenizer-compat")
    calls: list[dict] = []

    class FakeBackend:
        def snapshot(self, repo_id, allow_patterns):
            calls.append({"repo_id": repo_id, "allow_patterns": allow_patterns})
            return str(source.parent)

    monkeypatch.setattr(hub, "get_backend", lambda name: FakeBackend())
    dest = tmp_path / "bundle" / "tokenizer"

    export_bundle.write_tokenizer(dest, "org/model", subfolder="tokenizer-compat")

    assert calls == [{"repo_id": "org/model", "allow_patterns": ["tokenizer-compat/*"]}]
    assert (dest / "tokenizer.json").is_file()
