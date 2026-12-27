# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``coreai.llm.export`` and the LLM presets that export through their own script.

Config resolution only: nothing here downloads weights or runs an export.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from coreai_models.llm import export as llm_export
from coreai_models.model_registry import LLM_PRESETS, ModelPreset, _preset_to_export_args

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _name_args(preset: ModelPreset) -> list[str]:
    return [preset.short_name, "--platform", preset.variant or "macOS"]


@pytest.mark.parametrize(
    "to_args",
    [_name_args, _preset_to_export_args, lambda preset: [*_name_args(preset), "--dry-run"]],
    ids=["short-name", "registry-args", "dry-run"],
)
@pytest.mark.parametrize(
    "preset", [p for p in LLM_PRESETS if p.export_script], ids=lambda p: p.short_name
)
def test_a_preset_with_its_own_script_is_skipped(monkeypatch, capsys, preset, to_args) -> None:
    """The command names the script and exits with 0, so a batch run goes on."""
    monkeypatch.setattr(llm_export, "export_model", lambda config: pytest.fail("exported"))
    monkeypatch.setattr("sys.argv", ["coreai.llm.export", *to_args(preset)])
    with pytest.raises(SystemExit) as exit_info:
        llm_export.main()
    assert exit_info.value.code == 0
    assert f"uv run {preset.export_script} --model {preset.hf_id}\n" in capsys.readouterr().out


@pytest.mark.parametrize("preset", LLM_PRESETS, ids=lambda p: f"{p.short_name}-{p.variant}")
def test_every_preset_resolves_or_names_a_script(preset: ModelPreset) -> None:
    if preset.export_script is not None:
        assert (_REPO_ROOT / preset.export_script).is_file()
        return
    config = llm_export._resolve_export_config(
        llm_export.build_parser().parse_args(_name_args(preset))
    )
    assert config.hf_model_id == preset.hf_id
