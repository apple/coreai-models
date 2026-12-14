# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the stream-weights export: the loader it reaches, and its CLI plumbing."""

import functools
import sys
from pathlib import Path

import pytest
import torch

from coreai_models.export.pipeline import ExportConfig
from coreai_models.llm import export as llm_export
from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM

from ..test_models._tiny_qwen4 import save_tiny_qwen4_checkpoint


def test_stream_weights_is_macos_only():
    """The streaming loader is for the macOS export, so an iOS config with it is refused."""
    with pytest.raises(ValueError, match="stream_weights is macOS only"):
        ExportConfig(hf_model_id="x/y", variant="iOS", stream_weights=True)
    with pytest.raises(ValueError, match="export_digest is macOS only"):
        ExportConfig(hf_model_id="x/y", variant="iOS", export_digest="d.json")


def test_stream_weights_defaults_off():
    """Until it is measured, the streaming export is opt-in."""
    config = ExportConfig(hf_model_id="x/y")
    assert config.stream_weights is False
    assert config.export_digest is None


def test_stream_weights_reaches_the_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``build_model`` passes ``stream_weights`` to the Qwen4 loader, and only when it is set.

    The loader is stopped right after recording its keywords, so no weights are converted.
    """
    from coreai_models.export.pipeline import build_model, resolve_model

    checkpoint = tmp_path / "checkpoint"
    save_tiny_qwen4_checkpoint(checkpoint, dtype=torch.float16)
    loader = Qwen4ForCausalLM.from_hf_memory_efficient.__func__
    flags: list[bool] = []

    class _Stop(Exception):
        pass

    @functools.wraps(loader)
    def spy(cls, *args, **kwargs):
        flags.append(kwargs.get("stream_weights", False))
        raise _Stop

    monkeypatch.setattr(Qwen4ForCausalLM, "from_hf_memory_efficient", classmethod(spy))
    for stream in (True, False):
        config = ExportConfig(
            hf_model_id=str(checkpoint),
            variant="macOS",
            compression="none",
            stream_weights=stream,
            output_dir=str(tmp_path / "out"),
        )
        with pytest.raises(_Stop):
            build_model(resolve_model(config), str(tmp_path / f"temp_{stream}"))
    assert flags == [True, False]


def test_cli_flag_reaches_the_config():
    """``--stream-weights`` is parsed and carried into the ExportConfig. No digest flag."""
    args = llm_export.build_parser().parse_args(["qwen4-35b-a3b", "--stream-weights"])
    assert llm_export._resolve_export_config(args).stream_weights is True
    defaults = llm_export.build_parser().parse_args(["qwen4-35b-a3b"])
    config = llm_export._resolve_export_config(defaults)
    assert config.stream_weights is False
    assert config.export_digest is None
    with pytest.raises(SystemExit):
        llm_export.build_parser().parse_args(["qwen4-35b-a3b", "--export-digest", "d.json"])


def test_stream_weights_reexecs_once_with_small_malloc_cache(monkeypatch: pytest.MonkeyPatch):
    """The export re-runs with MallocLargeCache=0, once, and never when that is already decided."""
    execs: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        llm_export.os,
        "execve",
        lambda exe, argv, env: execs.append((exe, argv, env)),
    )
    monkeypatch.setattr(sys, "argv", ["coreai.llm.export", "qwen4-35b-a3b", "--stream-weights"])
    monkeypatch.delenv("MallocLargeCache", raising=False)
    monkeypatch.delenv(llm_export.REEXEC_GUARD_ENV, raising=False)

    llm_export._reexec_with_small_malloc_cache()
    assert len(execs) == 1
    exe, argv, env = execs[0]
    assert exe == sys.executable
    assert argv == [
        sys.executable,
        "-m",
        "coreai_models.llm.export",
        "qwen4-35b-a3b",
        "--stream-weights",
    ]
    assert env["MallocLargeCache"] == "0"
    assert env[llm_export.REEXEC_GUARD_ENV] == "1"

    # The re-executed process sees the guard and does not run again.
    monkeypatch.setenv(llm_export.REEXEC_GUARD_ENV, "1")
    llm_export._reexec_with_small_malloc_cache()
    assert len(execs) == 1

    # A user's own MallocLargeCache setting is respected.
    monkeypatch.delenv(llm_export.REEXEC_GUARD_ENV)
    monkeypatch.setenv("MallocLargeCache", "1")
    llm_export._reexec_with_small_malloc_cache()
    assert len(execs) == 1


def test_reexec_is_skipped_off_macos(monkeypatch: pytest.MonkeyPatch):
    """MallocLargeCache is libmalloc's, so a non-macOS host does not re-run the export."""
    execs: list[str] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(llm_export.os, "execve", lambda *args: execs.append("execve"))
    monkeypatch.delenv("MallocLargeCache", raising=False)
    monkeypatch.delenv(llm_export.REEXEC_GUARD_ENV, raising=False)
    llm_export._reexec_with_small_malloc_cache()
    assert execs == []


def test_main_reexecs_before_export_only_for_stream_weights(monkeypatch: pytest.MonkeyPatch):
    """``main()`` re-runs for ``--stream-weights`` before the export starts, and not otherwise."""
    events: list[str] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(llm_export.os, "execve", lambda *args: events.append("execve"))
    monkeypatch.setattr(
        llm_export, "export_model", lambda config: events.append("export") or "bundle"
    )
    monkeypatch.delenv("MallocLargeCache", raising=False)
    monkeypatch.delenv(llm_export.REEXEC_GUARD_ENV, raising=False)

    monkeypatch.setattr(sys, "argv", ["coreai.llm.export", "qwen4-35b-a3b", "--stream-weights"])
    llm_export.main()
    assert events == ["execve", "export"]

    events.clear()
    monkeypatch.setattr(sys, "argv", ["coreai.llm.export", "qwen4-35b-a3b"])
    llm_export.main()
    assert events == ["export"]
