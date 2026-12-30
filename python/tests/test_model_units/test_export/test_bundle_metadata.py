# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""LLM bundle metadata_version contract: 0.4 (with language.ngram_hash) for n-gram hash bundles,
0.3 (with max_batch_size) for batched bundles, 0.2 for everything else."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from coreai_models._constants import (
    METADATA_VERSION,
    METADATA_VERSION_BATCHED,
    METADATA_VERSION_NGRAM_HASH,
)
from coreai_models.export import paths
from coreai_models.export.bundle import _write_metadata, staged_bundle_dir
from coreai_models.export.paths import default_export_dir, find_repo_root


def test_llm_writer_defaults_to_0_2(tmp_path: Path) -> None:
    """Omitted max_batch_size => single-sequence => 0.2 schema."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    _write_metadata(tmp_path, "org/model", cfg, "4bit", "model")
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["metadata_version"] == "0.2"


def test_llm_writer_omits_max_batch_size_when_single_sequence(tmp_path: Path) -> None:
    """A 0.2 bundle does not carry max_batch_size, keeping its output byte-identical."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    _write_metadata(tmp_path, "org/model", cfg, "4bit", "model")
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert "max_batch_size" not in meta["language"]


def test_llm_writer_emits_0_3_when_batched(tmp_path: Path) -> None:
    """A dynamic-batch export (max_batch_size > 1) stamps the 0.3 schema."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    _write_metadata(tmp_path, "org/model", cfg, "4bit", "model", max_batch_size=8)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["metadata_version"] == "0.3"


@pytest.mark.parametrize("max_batch_size", [1, 8])
def test_llm_writer_emits_0_4_with_ngram_hash(tmp_path: Path, max_batch_size: int) -> None:
    """A bundle whose ``language`` has ``ngram_hash`` (Qwen4) stamps the 0.4 schema."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    extra = {"ngram_hash": {"n_heads": 2}}
    _write_metadata(
        tmp_path,
        "org/model",
        cfg,
        "4bit",
        "model",
        max_batch_size=max_batch_size,
        extra_language=extra,
    )
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["metadata_version"] == "0.4"


def test_llm_writer_stamps_max_batch_size_when_batched(tmp_path: Path) -> None:
    """A batched export records its max batch so the runtime can reject larger requests."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    _write_metadata(tmp_path, "org/model", cfg, "4bit", "model", max_batch_size=8)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["language"]["max_batch_size"] == 8


def test_llm_writer_adds_extra_language_fields(tmp_path: Path) -> None:
    """Model-specific ``language`` fields (``ModelEntry.language_metadata``) sit beside the
    standard ones."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    extra = {"latent_reasoning": {"decoder_inputs": "ids_or_latent"}}
    _write_metadata(tmp_path, "org/model", cfg, "4bit", "model", extra_language=extra)
    language = json.loads((tmp_path / "metadata.json").read_text())["language"]
    assert language["latent_reasoning"] == {"decoder_inputs": "ids_or_latent"}
    assert language["vocab_size"] == 256
    assert language["max_context_length"] == 4096


def test_llm_writer_rejects_extra_language_overriding_standard_fields(tmp_path: Path) -> None:
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    with pytest.raises(ValueError, match="vocab_size"):
        _write_metadata(
            tmp_path, "org/model", cfg, "4bit", "model", extra_language={"vocab_size": 1}
        )


def test_llm_writer_rejects_extra_language_max_batch_size_when_single_sequence(
    tmp_path: Path,
) -> None:
    """``max_batch_size`` is reserved even when an unbatched bundle omits it."""
    cfg = SimpleNamespace(vocab_size=256, max_position_embeddings=4096)
    with pytest.raises(ValueError, match="max_batch_size"):
        _write_metadata(
            tmp_path, "org/model", cfg, "4bit", "model", extra_language={"max_batch_size": 4}
        )


def test_version_constants() -> None:
    """The default schema is 0.2; batched LLM bundles use 0.3; n-gram hash bundles 0.4."""
    assert METADATA_VERSION == "0.2"
    assert METADATA_VERSION_BATCHED == "0.3"
    assert METADATA_VERSION_NGRAM_HASH == "0.4"


def test_other_bundle_kinds_stay_on_0_2() -> None:
    """Conditional versioning leaves diffusion (and the other kinds) on 0.2."""
    from coreai_models.diffusion.pipeline import METADATA_VERSION as DIFFUSION_VERSION

    assert DIFFUSION_VERSION == "0.2"


def _fake_pipe(neural_engine: bool) -> tuple[object, str]:
    """A pipe for the type the exporter pairs with ``neural_engine``: only Sana Sprint has a
    Neural Engine build."""
    if not neural_engine:
        pipe = SimpleNamespace(
            vae=SimpleNamespace(config=SimpleNamespace(block_out_channels=[1, 2, 3, 4])),
            transformer=SimpleNamespace(config=SimpleNamespace()),
        )
        return pipe, "flux2"

    from diffusers import SanaSprintPipeline

    class FakeSanaPipe:
        # `_build_sana_sprint_config` reads the real pipeline's call defaults.
        __call__ = SanaSprintPipeline.__call__
        vae = SimpleNamespace(
            config=SimpleNamespace(encoder_block_out_channels=[1, 2, 3, 4, 5, 6], scaling_factor=1)
        )
        transformer = SimpleNamespace(config=SimpleNamespace(sample_size=32))
        tokenizer = SimpleNamespace(encode=lambda text: [0] * 8)

    return FakeSanaPipe(), "sana_sprint"


def _write_diffusion_metadata(out: Path, assets: list[str], *, neural_engine: bool) -> dict:
    """Write a diffusion manifest for empty ``<name>.aimodel`` assets."""
    from coreai_models.diffusion.pipeline import _write_metadata_json

    exported = {}
    for name in assets:
        (out / f"{name}.aimodel").mkdir(exist_ok=True)
        exported[name] = str(out / f"{name}.aimodel")
    pipe, pipeline_type = _fake_pipe(neural_engine)
    _write_metadata_json(
        pipe, "m", pipeline_type, out, "none", exported, neural_engine=neural_engine
    )
    return json.loads((out / "metadata.json").read_text())["diffusion"]


def test_diffusion_lists_the_compute_unit_of_every_asset(tmp_path: Path) -> None:
    gpu = _write_diffusion_metadata(tmp_path, ["transformer", "text_encoder"], neural_engine=False)
    assert gpu["compute_units"] == {"transformer": ["gpu"], "text_encoder": ["gpu"]}

    ne = tmp_path / "ne"
    ne.mkdir()
    units = _write_diffusion_metadata(ne, ["transformer", "vae_decoder"], neural_engine=True)
    assert units["type"] == "sana-sprint"
    assert units["compute_units"] == {
        "transformer": ["neural_engine"],
        "vae_decoder": ["neural_engine"],
    }


def test_partial_diffusion_export_stamps_every_merged_asset_with_its_unit(tmp_path: Path) -> None:
    """The merged asset list takes this run's unit, as the whole directory shares one: the
    Neural Engine build writes to its own ``<model>-ios/`` directory."""
    _write_diffusion_metadata(tmp_path, ["transformer", "vae_decoder"], neural_engine=True)
    units = _write_diffusion_metadata(tmp_path, ["transformer"], neural_engine=True)
    assert units["compute_units"] == {
        "transformer": ["neural_engine"],
        "vae_decoder": ["neural_engine"],
    }


def test_find_repo_root_is_the_checkout_above_the_package():
    import coreai_models

    root = find_repo_root()
    assert root is not None
    assert (root / "pyproject.toml").exists() and (root / "python").is_dir()
    assert Path(coreai_models.__file__).resolve().is_relative_to(root)


def test_find_repo_root_is_none_outside_a_checkout(tmp_path, monkeypatch):
    """Installed outside a checkout, the walk reaches the filesystem root and returns None."""
    package = tmp_path / "site-packages" / "coreai_models" / "export"
    package.mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(package / "paths.py"))
    assert find_repo_root() is None
    assert default_export_dir() == Path("exports")


def test_find_repo_root_needs_a_python_directory(tmp_path, monkeypatch):
    """A ``pyproject.toml`` without a ``python/`` directory beside it is not the root."""
    package = tmp_path / "site-packages" / "coreai_models" / "export"
    package.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "site-packages" / "pyproject.toml").write_text("")
    (tmp_path / "site-packages" / "python").write_text("")  # a file, not a directory
    monkeypatch.setattr(paths, "__file__", str(package / "paths.py"))
    assert find_repo_root() is None
    (tmp_path / "python").mkdir()
    assert find_repo_root() == tmp_path.resolve()
    assert default_export_dir() == tmp_path.resolve() / "exports"


def _bundle(path: Path, text: str) -> None:
    path.mkdir()
    (path / "metadata.json").write_text(text)


def test_staged_bundle_dir_replaces_the_bundle_once_metadata_is_written(tmp_path):
    out = tmp_path / "exports" / "bundle"
    with staged_bundle_dir(out) as staged:
        assert staged.parent == out.parent and staged != out and not out.exists()
        (staged / "metadata.json").write_text("new")
    assert (out / "metadata.json").read_text() == "new"
    with pytest.raises(FileExistsError, match="--overwrite"), staged_bundle_dir(out):
        pass
    with staged_bundle_dir(out, overwrite=True) as staged:
        (staged / "metadata.json").write_text("newer")
    assert (out / "metadata.json").read_text() == "newer"
    assert sorted(p.name for p in out.parent.iterdir()) == [".bundle.lock", "bundle"]


def test_staged_bundle_dir_keeps_the_old_bundle_when_the_export_fails(tmp_path):
    out = tmp_path / "bundle"
    _bundle(out, "old")
    with pytest.raises(KeyboardInterrupt), staged_bundle_dir(out, overwrite=True) as staged:
        (staged / "model.aimodel").write_text("partial")
        raise KeyboardInterrupt
    with (
        pytest.raises(RuntimeError, match="no metadata.json"),
        staged_bundle_dir(out, overwrite=True) as staged,
    ):
        (staged / "model.aimodel").write_text("partial")
    assert sorted(p.name for p in out.iterdir()) == ["metadata.json"]
    assert (out / "metadata.json").read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bundle.lock", "bundle"]


def test_staged_bundle_dir_rolls_back_when_the_swap_fails(tmp_path, monkeypatch):
    """A failed rename of the staged bundle puts the previous bundle back."""
    from coreai_models.export import bundle

    out = tmp_path / "bundle"
    _bundle(out, "old")
    real_replace = os.replace

    def replace(src, dst):
        if Path(src).name.startswith(".bundle.partial-"):
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(bundle.os, "replace", replace)
    with pytest.raises(OSError, match="disk full"), staged_bundle_dir(out, overwrite=True) as s:
        (s / "metadata.json").write_text("new")
    assert (out / "metadata.json").read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bundle.lock", "bundle"]


def test_staged_bundle_dir_names_the_old_bundle_when_the_rollback_fails(tmp_path, monkeypatch):
    """When the rollback also fails, the error says where the previous bundle is."""
    from coreai_models.export import bundle

    out = tmp_path / "bundle"
    _bundle(out, "old")
    real_replace = os.replace

    def replace(src, dst):
        if Path(src).name.startswith(".bundle.partial-") or Path(dst) == out:
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(bundle.os, "replace", replace)
    with (
        pytest.raises(RuntimeError, match=r"previous bundle left at .*\.bundle\.old-") as info,
        staged_bundle_dir(out, overwrite=True) as staged,
    ):
        (staged / "metadata.json").write_text("new")
    assert isinstance(info.value.__cause__, OSError)
    (left,) = tmp_path.glob(".bundle.old-*")
    assert (left / "metadata.json").read_text() == "old"


def test_staged_bundle_dir_clears_leftovers_of_an_interrupted_export(tmp_path):
    """Staged directories left by a killed export are removed on the next run."""
    out = tmp_path / "bundle"
    _bundle(out, "old")
    stale = tmp_path / ".bundle.partial-dead0000"
    stale.mkdir()
    (stale / "model.aimodel").write_text("partial")
    with staged_bundle_dir(out, overwrite=True) as staged:
        (staged / "metadata.json").write_text("new")
    assert (out / "metadata.json").read_text() == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bundle.lock", "bundle"]


def test_staged_bundle_dir_restores_a_bundle_stranded_by_an_interrupted_swap(tmp_path):
    """If a kill left only ``.<name>.old-*``, it is moved back before the export starts."""
    out = tmp_path / "bundle"
    _bundle(tmp_path / ".bundle.old-dead0000", "old")
    with pytest.raises(FileExistsError, match="--overwrite"), staged_bundle_dir(out):
        pass
    assert (out / "metadata.json").read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bundle.lock", "bundle"]


def test_staged_bundle_dir_rejects_an_overlapping_export(tmp_path):
    out = tmp_path / "bundle"
    lock_path = out.with_name(".bundle.lock")
    ready = tmp_path / "ready"
    release = tmp_path / "release"

    code = """
import fcntl
import pathlib
import sys
lock = open(sys.argv[1], "a+")
ready = pathlib.Path(sys.argv[2])
fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
print("ready", flush=True)
pathlib.Path(sys.argv[3]).read_text()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(lock_path), str(ready), str(release)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        with (
            pytest.raises(FileExistsError, match="export already in progress"),
            staged_bundle_dir(out),
        ):
            pass
    finally:
        release.write_text("done")
        process.wait(timeout=5)
