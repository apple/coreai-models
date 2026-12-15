# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The stream-weights bundle is the same bundle as the default export.

``test_streaming_bundle_identical`` exports a tiny published-layout Qwen4 twice, once with
``stream_weights`` and once without, through the whole ``export_model`` pipeline with a real 4-bit
coreai-opt recipe. A spy on the loader checks that only the second export streams. The two bundles
must have the same IR digest and the same weight digest, equal ``metadata.json`` apart from the
compilation date, and byte-equal tokenizer files. The tokenizer is not downloaded: the tiny
checkpoint has none, so a fixed file stands in for it in both runs.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest
import torch

from coreai_models.export.pipeline import ExportConfig
from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM

from ..test_models._tiny_qwen4 import save_tiny_qwen4_checkpoint
from ._ir_digest import ir_digest

try:
    from coreai_models.export.pipeline import export_model

    HAS_TOOLCHAIN = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_TOOLCHAIN = False

#: A weight-only 4-bit recipe whose blocks fit the tiny model's 32-wide rows.
TINY_INT4 = {
    "execution_mode": "eager",
    "global_config": None,
    "module_type_configs": {
        "torch.nn.modules.linear.Linear": {
            "op_state_spec": {
                "weight": {
                    "dtype": "uint4",
                    "qscheme": "asymmetric",
                    "granularity": {"type": "per_block", "block_size": 32, "axis": 1},
                    "qformulation": "minval",
                }
            },
            "op_input_spec": None,
            "op_output_spec": None,
        }
    },
}

FAKE_TOKENIZER_FILE = '{"version": "1.0", "model": "tiny-test-tokenizer"}\n'


@pytest.mark.skipif(not HAS_TOOLCHAIN, reason="coreai-torch/coreai-opt not available")
def test_streaming_bundle_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The stream-weights export is the same bundle as the default export, digest for digest."""
    checkpoint = tmp_path / "checkpoint"
    save_tiny_qwen4_checkpoint(checkpoint, dtype=torch.float16)

    def fake_tokenizer(dest: Path, hf_model_id: str, backend="huggingface", subfolder=None):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "tokenizer.json").write_text(FAKE_TOKENIZER_FILE)

    monkeypatch.setattr("coreai_models.export.bundle.write_tokenizer", fake_tokenizer)
    loader_flags: list[bool] = []
    loader = Qwen4ForCausalLM.from_hf_memory_efficient.__func__

    @functools.wraps(loader)
    def spy(cls, *args, **kwargs):
        loader_flags.append(kwargs.get("stream_weights", False))
        return loader(cls, *args, **kwargs)

    monkeypatch.setattr(Qwen4ForCausalLM, "from_hf_memory_efficient", classmethod(spy))

    def export(name: str, stream_weights: bool) -> Path:
        config = ExportConfig(
            hf_model_id=str(checkpoint),
            variant="macOS",
            compression="tiny_int4",
            compression_config_object=TINY_INT4,
            compute_precision="float16",
            max_context_length=64,
            output_dir=str(tmp_path / name),
            output_name="tiny",
            stream_weights=stream_weights,
            export_digest=str(tmp_path / f"{name}_digest.json"),
        )
        return Path(export_model(config))

    default = export("default", stream_weights=False)
    low = export("low", stream_weights=True)
    assert loader_flags == [False, True]

    default_meta = json.loads((default / "metadata.json").read_text())
    low_meta = json.loads((low / "metadata.json").read_text())
    for meta in (default_meta, low_meta):
        del meta["compilation"]["date"]
    assert low_meta == default_meta

    assert (low / "tokenizer" / "tokenizer.json").read_bytes() == (
        default / "tokenizer" / "tokenizer.json"
    ).read_bytes()

    default_asset = default / "tiny.aimodel"
    low_asset = low / "tiny.aimodel"
    assert ir_digest(low_asset / "main.mlirb") == ir_digest(default_asset / "main.mlirb")
    assert (low_asset / "main.mlirb").stat().st_size == (
        default_asset / "main.mlirb"
    ).stat().st_size

    default_digest = json.loads((tmp_path / "default_digest.json").read_text())
    low_digest = json.loads((tmp_path / "low_digest.json").read_text())
    assert low_digest == default_digest
