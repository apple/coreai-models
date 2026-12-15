# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the macOS export's packing memo, and for the weight digest it reports.

The memo packs each sub-byte constant once across the ``main`` and ``prefill`` entrypoints; the
stream-weights export turns it on (``pack_once``). These tests export a 4 MB 4-bit Linear, with both
entrypoints, through ``export_to_coreai`` with the memo on and off, and require the same IR. They
also export a tiny graph-mode int4 Qwen3 with a prefill entrypoint, which the memo once broke: the
prefill's state dict holds packed tensors from the decode pass. They need ``coreai-torch`` and
``coreai-opt``, and skip without them.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ._ir_digest import ir_digest

try:
    import coreai.runtime as rt
    from coreai_opt.base_model_compressor import ExportBackend
    from coreai_opt.quantization import Quantizer, QuantizerConfig
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    import coreai_models.export.macos as macos
    from coreai_models.export.compression import quantize_for_export
    from coreai_models.export.externalize import patch_model_for_externalization
    from coreai_models.export.macos import (
        export_macos_model,
        export_to_coreai,
        packed_constant_memo,
    )
    from coreai_models.export.presets import _INT4_WEIGHT_ONLY_CONFIG_BASE
    from coreai_models.models.macos.qwen3 import Qwen3ForCausalLM

    HAS_TOOLCHAIN = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_TOOLCHAIN = False

pytestmark = pytest.mark.skipif(not HAS_TOOLCHAIN, reason="coreai-torch/coreai-opt not available")

#: A 4 MB bf16 weight: 2048 x 1024 elements.
OUT_FEATURES, IN_FEATURES = 2048, 1024

_INT4_BLOCK_32 = {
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


class _Linear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def _quantized_linear() -> tuple[torch.nn.Module, torch.Tensor]:
    """The Linear with its weight quantized to 4 bits, as an export would see it."""
    torch.manual_seed(0)
    model = _Linear().eval()
    x = torch.zeros(1, 4, IN_FEATURES, dtype=torch.bfloat16)
    quantizer = Quantizer(model, QuantizerConfig.from_dict({"quantization_config": _INT4_BLOCK_32}))
    prepared = quantizer.prepare(example_inputs=(x,))
    finalized = quantizer.finalize(prepared, backend=ExportBackend.CoreAI)
    return finalized.eval(), x


def _export(
    model: torch.nn.Module,
    x: torch.Tensor,
    out: Path,
    digest_path: str | None = None,
    pack_once: bool = False,
) -> Path:
    """Export ``model`` with ``main`` and ``prefill`` entrypoints; return its ``main.mlirb``."""
    program = export_to_coreai(
        model,
        {"x": x},
        input_names=("x",),
        output_names=("y",),
        state_names=(),
        export_prefill_graph=True,
        prefill_input_names=("x",),
        digest_path=digest_path,
        pack_once=pack_once,
    )
    asset = out / "m.aimodel"
    program.save_asset(asset, rt.AIModelAssetMetadata())
    return asset / "main.mlirb"


def test_packing_memo_two_entrypoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The memo leaves the IR unchanged, holds one entry per packed weight during the export,
    is empty after its context, and removes its patch."""
    model, x = _quantized_linear()
    classes = macos._subbyte_classes()
    assert classes is not None, "the memo needs the tested coreai-torch version"
    originals = {cls: vars(cls).get("from_unpacked") for cls in classes}
    seen: dict[str, int] = {}
    real_memo = macos.packed_constant_memo

    @contextlib.contextmanager
    def spy(*args, **kwargs):
        with real_memo(*args, **kwargs) as memo:
            yield memo
            seen["during"] = len(memo)
        seen["after"] = len(memo)

    monkeypatch.setattr(macos, "packed_constant_memo", spy)
    with_memo_digest = tmp_path / "with_memo.json"
    with_memo = _export(model, x, tmp_path / "with_memo", str(with_memo_digest), pack_once=True)
    assert seen == {"during": 1, "after": 0}

    monkeypatch.setattr(macos, "packed_constant_memo", real_memo)
    without_memo_digest = tmp_path / "without_memo.json"
    without_memo = _export(model, x, tmp_path / "without_memo", str(without_memo_digest))

    assert ir_digest(with_memo) == ir_digest(without_memo)
    assert (
        json.loads(with_memo_digest.read_text())["weight_digest"]
        == json.loads(without_memo_digest.read_text())["weight_digest"]
    )

    # The memo's patch is gone after the export.
    for cls, original in originals.items():
        assert vars(cls).get("from_unpacked") is original


def test_packing_memo_required_raises_when_untested(tmp_path: Path, monkeypatch):
    """A stream-weights export refuses to run unmemoized: it would pack every weight twice."""
    model, x = _quantized_linear()
    monkeypatch.setattr(macos, "_subbyte_classes", lambda: None)
    with pytest.raises(RuntimeError, match="packing memo is required"):
        _export(model, x, tmp_path / "unmemoized", pack_once=True)


def test_packing_memo_passes_sub_byte_inputs_through():
    """A packed tensor from an earlier pass is packed as coreai_torch does, with no memo key."""
    from coreai_torch._compression.utils import UintxTensor

    buffer = torch.randint(0, 16, (64, 32), dtype=torch.uint8)
    packed = UintxTensor.from_unpacked(buffer, 4)
    with packed_constant_memo(required=True) as memo:
        again = UintxTensor.from_unpacked(packed, 4)
        assert not memo
    assert again.tensor_shape == packed.tensor_shape
    assert torch.equal(again.elem, packed.elem)


def _tiny_qwen3_graph_int4():
    """A tiny Qwen3 with graph-mode 4-bit weights, flattened, ready for export_macos_model."""
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).to(torch.float16).eval()
    patch_model_for_externalization(model)
    qconfig = {"execution_mode": "graph", **_INT4_WEIGHT_ONLY_CONFIG_BASE}
    quantized = quantize_for_export(model, config, torch.float16, qconfig)
    return model, quantized, config


@pytest.mark.parametrize("stream_weights", [False, True])
def test_graph_int4_with_prefill_exports(stream_weights: bool):
    """A graph-mode int4 model with a prefill entrypoint exports, with or without the memo.

    The flattened prefill reuses the decode pass's state dict, which already holds packed
    tensors. With the memo on, those were once read for a data pointer and the export failed.
    """
    model, quantized, config = _tiny_qwen3_graph_int4()
    export_config = SimpleNamespace(
        max_context_length=256, compute_precision="float16", stream_weights=stream_weights
    )
    program = export_macos_model(quantized, config, export_config, externalized_model=model)
    assert program is not None


def test_packing_memo_shares_and_clears():
    """Within the context one buffer packs once; after it the memo is empty and unpatched."""
    from coreai_torch._compression.utils import UintxTensor

    buffer = torch.randint(0, 16, (64, 32), dtype=torch.uint8)
    original = vars(UintxTensor).get("from_unpacked")
    with packed_constant_memo(required=True) as memo:
        first = UintxTensor.from_unpacked(buffer, 4)
        assert UintxTensor.from_unpacked(buffer, 4) is first
        assert len(memo) == 1
    assert not memo
    assert vars(UintxTensor).get("from_unpacked") is original
    assert UintxTensor.from_unpacked(buffer, 4) is not first
