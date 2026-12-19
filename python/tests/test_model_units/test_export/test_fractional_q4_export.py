# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""fractional_q4 through the macOS export, on the local Core AI runtime: a tiny Muse Glimmer from
a packed checkpoint converts with every quantized module still 4-bit and matches float32 eager on
the trained weights past 2048 positions. Needs ``coreai-torch``; skips without it."""

from __future__ import annotations

import asyncio
import contextlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

try:
    import coreai.runtime as rt

    import coreai_models.export.macos as macos
    from coreai_models.export.macos import export_macos_model
    from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
    from coreai_models.primitives.macos.fractional_q4 import FRACTIONAL_Q4_GROUP_SIZE
    from tests._runner_infra.testing_utils import MACOS_27_KNOWN_ISSUE, skip_os_coreai_below_macos

    from ..test_models._tiny_muse_glimmer import (
        STATE_NAMES,
        assert_within_float16_drift,
        dense_reference_model,
        load_int4_model,
        muse_caches,
        run_schedule_converted,
        run_schedule_eager,
        save_tiny_int4_checkpoint,
        swift_schedule,
        tiny_int4_config,
    )
    from ._ir_digest import ir_digest

    HAS_COREAI = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_COREAI = False

pytestmark = pytest.mark.skipif(not HAS_COREAI, reason="coreai-torch not available")


def _ir_text(mlirb: Path) -> str:
    from coreai._compiler._mlir_libs._coreaiIR._bindings.compiler import (
        load_module_from_bytecode,
    )
    from coreai.authoring.context import Context

    module = load_module_from_bytecode(context=Context()._mlir_context, path=mlirb)
    return module.operation.get_asm(large_elements_limit=16, enable_debug_info=False)


def _assert_weights_stay_4_bit(ir: str, config) -> None:  # type: ignore[no-untyped-def]
    """Every imported module is one ui4 ``[N, K]`` constant (its scale and minval are
    ``[N, K / 256]``), and the token embedding is dequantized from its 4-bit table."""
    constants = re.findall(
        r"coreai\.constant (dense_resource<[^>]+>) : tensor<(\d+)x(\d+)xui4>", ir
    )
    quantized = {
        (res, int(rows), int(cols))
        for res, rows, cols in constants
        if int(cols) >= FRACTIONAL_Q4_GROUP_SIZE
    }
    assert len(quantized) == 2 + 8 * config.num_hidden_layers, sorted(quantized)
    table = f"tensor<{config.vocab_size}x{config.hidden_size}"
    dequant = rf"blockwise_shift_scale [^\n]*\({table}xui4>[^\n]*-> {table}xf16>"
    assert re.search(dequant, ir), "the token embedding is not dequantized from 4 bits"


def test_tiny_muse_int4_converts_and_matches_float32_eager_past_2048(tmp_path: Path, monkeypatch):
    """Long context: [S, F] from a packed checkpoint, exported in float16, against float32 eager on
    the trained (bfloat16) weights: 66 ring-aligned prefill chunks, then a decode step at 2112."""
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    context = 4096
    config = tiny_int4_config(max_position_embeddings=context)
    tensors = save_tiny_int4_checkpoint(tmp_path / "checkpoint", config)
    model = load_int4_model(tmp_path / "checkpoint", monkeypatch, torch.float16)
    export_config = SimpleNamespace(max_context_length=context, compute_precision="float16")
    program = export_macos_model(model, model.config, export_config)
    program.save_asset(tmp_path / "model.aimodel", rt.AIModelAssetMetadata())
    _assert_weights_stay_4_bit(_ir_text(tmp_path / "model.aimodel" / "main.mlirb"), config)

    window = config.sliding_window
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, config.vocab_size, (1, 66 * window + 1), generator=generator).int()
    steps = swift_schedule([(ids.shape[1], 0)], ring=window)
    caches = muse_caches(model, config, context, torch.float16)
    state = dict(zip(STATE_NAMES, caches, strict=True))
    got = asyncio.run(run_schedule_converted(program, steps, {"input_ids": ids}, state))
    dense = dense_reference_model(tensors, config, torch.bfloat16)
    want = run_schedule_eager(dense, ids, steps, muse_caches(dense, config, context, torch.float32))
    dense16 = dense_reference_model(tensors, config, torch.bfloat16).half()
    want16 = run_schedule_eager(
        dense16, ids, steps, muse_caches(dense16, config, context, torch.float16)
    )
    assert_within_float16_drift(got, want, want16)


def test_tiny_muse_packs_each_4_bit_constant_once_with_the_same_ir(tmp_path: Path, monkeypatch):
    """Muse Glimmer exports its ``prefill`` entrypoint with the packing memo on: one packed copy
    per 4-bit weight for both entrypoints, and the same IR as an export without the memo."""
    config = tiny_int4_config(max_position_embeddings=256)
    save_tiny_int4_checkpoint(tmp_path / "checkpoint", config)
    model = load_int4_model(tmp_path / "checkpoint", monkeypatch, torch.float16)
    export_config = SimpleNamespace(max_context_length=256, compute_precision="float16")
    sizes: list[int] = []
    real_memo = macos.packed_constant_memo

    @contextlib.contextmanager
    def spy(*args, **kwargs):
        with real_memo(*args, **kwargs) as memo:
            yield memo
            sizes.append(len(memo))

    def export(name: str) -> str:
        asset = tmp_path / f"{name}.aimodel"
        program = export_macos_model(model, model.config, export_config)
        program.save_asset(asset, rt.AIModelAssetMetadata())
        return ir_digest(asset / "main.mlirb")

    monkeypatch.setattr(macos, "packed_constant_memo", spy)
    once = export("once")
    assert sizes == [2 + 8 * config.num_hidden_layers]
    monkeypatch.setattr(MuseGlimmerForCausalLM, "pack_prefill_constants_once", False)
    assert export("twice") == once
    assert len(sizes) == 1
