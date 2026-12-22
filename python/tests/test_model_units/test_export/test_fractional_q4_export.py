# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""fractional_q4 through the macOS export, on the local Core AI runtime: a tiny Muse Glimmer from a
packed checkpoint converts with every quantized module still 4-bit, matches float32 eager on the
trained weights past the window, and packs each 4-bit constant once. Needs ``coreai-torch``."""

from __future__ import annotations

import asyncio
import contextlib
import re
from types import SimpleNamespace
from unittest import mock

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
    from ._ir_digest import ir_digest, ir_text

    HAS_COREAI = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_COREAI = False

pytestmark = pytest.mark.skipif(not HAS_COREAI, reason="coreai-torch not available")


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


@pytest.fixture(scope="module")
def int4_export(tmp_path_factory):
    """One conversion of a tiny packed Muse Glimmer, shared by the tests: the checkpoint's tensors,
    the loaded model, the program, its IR digest, and the packed-constant count of each memo."""
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    root = tmp_path_factory.mktemp("int4_export")
    config = tiny_int4_config()
    tensors = save_tiny_int4_checkpoint(root / "checkpoint", config)
    with pytest.MonkeyPatch.context() as patch:
        model = load_int4_model(root / "checkpoint", patch, torch.float16)
    packed: list[int] = []
    real_memo = macos.packed_constant_memo

    @contextlib.contextmanager
    def spy(*args, **kwargs):
        with real_memo(*args, **kwargs) as memo:
            yield memo
            packed.append(len(memo))

    export_config = SimpleNamespace(
        max_context_length=config.max_position_embeddings, compute_precision="float16"
    )
    with mock.patch.object(macos, "packed_constant_memo", spy):
        program = export_macos_model(model, model.config, export_config)
    asset = root / "model.aimodel"
    program.save_asset(asset, rt.AIModelAssetMetadata())
    return SimpleNamespace(
        config=config,
        tensors=tensors,
        model=model,
        program=program,
        asset=asset,
        packed=packed,
        digest=ir_digest(asset / "main.mlirb"),
    )


def test_int4_export_stays_4_bit_in_the_ir(int4_export):
    _assert_weights_stay_4_bit(ir_text(int4_export.asset / "main.mlirb"), int4_export.config)


def test_int4_export_matches_float32_eager_past_the_window(int4_export):
    """Converted float16 against float32 eager on the trained (bfloat16) weights: a prompt of
    2 * window + 1 tokens, so the ring wraps twice, then three decode steps."""
    config = int4_export.config
    steps = swift_schedule([(2 * config.sliding_window + 1, 3)], ring=config.sliding_window)
    context = config.max_position_embeddings
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, config.vocab_size, (1, steps[-1].end), generator=generator).int()
    caches = muse_caches(int4_export.model, config, context, torch.float16)
    state = dict(zip(STATE_NAMES, caches, strict=True))
    got = asyncio.run(run_schedule_converted(int4_export.program, steps, {"input_ids": ids}, state))
    dense = dense_reference_model(int4_export.tensors, config, torch.bfloat16)
    want = run_schedule_eager(dense, ids, steps, muse_caches(dense, config, context, torch.float32))
    dense16 = dense_reference_model(int4_export.tensors, config, torch.bfloat16).half()
    want16 = run_schedule_eager(
        dense16, ids, steps, muse_caches(dense16, config, context, torch.float16)
    )
    assert_within_float16_drift(got, want, want16)


def test_int4_export_packs_each_4_bit_constant_once_with_the_same_ir(
    int4_export, monkeypatch, tmp_path
):
    """One packed copy per 4-bit weight for both entrypoints (``prefill`` shares ``main``'s), and
    the same IR as an export with the packing memo off."""
    assert int4_export.packed == [2 + 8 * int4_export.config.num_hidden_layers]
    monkeypatch.setattr(MuseGlimmerForCausalLM, "pack_prefill_constants_once", False)
    model = int4_export.model
    export_config = SimpleNamespace(
        max_context_length=int4_export.config.max_position_embeddings,
        compute_precision="float16",
    )
    program = export_macos_model(model, model.config, export_config)
    asset = tmp_path / "unpacked.aimodel"
    program.save_asset(asset, rt.AIModelAssetMetadata())
    assert ir_digest(asset / "main.mlirb") == int4_export.digest
