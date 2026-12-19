# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""fractional_q4 weights through the macOS export, run on the local Core AI runtime.

The 4-bit constants the converter emits must dequantize to the checkpoint's trained weights, and a
tiny Muse Glimmer loaded from a packed checkpoint must convert with every quantized module still
4-bit and match float32 eager on the trained weights past its sliding window and past 2048
positions. Needs ``coreai-torch``; skips without it.
"""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    PREFILL_GRAPH_NAME,
    SLIDING_KEY_CACHE_NAME,
    SLIDING_VALUE_CACHE_NAME,
    VALUE_CACHE_NAME,
)

try:
    import coreai.runtime as rt

    from coreai_models.export.macos import export_macos_model, export_to_coreai
    from coreai_models.primitives.macos.fractional_q4 import (
        FRACTIONAL_Q4_GROUP_SIZE,
        FractionalQ4Linear,
        dequantize_fractional_q4,
        fractional_q4_buffers,
    )
    from tests._runner_infra.testing_utils import MACOS_27_KNOWN_ISSUE, skip_os_coreai_below_macos

    from ..test_models._tiny_muse_glimmer_int4 import (
        dense_reference_model,
        load_int4_model,
        quantize_fractional_q4,
        run_eager,
        save_tiny_int4_checkpoint,
        tiny_text_config,
        zero_caches,
    )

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


def _assert_weights_stay_4_bit(ir: str, text: dict) -> None:
    """Every imported module is one ui4 constant of its ``[N, K]`` shape, dequantized by
    ``blockwise_shift_scale``; no weight is a dense float16 constant; the token embedding is
    gathered from its dequantized 4-bit table."""
    constants = re.findall(
        r"coreai\.constant (dense_resource<[^>]+>) : tensor<(\d+)x(\d+)xui4>", ir
    )
    # Only the quantized data are ui4 constants of [N, K]. The per-block scale and minval are
    # [N, K / 256] constants of the buffers' dtype; the op is called with zero_point=None, so the
    # IR has no zero-point tensor and the fractional offset rides in minval.
    quantized = {
        (res, int(rows), int(cols))
        for res, rows, cols in constants
        if int(cols) >= FRACTIONAL_Q4_GROUP_SIZE
    }
    assert len(quantized) == 2 + 8 * text["num_hidden_layers"], sorted(quantized)
    weight_shapes = {(rows, cols) for _, rows, cols in quantized}
    dense_f16 = {
        (int(rows), int(cols))
        for rows, cols in re.findall(r"coreai\.constant [^\n]*: tensor<(\d+)x(\d+)xf16>", ir)
    }
    assert not dense_f16 & weight_shapes, sorted(dense_f16 & weight_shapes)
    vocab, hidden = text["vocab_size"], text["hidden_size"]
    assert (vocab, hidden) in weight_shapes
    table = f"tensor<{vocab}x{hidden}"
    dequant = rf"blockwise_shift_scale [^\n]*\({table}xui4>[^\n]*-> {table}xf16>"
    assert re.search(dequant, ir), "the token embedding is not dequantized from 4 bits"
    assert re.search(rf"gather_nd %\d+ at [^\n]*\({table}xf16>", ir), "no embedding gather"


@pytest.mark.parametrize("block_size", [256, 32])
def test_emitted_constant_dequantizes_to_the_trained_weights(tmp_path: Path, block_size: int):
    """The converter emits a ui4 ``blockwise_shift_scale`` constant, and the runtime dequantizes
    it to the trained weight within float16 rounding. The one-hot input reads the weight back
    exactly: ``x @ W.T`` with ``x = I`` is ``W.T``. Block 32 replicates each group's scale and
    offset, and must read back the same values."""
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    torch.manual_seed(0)
    out_features, in_features = 64, 512
    weight = torch.randn(out_features, in_features) * 0.05
    weight[0, :256] = 0.0
    weight[1, 256:] = -0.03
    packed, scale, offset = quantize_fractional_q4(weight)

    layer = FractionalQ4Linear(in_features, out_features, block_size=block_size)
    codes, block_scale, minval = fractional_q4_buffers(
        packed, scale, offset, torch.float16, block_size
    )
    layer.load_state_dict({"quantized_data": codes, "scale": block_scale, "minval": minval})
    layer.eval()

    x = torch.eye(in_features, dtype=torch.float16).unsqueeze(0)
    program = export_to_coreai(
        layer, {"x": x}, input_names=("x",), output_names=("y",), state_names=()
    )
    asset_path = tmp_path / "linear.aimodel"
    asset = program.save_asset(asset_path, rt.AIModelAssetMetadata())
    ir = _ir_text(asset_path / "main.mlirb")
    assert "blockwise_shift_scale" in ir
    assert "xui4>" in ir

    async def run() -> np.ndarray:
        async with asset.executable() as model:
            function = model.load_function(MAIN_GRAPH_NAME)
            outputs = await function({"x": rt.NDArray(data=x.contiguous())})
            return outputs["y"].numpy().copy()

    runtime_weight = torch.from_numpy(asyncio.run(run())[0].astype(np.float32)).T
    trained = dequantize_fractional_q4(packed, scale, offset).float()
    minval_full = (offset.float() * scale.float()).repeat_interleave(
        FRACTIONAL_Q4_GROUP_SIZE, dim=1
    )
    bound = 2.0**-10 * minval_full.abs() + 2.0**-8 * trained.abs() + 2.0**-24
    assert torch.isfinite(runtime_weight).all()
    assert ((runtime_weight - trained).abs() <= bound).all()
    assert torch.equal(runtime_weight[0, :256], torch.zeros(256))


def _inputs(input_ids: torch.Tensor, seq_len: int) -> dict:
    return {
        "input_ids": rt.NDArray(data=input_ids.contiguous()),
        "position_ids": rt.NDArray(data=torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)),
    }


async def _run_converted(program, ids: torch.Tensor, config, chunk: int) -> np.ndarray:
    """Prefill ``ids[:, :-1]`` through ``prefill`` in ring-aligned chunks, then decode the last
    token through ``main``; return its logits."""
    names = (KEY_CACHE_NAME, VALUE_CACHE_NAME, SLIDING_KEY_CACHE_NAME, SLIDING_VALUE_CACHE_NAME)
    caches = zero_caches(config, torch.float16)
    state = {name: rt.NDArray(data=c) for name, c in zip(names, caches, strict=True)}
    prompt = ids.shape[1] - 1
    with tempfile.TemporaryDirectory() as tmp:
        asset = program.save_asset(Path(tmp) / "model.aimodel", rt.AIModelAssetMetadata())
        async with asset.executable() as model:
            prefill = model.load_function(PREFILL_GRAPH_NAME)
            main = model.load_function(MAIN_GRAPH_NAME)
            for start in range(0, prompt, chunk):
                await prefill(_inputs(ids[:, start : start + chunk], start + chunk), state=state)
            outputs = await main(_inputs(ids[:, prompt:], prompt + 1), state=state)
            return outputs["logits"].numpy().copy()


def test_tiny_muse_int4_converts_and_matches_float32_eager_past_2048(tmp_path: Path, monkeypatch):
    """Long context: a 2-layer Muse Glimmer (one sliding, one global layer) from a packed
    checkpoint at a 4096-token context, exported in float16, against float32 eager on the trained
    (bfloat16) weights. 66 prefill chunks of 32 tokens (the 32-token sliding ring wraps 65 times),
    then one decode step at position 2112, past 2048. The converted IR must keep every quantized
    module as a ui4 constant, and the logits must be finite and close."""
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    context = 4096
    tensors = save_tiny_int4_checkpoint(tmp_path / "checkpoint", max_position_embeddings=context)
    model = load_int4_model(tmp_path / "checkpoint", monkeypatch, torch.float16)
    text = tiny_text_config(max_position_embeddings=context)
    window = text["sliding_window"]
    # Whole chunks, so the last prefill chunk ends before the decode token.
    prompt = 66 * window
    assert prompt > 2048 and prompt % window == 0
    ids = torch.randint(
        1,
        text["vocab_size"],
        (1, prompt + 1),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(0),
    )
    export_config = SimpleNamespace(
        max_context_length=text["max_position_embeddings"], compute_precision="float16"
    )
    program = export_macos_model(model, model.config, export_config)
    asset_path = tmp_path / "model.aimodel"
    program.save_asset(asset_path, rt.AIModelAssetMetadata())
    _assert_weights_stay_4_bit(_ir_text(asset_path / "main.mlirb"), text)
    converted = asyncio.run(_run_converted(program, ids, model.config, window))

    expected = run_eager(
        dense_reference_model(tensors, text, torch.bfloat16), ids, torch.float32, window
    )
    converted_logits = torch.from_numpy(converted.astype(np.float32)).reshape(expected.shape)
    assert torch.isfinite(converted_logits).all()
    torch.testing.assert_close(converted_logits, expected.float(), atol=1e-2, rtol=1e-2)
