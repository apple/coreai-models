# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Regression test for #469: a partial state write lost under the Neural Engine.

``WriteFirstRow`` reads row 0 of a ``[2, width]`` fp16 state, then writes ``x * 3``
into row 0 via ``mutable_slice_update``. With row 0 starting at ``5.0``, the first
call must read ``5.0``, a second call with the same state must read back ``3.0``,
and the caller's state row 0 must hold ``3.0``. Under the Neural Engine preference
the write is lost (the second call still reads ``5.0`` and the caller's row 0 stays
``5.0``) when the state's last axis is not a multiple of 64 bytes -- widths 16
and 48 in fp16 -- while width 64 (128 bytes) and the GPU preference keep it. The
Neural Engine guide asks for a contiguous, 64-byte-aligned last axis on model inputs
and outputs (``skills/skills/model-authoring/references/neural_engine_rules.md``);
states are not named there, but every state that loses the write breaks that
alignment. The failing cases are marked xfail with the ``uses_os_coreai()`` pattern
so CI stays green and they flip to XPASS when the runtime fix lands; the GPU and
width-64 cases are passing controls. fp16 only: the fp32 state crash from #469
stays out of this test.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._runner_infra.testing_utils import MACOS_27_KNOWN_ISSUE, uses_os_coreai

try:
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

    from coreai_models.export.macos import export_to_coreai
    from coreai_models.primitives._ops import mutable_slice_update

    HAS_TOOLCHAIN = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_TOOLCHAIN = False

pytestmark = pytest.mark.skipif(not HAS_TOOLCHAIN, reason="coreai runtime not available")

_XFAIL_REASON = (
    f"{MACOS_27_KNOWN_ISSUE}: #469 partial state write lost under the Neural Engine "
    "when the state's last axis is not a multiple of 64 bytes "
    "(see skills/skills/model-authoring/references/neural_engine_rules.md)"
)


class WriteFirstRow(torch.nn.Module):
    """Read row 0 of the state, then overwrite row 0 with ``x * 3``."""

    def forward(self, x: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        y = st.narrow(0, 0, 1) + 0
        begin = torch.tensor([0, 0], dtype=torch.int32)
        end = torch.tensor([1, st.shape[1]], dtype=torch.int32)
        mutable_slice_update(x=st, update=x * 3, begin=begin, end=end)
        return y


@pytest.fixture(scope="module")
def exported_models(tmp_path_factory: pytest.TempPathFactory) -> dict[int, Path]:
    """Export ``WriteFirstRow`` once per width; no model download needed."""
    paths: dict[int, Path] = {}
    for width in (16, 48, 64):
        x = torch.ones(1, width).half()
        st = torch.zeros(2, width).half()
        path = tmp_path_factory.mktemp(f"stateful_slice_update_{width}") / "m.aimodel"
        export_to_coreai(
            WriteFirstRow().eval(),
            reference_inputs={"x": x, "st": st},
            input_names=("x",),
            output_names=("y",),
            state_names=("st",),
        ).save_asset(path)
        paths[width] = path
    return paths


async def _run(path: Path, width: int, unit: ComputeUnitKind) -> tuple[float, float, float]:
    """Return (first read, second read, caller's row 0 after both calls)."""
    options = SpecializationOptions.from_preferred_compute_unit_kind(unit)
    model = await AIModel.load(path, specialization_options=options)
    fn = model.load_function("main")
    x = NDArray(np.ones((1, width), np.float16))
    # Row 0 starts at 5.0, not 0, so memory that happens to be zero cannot pass.
    initial = np.zeros((2, width), np.float16)
    initial[0] = 5
    state = NDArray(initial)
    first = (await fn({"x": x}, state={"st": state}))["y"].numpy()[0, 0]
    second = (await fn({"x": x}, state={"st": state}))["y"].numpy()[0, 0]
    return float(first), float(second), float(state.numpy()[0, 0])


def _cases() -> list:
    cases = []
    for width in (16, 48, 64):
        cases.append(pytest.param(width, "gpu", id=f"width{width}-gpu"))
        marks = (
            [
                pytest.mark.xfail(
                    HAS_TOOLCHAIN and uses_os_coreai(),
                    reason=_XFAIL_REASON,
                    strict=False,
                    raises=AssertionError,
                )
            ]
            if width != 64
            else []
        )
        cases.append(
            pytest.param(width, "neural_engine", marks=marks, id=f"width{width}-neural_engine")
        )
    return cases


@pytest.mark.parametrize(("width", "unit_name"), _cases())
def test_partial_state_write_survives_second_call(
    exported_models: dict[int, Path], width: int, unit_name: str
) -> None:
    """First read is 5.0; second read and caller's row 0 hold the write (3.0)."""
    if not SpecializationOptions.is_supported():
        pytest.skip("the Core AI runtime cannot run programs here")

    unit = ComputeUnitKind.gpu() if unit_name == "gpu" else ComputeUnitKind.neural_engine()
    got = asyncio.run(_run(exported_models[width], width, unit))
    assert got == (5.0, 3.0, 3.0), (
        f"width {width} on {unit_name}: (first read, second read, caller's row 0) = {got}, "
        "expected (5.0, 3.0, 3.0)"
    )
