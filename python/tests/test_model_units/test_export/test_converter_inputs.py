# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``converter.add_function`` / ``export_stateless`` refuse one tensor passed for two inputs."""

import asyncio

import pytest
import torch

from coreai_models.converter import add_function, export_stateless, make_converter


class _Weighted(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + 2 * b


def _views(case: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Two distinct tensors over one buffer."""
    x = torch.ones(4)
    return {
        # Same start address: a check keyed on ``data_ptr()`` would reject these.
        "same_start": (x[:2], x[:2].reshape(2)),
        # Overlapping at an offset: a check keyed on the storage would reject these.
        "overlapping": (x[1:3], x[:2]),
        "disjoint": (x[:2], x[2:]),
    }[case]


def _used_placeholders(args: tuple[torch.Tensor, ...]) -> list[str]:
    graph = torch.export.export(_Weighted(), args).graph
    return [n.name for n in graph.nodes if n.op == "placeholder" and n.users]


def test_torch_export_merges_the_same_tensor():
    """The failure being guarded against: every use goes to one placeholder."""
    x = torch.ones(3)
    assert _used_placeholders((x, x)) == ["b"]


@pytest.mark.parametrize("case", ["same_start", "overlapping", "disjoint"])
def test_torch_export_keeps_views_separate(case):
    """Distinct tensors over one buffer are not merged, so the helpers accept them."""
    assert _used_placeholders(_views(case)) == ["a", "b"]


def test_helpers_reject_the_same_tensor():
    x = torch.ones(4)
    with pytest.raises(ValueError, match="'a' and 'b' are the same tensor"):
        add_function(make_converter(), "main", _Weighted(), (x, x), ("a", "b"), ("y",))
    with pytest.raises(ValueError, match="are the same tensor"):
        export_stateless(_Weighted(), (x, x), ("a", "b"), ("y",))


def test_add_function_accepts_separate_inputs():
    converter = make_converter()
    add_function(converter, "main", _Weighted(), (torch.ones(3), torch.ones(3)), ("a", "b"), ("y",))
    assert converter.to_coreai() is not None


async def _run(program, a: torch.Tensor, b: torch.Tensor, tmp_path) -> torch.Tensor:
    import coreai.runtime as rt

    async with program.save_asset(tmp_path / "f.aimodel").executable() as aimodel:
        outputs = await aimodel.load_function("main")(
            {"a": rt.NDArray(data=a.numpy()), "b": rt.NDArray(data=b.numpy())}
        )
        return torch.from_numpy(outputs["y"].numpy().copy())


@pytest.mark.parametrize("helper", ["add_function", "export_stateless"])
@pytest.mark.parametrize("case", ["same_start", "overlapping", "disjoint"])
def test_helpers_convert_views_of_one_buffer(case, helper, tmp_path):
    """Views of one buffer convert to a function that reads each input on its own."""
    import coreai.runtime as rt

    args = _views(case)
    if helper == "add_function":
        converter = make_converter()
        add_function(converter, "main", _Weighted(), args, ("a", "b"), ("y",))
        program = converter.to_coreai()
    else:
        program = export_stateless(_Weighted(), args, ("a", "b"), ("y",))
    if not rt.SpecializationOptions.is_supported():
        pytest.skip("the Core AI runtime cannot run programs here")
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([10.0, 20.0])
    torch.testing.assert_close(asyncio.run(_run(program, a, b, tmp_path)), a + 2 * b)
