# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``converter.add_function`` / ``export_stateless`` refuse sample inputs that share memory."""

import pytest
import torch

from coreai_models.converter import add_function, export_stateless, make_converter


class _Weighted(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + 2 * b


def test_torch_export_merges_aliased_inputs():
    """The failure being guarded against: every use goes to one placeholder."""
    x = torch.ones(3)
    graph = torch.export.export(_Weighted(), (x, x)).graph
    used = [n.name for n in graph.nodes if n.op == "placeholder" and n.users]
    assert used == ["b"]


@pytest.mark.parametrize("same", ["object", "view"])
def test_add_function_rejects_aliased_inputs(same):
    x = torch.ones(4)
    other = x if same == "object" else x[:2].reshape(2)
    args = (x[:2], other) if same == "view" else (x, other)
    with pytest.raises(ValueError, match="'a' and 'b' share memory"):
        add_function(make_converter(), "main", _Weighted(), args, ("a", "b"), ("y",))
    with pytest.raises(ValueError, match="share memory"):
        export_stateless(_Weighted(), args, ("a", "b"), ("y",))


def test_add_function_accepts_separate_inputs():
    converter = make_converter()
    add_function(converter, "main", _Weighted(), (torch.ones(3), torch.ones(3)), ("a", "b"), ("y",))
    assert converter.to_coreai() is not None
