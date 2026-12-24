# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Regression tests for the model unit test infrastructure."""

import pytest
import torch

from tests._runner_infra._deps import _HAS_MLX, _MSG_MLX_NOT_FOUND


def test_retry_defaults_stay_in_their_own_directories(request):
    # A full run collects this alongside all four layer and primitive conftests.
    assert request.node.get_closest_marker("flaky") is None


@pytest.mark.skipif(not _HAS_MLX, reason=_MSG_MLX_NOT_FOUND)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mlx_outputs_match_cpu_tensors(dtype):
    from tests._runner_infra.common.utils.mlx.tensor import (
        mlx_array_to_torch_tensor,
        torch_tensor_to_mlx_array,
    )

    expected = torch.tensor([[0.125, -2.5], [1.5, 0.0]], dtype=dtype)
    actual = mlx_array_to_torch_tensor(torch_tensor_to_mlx_array(expected))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
