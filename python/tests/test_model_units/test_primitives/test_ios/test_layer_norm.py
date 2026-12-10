# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the BC1S LayerNorms (``primitives/ios/layer_norm.py``)."""

import torch
import torch.nn as nn

from coreai_models.primitives.ios.layer_norm import LayerNormReauthored, MaxAbsLayerNorm


def _reference(dim: int, eps: float) -> nn.LayerNorm:
    torch.manual_seed(0)
    norm = nn.LayerNorm(dim, eps=eps)
    with torch.no_grad():
        norm.weight.add_(torch.randn(dim) * 0.1)
        norm.bias.add_(torch.randn(dim) * 0.1)
    return norm


def _bc1s(x: torch.Tensor) -> torch.Tensor:
    """``(L, C) -> (1, C, 1, L)``."""
    return x.t().reshape(1, x.shape[1], 1, x.shape[0])


def test_max_abs_layer_norm_matches_layer_norm():
    norm = _reference(16, 1e-7)
    x = torch.randn(5, 16) * 3
    for cls in (LayerNormReauthored, MaxAbsLayerNorm):
        torch.testing.assert_close(
            cls.from_torch_layer_norm(norm)(_bc1s(x)), _bc1s(norm(x)), atol=1e-5, rtol=1e-5
        )


def test_max_abs_layer_norm_does_not_overflow_float16():
    """Values whose squares overflow float16 (``|x - mean| > 256``) normalize."""
    norm = _reference(64, 1e-7)
    x = torch.randn(4, 64) * 50
    x[:, 3] = 3000.0  # an outlier channel
    want = _bc1s(norm(x))
    got = MaxAbsLayerNorm.from_torch_layer_norm(norm).half()(_bc1s(x).half())
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=0)


def test_max_abs_layer_norm_keeps_a_zero_position_finite():
    norm = MaxAbsLayerNorm(8, eps=1e-5)
    out = norm(torch.zeros(1, 8, 1, 3))
    torch.testing.assert_close(out, torch.zeros(1, 8, 1, 3))


def test_max_abs_layer_norm_returns_the_bias_for_a_constant_position_in_float16():
    """A position whose channels all hold one nonzero value has zero variance, and
    ``(sqrt(eps) / m)^2`` underflows float16 for large ``m``; the output is the bias, as
    LayerNorm's."""
    for eps in (1e-5, 1e-7):
        norm = _reference(8, eps)
        x = torch.full((3, 8), 20.0)
        x[1] = -300.0
        x[2] = 1e-3
        want = _bc1s(norm(x))
        got = MaxAbsLayerNorm.from_torch_layer_norm(norm).half()(_bc1s(x).half())
        assert torch.isfinite(got).all(), eps
        torch.testing.assert_close(got.float(), want, atol=1e-3, rtol=0)
