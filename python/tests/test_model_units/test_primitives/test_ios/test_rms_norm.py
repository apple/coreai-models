# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the max-abs RMSNorm (``primitives/ios/rms_norm.py``)."""

import pytest
import torch

from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm, MaxAbsRMSNormNoScale


@pytest.mark.parametrize("scaled_eps", [False, True])
@pytest.mark.parametrize("floor", ["clamp", "add"])
@pytest.mark.parametrize("peak", [0.0, 1e-7, 1e-5, 1e-3, 3.9e-3, 4e-3, 1.0, 1e2, 1e4, 6e4])
def test_float16_max_abs_rms_norm_matches_float32_across_magnitudes(
    peak: float, floor: str, scaled_eps: bool
) -> None:
    eps = 1e-6
    x = torch.randn(8, 256, generator=torch.Generator().manual_seed(0))
    x = x / x.abs().amax(1, keepdim=True) * peak
    x16 = x.half()
    want = x16.float() * torch.rsqrt((x16.float() ** 2).mean(1, keepdim=True) + eps)
    with torch.no_grad():
        norm = MaxAbsRMSNormNoScale(eps, floor=floor, scaled_eps=scaled_eps).half()
        got = norm(x16).float()
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)


def test_scale_over_a_leading_axis_matches_the_last_axis() -> None:
    x = torch.randn(2, 6, 1, 5, generator=torch.Generator().manual_seed(1))
    channels_first, channels_last = MaxAbsRMSNorm(6, axis=-3), MaxAbsRMSNorm(6)
    assert channels_first.weight.shape == (6, 1, 1)
    with torch.no_grad():
        channels_first.weight.copy_(torch.arange(6.0).reshape(6, 1, 1))
        channels_last.weight.copy_(torch.arange(6.0))
        got = channels_first(x)
        want = channels_last(x.transpose(1, 3)).transpose(1, 3)
    torch.testing.assert_close(got, want)


def test_add_floor_matches_clamp_floor() -> None:
    x = torch.randn(1, 64, 1, 16, generator=torch.Generator().manual_seed(2)) * 300
    x[..., 3] = 0  # an all-zero column stays zero under both floors
    clamp, add = MaxAbsRMSNorm(64, 1e-5, axis=-3), MaxAbsRMSNorm(64, 1e-5, axis=-3, floor="add")
    with torch.no_grad():
        clamp.weight.normal_()
        add.weight.copy_(clamp.weight)
        got, want = add(x), clamp(x)
    torch.testing.assert_close(got, want)
    assert torch.equal(got[..., 3], torch.zeros_like(got[..., 3]))


def test_unknown_floor_is_rejected() -> None:
    with pytest.raises(ValueError, match="floor"):
        MaxAbsRMSNormNoScale(floor="max")  # type: ignore[arg-type]


@pytest.mark.parametrize("eps", [1e-8, 1e-6, 1e-5, 1e-3, 0.1])
def test_scaled_eps_keeps_its_folded_constant_a_float16_normal(eps: float) -> None:
    norm = MaxAbsRMSNormNoScale(eps, scaled_eps=True).half()
    scaled = float(norm._eps_sqrt)
    # Compilers fold the squared buffer into a constant; it must not be a float16 subnormal.
    assert scaled * scaled >= torch.finfo(torch.float16).tiny
    assert scaled == pytest.approx(eps**0.5 * 2.0**norm._eps_shift, rel=1e-3)
    assert norm._eps_shift == 0 or scaled < 2.0**-5


@pytest.mark.parametrize("axis", [-1, -3])
def test_scaled_eps_matches_the_plain_form(axis: int) -> None:
    # Small activations (an RMS near 0.01, like token embeddings), where eps matters.
    x = torch.randn(2, 64, 1, 64, generator=torch.Generator().manual_seed(3)).double() * 0.01
    plain = MaxAbsRMSNorm(64, 1e-6, axis=axis, floor="add").double()
    scaled = MaxAbsRMSNorm(64, 1e-6, axis=axis, floor="add", scaled_eps=True).double()
    with torch.no_grad():
        plain.weight.normal_()
        scaled.weight.copy_(plain.weight)
        torch.testing.assert_close(scaled(x), plain(x), rtol=1e-12, atol=1e-12)
        want = x * torch.rsqrt((x * x).mean(axis, keepdim=True) + 1e-6) * plain.weight
        # The eps buffer is stored in float32.
        torch.testing.assert_close(scaled(x), want, rtol=1e-6, atol=0)


def test_set_eps_updates_the_scaled_buffer() -> None:
    norm = MaxAbsRMSNormNoScale(1e-6, scaled_eps=True)
    assert norm._eps_shift == 4
    norm.set_eps(1e-6 * 256**2)  # a power-of-two input rescale of 256
    assert norm.eps == pytest.approx(0.065536)
    assert norm._eps_shift == 0
    assert float(norm._eps_sqrt) == pytest.approx(0.256)
    plain = MaxAbsRMSNormNoScale(1e-6)
    plain.set_eps(4e-6)
    assert plain._eps_shift == 0
    assert float(plain._eps_sqrt) == pytest.approx(2e-3)
