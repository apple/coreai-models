# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the max-abs RMSNorm (``primitives/ios/rms_norm.py``)."""

import pytest
import torch

from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm, MaxAbsRMSNormNoScale


@pytest.mark.parametrize("floor", ["clamp", "add"])
# Without ``scaled_eps`` the floor stays 1e-4, so the eps term of an ``eps`` above
# ``(256 * 1e-4)^2`` can overflow below the floor; only ``scaled_eps`` raises the floor for it.
@pytest.mark.parametrize(
    ("eps", "scaled_eps"),
    [(eps, False) for eps in (1e-8, 1e-7, 1e-6, 1e-5)]
    + [(eps, True) for eps in (1e-8, 1e-7, 1e-6, 1e-5, 1e-3, 0.1)],
)
# 0 to 5e-5 are below the 1e-4 floor of max|x|.
@pytest.mark.parametrize("peak", [0.0, 1e-7, 1e-5, 5e-5, 1e-3, 3.9e-3, 4e-3, 1.0, 1e2, 1e4, 6e4])
def test_float16_max_abs_rms_norm_matches_float32_across_magnitudes(
    peak: float, eps: float, floor: str, scaled_eps: bool
) -> None:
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


#: ``eps`` from 1e-12 to 0.1.
_EPS_SWEEP = [10.0**e for e in range(-12, 0)] + [3e-9, 3e-7, 3e-5, 3e-3]
#: Edges of the ``scaled_eps`` regimes: below ``2**-28`` no shift makes the folded constant a
#: normal float16; from ``2**-14`` on no shift is needed; above ``0.0128**2`` the floor rises.
_EPS_EDGES = [2.0**-28, 2.0**-14, 0.0128**2]


@pytest.mark.parametrize("eps", _EPS_SWEEP + _EPS_EDGES)
def test_scaled_eps_keeps_its_constants_normal_and_its_eps_term_finite(eps: float) -> None:
    norm = MaxAbsRMSNormNoScale(eps, scaled_eps=True).half()
    c = float(norm._eps_sqrt)  # the float16 value of s * sqrt(eps)
    s = 2.0**norm._eps_shift
    floor = norm._floor.half()
    assert c == pytest.approx(eps**0.5 * s, rel=1e-3)
    assert 0 <= norm._eps_shift <= 7
    # Compilers fold ``(c / m)^2`` into ``c^2 * (1 / m)^2``: ``c^2`` must not be a float16
    # subnormal. No shift with a finite ``s^2`` reaches that below ``eps = 2**-28``.
    tiny = torch.finfo(torch.float16).tiny
    if eps >= 2.0**-28:
        assert c * c >= tiny
    else:
        assert norm._eps_shift == 7
    assert norm._eps_shift == 0 or eps**0.5 * s < 2.0**-6
    # Both terms under the rsqrt stay at most 2**14 for every ``m >= floor``, ``|xn| <= 1``.
    assert float(floor) >= 1e-4
    eps_term = (norm._eps_sqrt.half() / floor) * (norm._eps_sqrt.half() / floor)
    assert float(eps_term) <= 2.0**14
    assert s * s <= 2.0**14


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


def test_set_eps_updates_the_scaled_buffers() -> None:
    norm = MaxAbsRMSNormNoScale(1e-6, scaled_eps=True)
    assert norm._eps_shift == 3
    assert float(norm._eps_sqrt) == pytest.approx(8e-3)
    assert float(norm._floor) == pytest.approx(1e-4)
    norm.set_eps(1e-6 * 256**2)  # a power-of-two input rescale of 256
    assert norm.eps == pytest.approx(0.065536)
    assert norm._eps_shift == 0
    assert float(norm._eps_sqrt) == pytest.approx(0.256)
    assert float(norm._floor) == pytest.approx(0.256 / 2**7)
    plain = MaxAbsRMSNormNoScale(1e-6)
    plain.set_eps(4e-6)
    assert plain._eps_shift == 0
    assert float(plain._eps_sqrt) == pytest.approx(2e-3)
    assert float(plain._floor) == pytest.approx(1e-4)
    plain.set_eps(0.1)  # the floor rises only with scaled_eps
    assert float(plain._floor) == pytest.approx(1e-4)
