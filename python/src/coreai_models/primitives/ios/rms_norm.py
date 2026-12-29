# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import math
import os
from typing import Literal

import torch
import torch.nn as nn


# iOS-friendly RMS norm requires that the reduction-mean occurs on dim 1
class RMSNorm(nn.Module):
    """
    Apply root mean square normalization (RMSNorm) to input tensor, with attributes pre-determined.

    The RMSNorm operation is defined as:
        RMSNorm(x) = x / sqrt(mean(x^2) + eps) * scale
    """

    def __init__(self, dim: int, eps: float = 1e-6, n_heads: int | None = None) -> None:
        super().__init__()
        with torch.device("cpu"):
            self.weight = nn.Parameter(torch.zeros(dim))
            self._eps = nn.Buffer(torch.tensor(eps), persistent=False)
        self._use_hf_impl = os.environ.get("USE_HF_IMPL", "False").lower() == "true"

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform root mean square layer normalization on input.

        Args:
            input: Input tensor of shape (batch_size, seq_len, 1, dim)

        Returns:
            Normalized tensor of shape (batch_size, seq_len, 1, dim)
        """
        if self._use_hf_impl:
            input_dtype = input.dtype
            input = input.to(torch.float32)

        square = input * input
        mean_square = square.mean(-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_square + self._eps)
        x_2normalized = input * inv_rms

        if self._use_hf_impl:
            x_2normalized = x_2normalized.to(input_dtype)

        return x_2normalized * self.weight


# Max-abs RMSNorm: a float16-overflow-safe RMSNorm. The input is divided by its max magnitude
# along ``axis``, ``m = amax(|x|)``, before squaring, and ``eps`` is rescaled to match; the
# result equals plain RMSNorm::
#
#     xn = x / m
#     xn * rsqrt(mean(xn^2) + (sqrt(eps) / m)^2) * w  ==  x * rsqrt(mean(x^2) + eps) * w
#
# Plain RMSNorm overflows float16 once ``|x| > ~256`` (``x^2 > 65504``). ``eps / m^2`` is computed
# as ``(sqrt(eps) / m)^2`` to avoid forming ``m^2``. A constant prescale does not work instead:
# the Neural Engine compiler folds it back into ``x^2``. All ops run in the input dtype.
#
# Compilers fold ``(sqrt(eps) / m)^2`` into ``eps * (1 / m)^2``, so ``eps`` itself becomes a
# float16 constant. For ``eps = 1e-6`` that constant is a float16 subnormal, which some backends
# do not honor. That is invisible on activations with an RMS far above ``sqrt(eps)``, but not on
# small ones (token embeddings with an RMS near 0.01 come out noticeably off). ``scaled_eps=True``
# computes the same value with a power of two ``s = 2**j``, ``0 <= j <= 7``::
#
#     xn * rsqrt(mean(xn^2) + (sqrt(eps) / m)^2)
#         ==  xn * rsqrt(s^2 * mean(xn^2) + (c / m)^2) * s,    c = s * sqrt(eps)
#
# ``j`` is the smallest with ``c >= 2**-7``, so the folded ``c^2 >= 2**-14`` is a normal float16
# value, and ``c < 2**-6`` whenever ``j > 0``. ``j <= 7`` keeps ``s^2 <= 2**14``: ``2**16`` is not
# a finite float16 value. Below ``eps = 2**-28`` no such ``j`` exists; ``j`` stops at 7 there.
#
# With ``scaled_eps`` the floor of ``m`` is ``max(1e-4, c / 2**7)``, so ``c / m <= 2**7``; it is
# ``1e-4`` unless ``c > 0.0128``, and any positive divisor gives the same result. Since
# ``|xn| <= 1``, both terms under the rsqrt are then at most ``2**14`` for every ``m`` and ``eps``,
# so their sum is finite.

#: Smallest ``s * sqrt(eps)`` that ``scaled_eps`` lets the compilers fold into a constant: its
#: square, ``2**-14``, is the smallest normal float16 value.
_MIN_SCALED_EPS_SQRT = 2.0**-7

#: Largest ``j`` of ``scaled_eps``: ``s^2 = 2**14`` leaves room for the eps term in float16.
_MAX_EPS_SHIFT = 7

#: Floor of ``max|x|``; with ``scaled_eps``, ``set_eps`` raises it to ``c / 2**7`` when larger.
_MIN_FLOOR = 1e-4


def _eps_shift(eps: float) -> int:
    """The ``j`` of ``scaled_eps``: the smallest ``0 <= j <= 7`` with ``2**j * sqrt(eps) >= 2**-7``,
    or 7 if there is none."""
    if eps <= 0:
        return 0
    j = 0
    while j < _MAX_EPS_SHIFT and 2.0**j * math.sqrt(eps) < _MIN_SCALED_EPS_SQRT:
        j += 1
    return j


class MaxAbsRMSNormNoScale(nn.Module):
    """RMSNorm without a learnable scale, reducing over ``axis`` (counted from the end).

    Float16-overflow-safe and exact; see the comment above. :class:`MaxAbsRMSNorm` adds the scale.

    ``floor="add"`` divides by ``max|x| + 1e-4`` instead of ``max(max|x|, 1e-4)``; the identity
    holds for any positive divisor. The Neural Engine compiler rejects a clamp or reciprocal of an
    ``amax`` on some graphs, but not this form.

    ``scaled_eps=True`` computes the ``eps`` term with power-of-two scaling so that no folded
    constant is a float16 subnormal (see the comment above); the result is the same in exact
    arithmetic. Change ``eps`` after construction with :meth:`set_eps`.

    With ``scaled_eps`` the floor ``1e-4`` becomes ``max(1e-4, 2**j * sqrt(eps) / 2**7)``, so that
    the ``eps`` term stays finite for every ``eps``.
    """

    _eps_sqrt: torch.Tensor
    _floor: torch.Tensor

    def __init__(
        self,
        eps: float = 1e-6,
        axis: int = -1,
        floor: Literal["clamp", "add"] = "clamp",
        scaled_eps: bool = False,
    ) -> None:
        super().__init__()
        if floor not in ("clamp", "add"):
            raise ValueError(f"floor must be 'clamp' or 'add', got {floor!r}")
        self.axis = axis
        self.floor = floor
        self.scaled_eps = scaled_eps
        # On the CPU even when built under a meta device: a non-persistent buffer is never
        # replaced by `load_state_dict`, so it would otherwise keep no data.
        with torch.device("cpu"):
            self.register_buffer("_eps_sqrt", torch.tensor(eps**0.5), persistent=False)
            self.register_buffer("_floor", torch.tensor(_MIN_FLOOR), persistent=False)
        self.set_eps(eps)

    def set_eps(self, eps: float) -> None:
        """Set ``eps``; keeps the buffers' dtype and device."""
        self.eps = eps
        #: ``j`` of the ``scaled_eps`` identity; the buffer holds ``2**j * sqrt(eps)``.
        self._eps_shift = _eps_shift(eps) if self.scaled_eps else 0
        eps_sqrt = eps**0.5 * 2.0**self._eps_shift
        #: Floor of ``max|x|``; with ``scaled_eps`` it keeps ``eps_sqrt / m <= 2**7``.
        self._floor_value = max(_MIN_FLOOR, eps_sqrt / 2.0**7) if self.scaled_eps else _MIN_FLOOR
        with torch.no_grad():
            self._eps_sqrt.fill_(eps_sqrt)
            self._floor.fill_(self._floor_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Max magnitude along ``axis``; the floor keeps an all-zero row at zero instead of NaN.
        if self.floor == "add":
            m = x.abs().amax(self.axis, keepdim=True) + self._floor.to(dtype=x.dtype)
        else:
            m = torch.clamp(x.abs().amax(self.axis, keepdim=True), min=self._floor_value)
        xn = x / m
        eps_sqrt = self._eps_sqrt.to(dtype=x.dtype)
        eps_term = (eps_sqrt / m) * (eps_sqrt / m)  # eps/m^2, no m^2 overflow
        mean_square = (xn * xn).mean(self.axis, keepdim=True)
        if self._eps_shift:
            scale = 2.0**self._eps_shift
            return xn * (torch.rsqrt(mean_square * (scale * scale) + eps_term) * scale)
        return xn * torch.rsqrt(mean_square + eps_term)


class MaxAbsRMSNorm(MaxAbsRMSNormNoScale):
    """:class:`MaxAbsRMSNormNoScale` followed by a learnable per-channel scale.

    ``axis`` must be negative. The scale has shape ``(dim, 1, ..., 1)``, broadcasting over the dims
    after ``axis``.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        axis: int = -1,
        floor: Literal["clamp", "add"] = "clamp",
        scaled_eps: bool = False,
    ) -> None:
        super().__init__(eps, axis, floor, scaled_eps)
        with torch.device("cpu"):
            self.weight = nn.Parameter(torch.ones((dim,) + (1,) * (-axis - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * self.weight
