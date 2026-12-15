# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Re-authored LayerNorm operating on BC1S tensors."""

import torch
import torch.nn as nn


class LayerNormReauthored(nn.Module):
    """LayerNorm over the channel dim of (B, C, 1, S) tensors.

    Affine parameters are stored in (1, C, 1, 1) shape for direct
    broadcasting; eps is a tensor (not a Python float) to keep the
    exported graph free of f32 constants.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        with torch.device("cpu"):
            self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = torch.tensor(self._eps, dtype=x.dtype, device=x.device)
        mean = x.mean(dim=1, keepdim=True)
        x_centered = x - mean
        var = (x_centered * x_centered).mean(dim=1, keepdim=True)
        inv_std = torch.rsqrt(var + eps)
        return x_centered * inv_std * self.weight + self.bias

    @classmethod
    def from_torch_layer_norm(
        cls, layer_norm: nn.LayerNorm, eps: float | None = None
    ) -> "LayerNormReauthored":
        dim = layer_norm.normalized_shape[0]
        actual_eps = eps if eps is not None else layer_norm.eps
        ane_norm = cls(dim, eps=actual_eps)
        ane_norm.weight.data = layer_norm.weight.data.reshape(1, dim, 1, 1)
        if layer_norm.bias is not None:
            ane_norm.bias.data = layer_norm.bias.data.reshape(1, dim, 1, 1)
        return ane_norm


class MaxAbsLayerNorm(LayerNormReauthored):
    """:class:`LayerNormReauthored` that divides each position by its max magnitude first.

    LayerNorm is scale invariant, so with ``m = max|x|`` over the channels and ``xn = x / m``,
    in exact arithmetic::

        (xn - mean(xn)) * rsqrt(var(xn) + (sqrt(eps) / m)^2)
            ==  (x - mean(x)) * rsqrt(var(x) + eps)

    The plain form squares ``x - mean(x)`` and overflows float16 once that exceeds ~256; here
    every squared value is at most 4. In float16, ``(sqrt(eps) / m)^2`` rounds to 0 for large
    ``m`` (above ~13 with eps = 1e-5), so the denominator ``var(xn) + (sqrt(eps) / m)^2`` is
    floored at the dtype's smallest normal number: a position whose channels are all equal
    (``var(xn) == 0``) returns ``bias``, as LayerNorm does, instead of ``0 * inf``. ``m`` is
    floored at ``1e-4`` so an all-zero position stays finite. All ops run in the input dtype.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.clamp(x.abs().amax(dim=1, keepdim=True), min=1e-4)
        xn = x / m
        eps_sqrt = torch.tensor(self._eps**0.5, dtype=x.dtype, device=x.device)
        eps_term = (eps_sqrt / m) * (eps_sqrt / m)
        centered = xn - xn.mean(dim=1, keepdim=True)
        var = (centered * centered).mean(dim=1, keepdim=True)
        denominator = torch.clamp(var + eps_term, min=torch.finfo(x.dtype).tiny)
        return centered * torch.rsqrt(denominator) * self.weight + self.bias
