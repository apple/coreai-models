# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import coreai_torch
import coreai_torch.composite_ops
import torch
from typing_extensions import Self


class RMSNorm(coreai_torch.composite_ops.RMSNorm):
    """Apply root mean square normalization (RMSNorm) to input tensor."""

    def __init__(
        self: Self,
        dim: int,
        eps: float = 1e-5,
        n_heads: int | None = None,
    ) -> None:
        super().__init__(dim=dim, eps=eps, n_heads=n_heads)


class RMSNormPlusOne(RMSNorm):
    """
    RMSNorm variant where 1.0 is added to the scaling weight during the forward pass.
    Used by Gemma3.
    """

    def forward(self: Self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm with +1.0 offset to the weight."""
        # .float() matches HuggingFace transformers numerics for parity testing
        weight_plus_one = self.weight.float() + 1.0
        return self.rmsnorm_impl(x, weight_plus_one)


class RMSNormGated(torch.nn.Module):
    """
    Gated RMSNorm variant that optionally gates the normalized input with ``activation(gate)``
    (SiLU by default; Qwen4 uses a sigmoid).
    """

    _ACTIVATIONS = {"silu": torch.nn.functional.silu, "sigmoid": torch.sigmoid}

    def __init__(self, dim: int, eps: float = 1e-6, activation: str = "silu") -> None:
        super().__init__()
        if activation not in self._ACTIVATIONS:
            raise ValueError(f"Unsupported gate activation {activation!r}.")
        self.weight = torch.nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self._activation = self._ACTIVATIONS[activation]
        self._rmsnorm_impl = coreai_torch.composite_ops.RMSNormImpl(eps=eps)

    def forward(self, x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        """Apply RMSNorm, optionally with gating."""
        input_dtype = x.dtype
        x = self._rmsnorm_impl(x, self.weight)
        if gate is not None:
            x = x * self._activation(gate.to(torch.float32))
            x = x.to(input_dtype)
        return x


class GroupedRMSNorm(torch.nn.Module):
    """RMSNorm over each ``group_size``-wide slice of the last dim, scaled by ``1 + weight``."""

    def __init__(self, dim: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(dim))
        self.n_groups, self.group_size = dim // group_size, group_size
        self._rmsnorm_impl = coreai_torch.composite_ops.RMSNormImpl(eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = (self.weight.float() + 1.0).reshape(self.n_groups, self.group_size)
        out = self._rmsnorm_impl(x.unflatten(-1, (self.n_groups, self.group_size)), scale)
        return out.flatten(-2)
