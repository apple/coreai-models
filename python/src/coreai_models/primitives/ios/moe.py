# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Mixture-of-experts layers for the Neural Engine with the selected experts as inputs.

When the experts do not fit in memory, the host keeps them in a cache, routes each token on the
CPU (``coreai_models.primitives.moe_routing.route``), and passes the ``top_k`` selected experts of a
layer to the program as inputs (``SelectedExpertsSwiGLU``). Weight inputs stay on the Neural Engine
as batched matmuls over ``[top_k, out, in]`` (a gather from a constant weight tensor, or weights
held in a state, would move the layer to the GPU).

The expert weights are passed as 4-bit affine codes with a float16 scale and bias per group (the
MLX affine layout, ``quantize_affine_groups``): one code per byte, dequantized in the program
(``dequantize_affine_groups``); centered codes multiplied without dequantizing them
(``codes_affine_matmul``); or two codes per byte (``packed_affine_matmul``).
"""

import torch
import torch.nn as nn
from typing_extensions import Self


def quantize_affine_groups(
    weight: torch.Tensor, bits: int = 4, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to unsigned ``bits``-bit codes with a scale and bias per group.

    Groups run along the last (input) dimension: ``w ~= q * scale + bias`` for every
    ``group_size`` consecutive elements, with ``q`` in ``[0, 2**bits - 1]``. This is the MLX
    affine layout, so MLX 4-bit checkpoints convert without requantization.

    Args:
        weight: ``[..., in_features]`` float weights; ``in_features`` divisible by ``group_size``.
        bits: Code width, at most 8.
        group_size: Elements per group.

    Returns:
        ``(q, scale, bias)``: ``q`` is ``[..., in_features]`` uint8, one code per byte; ``scale``
        and ``bias`` are ``[..., in_features // group_size]`` float16.
    """
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    *lead, n = weight.shape
    if n % group_size:
        raise ValueError(f"last dim {n} is not divisible by group_size {group_size}")
    levels = (1 << bits) - 1
    w = weight.detach().to(torch.float32).reshape(*lead, n // group_size, group_size)
    w_min = w.amin(dim=-1)
    w_max = w.amax(dim=-1)
    scale = ((w_max - w_min) / levels).to(torch.float16)
    bias = w_min.to(torch.float16)
    # Codes are chosen against the float16 scale and bias the program dequantizes with.
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale).to(torch.float32)
    q = torch.round((w - bias.to(torch.float32).unsqueeze(-1)) / safe_scale.unsqueeze(-1))
    q = q.clamp(0, levels).to(torch.uint8).reshape(*lead, n)
    return q, scale, bias


def dequantize_affine_groups(
    q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """``q * scale + bias`` per group along the last dimension, computed in ``dtype``.

    Args:
        q: ``[..., in_features]`` integer codes, one per element (any integer dtype).
        scale: ``[..., in_features // group_size]``.
        bias: Same shape as ``scale``.
        dtype: Dtype of the arithmetic and of the result.

    Returns:
        ``[..., in_features]`` in ``dtype``.
    """
    *lead, n = q.shape
    groups = scale.shape[-1]
    w = q.to(dtype).reshape(*lead, groups, n // groups)
    w = w * scale.to(dtype).unsqueeze(-1) + bias.to(dtype).unsqueeze(-1)
    return w.reshape(*lead, n)


def packed_affine_matmul(
    x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``x @ w.T`` for ``w = dequantize_affine_groups(unpack_nibbles(packed), scale, bias)``.

    Byte ``i`` of a row holds input elements ``2i`` (low nibble) and ``2i + 1`` (high nibble),
    which lie in the same group, so the product is two half-width matmuls: the even elements of
    ``x`` with the low codes' weights plus the odd elements with the high codes'. Neither ``w`` in
    input order nor the unpacked codes are formed. The codes are unpacked in ``x.dtype``
    arithmetic (``high = floor(byte / 16)``, ``low = byte - 16 * high``, exact in float16), which
    converts where bitwise ops do not.

    Args:
        x: ``[..., 1, in_features]``, broadcast against ``packed``'s leading dimensions.
        packed: ``[..., out_features, in_features // 2]`` uint8.
        scale: ``[..., out_features, in_features // group_size]``.
        bias: Same shape as ``scale``.

    Returns:
        ``[..., 1, out_features]`` in ``x.dtype``.
    """
    *lead, rows, half = packed.shape
    groups = scale.shape[-1]
    dtype = x.dtype
    byte = packed.to(dtype).reshape(*lead, rows, groups, half // groups)
    high = torch.floor(byte * 0.0625)
    low = byte - high * 16
    s = scale.to(dtype).unsqueeze(-1)
    b = bias.to(dtype).unsqueeze(-1)
    w_low = (low * s + b).reshape(*lead, rows, half)
    w_high = (high * s + b).reshape(*lead, rows, half)
    return torch.matmul(x[..., 0::2], w_low.transpose(-1, -2)) + torch.matmul(
        x[..., 1::2], w_high.transpose(-1, -2)
    )


#: The offset of centered 4-bit affine codes: ``codes_affine_matmul`` takes ``q - 8``
#: (``-8..7``) for codes ``q`` in ``0..15``.
CENTERED_CODE_OFFSET = 8


def codes_affine_matmul(
    x: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    code_offset: int = CENTERED_CODE_OFFSET,
) -> torch.Tensor:
    """``x @ w.T`` for ``w = (codes + code_offset) * scale + bias`` per group, without forming
    ``w``.

    Per output, ``sum_g scale_g * (codes_g . x_g) + (bias_g + code_offset * scale_g) * sum(x_g)``
    over the groups ``g`` of the input. The per-group dots are one matmul of the codes with a
    block-diagonal ``x`` (``x_g`` in column ``g``); the sum over groups, with the bias term, is a
    second matmul, ``[dots * scale, bias'] @ [1; sums]``, so it accumulates as a matmul does
    rather than as a float16 reduction. With the codes centered (``q - 8`` for 4-bit codes
    ``q``), the dots are half as large as with ``0..15`` and the scale and bias terms cancel
    less, which brings its float16 error close to that of dequantize-then-matmul.

    Args:
        x: ``[..., 1, in_features]``, broadcast against ``codes``' leading dimensions.
        codes: ``[..., out_features, in_features]`` integer codes, centered: ``q - code_offset``.
        scale: ``[..., out_features, in_features // group_size]``.
        bias: Same shape as ``scale``; the weight of code ``q = 0`` (MLX affine layout).
        code_offset: What ``codes`` lack of the affine codes ``q``.

    Returns:
        ``[..., 1, out_features]`` in ``x.dtype``.
    """
    *lead, _, n = codes.shape
    groups = scale.shape[-1]
    dtype = x.dtype
    eye = torch.eye(groups, dtype=dtype, device=x.device)
    x_groups = x.reshape(*x.shape[:-2], groups, n // groups, 1)
    diagonal = (x_groups * eye.reshape(groups, 1, groups)).reshape(*x.shape[:-2], n, groups)
    dots = torch.matmul(codes.to(dtype), diagonal)  # [..., out, groups]
    sums = x_groups.sum(-2)  # [..., groups, 1]
    s = scale.to(dtype)
    b = bias.to(dtype) + s * float(code_offset) if code_offset else bias.to(dtype)
    terms = torch.cat([dots * s, b], dim=-1)  # [..., out, 2 * groups]
    weights = torch.cat([torch.ones_like(sums), sums], dim=-2)  # [..., 2 * groups, 1]
    return torch.matmul(terms, weights).transpose(-1, -2)


def pack_nibbles(q: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit codes ``[..., 2n]`` into bytes ``[..., n]``, even elements in the low nibble."""
    if q.shape[-1] % 2:
        raise ValueError(f"last dim must be even, got {q.shape[-1]}")
    q = q.to(torch.uint8)
    return q[..., 0::2] | (q[..., 1::2] << 4)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_nibbles``: bytes ``[..., n]`` -> uint8 codes ``[..., 2n]``."""
    packed = packed.to(torch.uint8)
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(*packed.shape[:-1], -1)


def exact_silu(x: torch.Tensor) -> torch.Tensor:
    """``silu(x) = x / (1 + exp(-x))`` from ``exp`` and a division.

    The Neural Engine's fused SiLU (``F.silu``, and ``x * sigmoid(x)``, which the compiler fuses
    into the same op) is an approximation, measurably off on Qwen3-30B-A3B expert activations;
    this form is within float16 rounding. In float16, ``exp(-x)`` overflows to ``inf`` below
    ``x = -11.1`` and the quotient is ``-0``, where ``silu(x)`` is above ``-2e-4``.
    """
    return x / (1.0 + torch.exp(-x))


#: Power-of-two scale on the inputs of the dequantized expert projections; see
#: ``SelectedExpertsSwiGLU``.
EXPERT_INPUT_SHIFT = 4


class SelectedExpertsSwiGLU(nn.Module):
    """The ``top_k`` SwiGLU experts selected for one token, with their weights as inputs.

    ``forward(x, gate_proj, up_proj, down_proj, route_weights)`` computes
    ``sum_k route_weights[k] * down_k(silu(gate_k(x)) * up_k(x))``. The sum runs in slot order
    ``k = 0 .. top_k - 1`` in the activation dtype, so a reference that adds in the same order
    reproduces it exactly. The weights are ``[top_k, intermediate, hidden]`` (gate, up) and
    ``[top_k, hidden, intermediate]`` (down), the layout of ``primitives/macos/switch.py``'s
    ``SwitchGLU`` weights with the expert axis replaced by the slot axis.

    For the Neural Engine, which flushes float16 subnormals: ``forward`` multiplies each
    projection's input by ``2**EXPERT_INPUT_SHIFT`` and its output by the inverse (exact powers
    of two), since products of small activations (``silu(gate) * up``, often below 0.01) and
    small weights otherwise fall in the subnormal range, which makes the down projection's error
    much smaller. The scaled outputs keep 16 times less float16 headroom. SiLU is
    ``exact_silu``.

    Args:
        hidden_size: Token dimension.
        top_k: Experts per token (slots).
    """

    def __init__(self: Self, hidden_size: int, top_k: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.top_k = top_k

    def forward(
        self: Self,
        x: torch.Tensor,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """``x``: ``(1, 1, 1, hidden_size)``; ``route_weights``: ``(1, top_k)`` -> ``x``'s shape."""
        k, d = self.top_k, self.hidden_size
        up_scale, down_scale = float(2**EXPERT_INPUT_SHIFT), float(2**-EXPERT_INPUT_SHIFT)
        xk = (x * up_scale).reshape(1, 1, d).expand(k, 1, d)
        gate = torch.matmul(xk, gate_proj.transpose(1, 2)) * down_scale  # [K, 1, F]
        scaled_up = torch.matmul(xk, up_proj.transpose(1, 2))  # up * 2**shift
        scaled_hidden = exact_silu(gate) * scaled_up  # the down projection's input * 2**shift
        y = torch.matmul(scaled_hidden, down_proj.transpose(1, 2)) * down_scale  # [K, 1, D]
        return self._weighted_sum(y, route_weights, x.shape)

    def forward_packed_affine(
        self: Self,
        x: torch.Tensor,
        codes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        biases: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """``forward`` with gate, up and down as packed 4-bit affine weights.

        ``codes`` are uint8 with two codes per byte (``[top_k, out, in // 2]``), ``scales`` and
        ``biases`` ``[top_k, out, in // group_size]``; each projection runs as
        ``packed_affine_matmul``. The same power-of-two input scaling, ``exact_silu`` and
        slot-order sum as ``forward``.
        """
        k, d = self.top_k, self.hidden_size
        up_scale, down_scale = float(2**EXPERT_INPUT_SHIFT), float(2**-EXPERT_INPUT_SHIFT)
        xk = (x * up_scale).reshape(1, 1, d).expand(k, 1, d)
        gate = packed_affine_matmul(xk, codes[0], scales[0], biases[0]) * down_scale  # [K, 1, F]
        scaled_up = packed_affine_matmul(xk, codes[1], scales[1], biases[1])
        scaled_hidden = exact_silu(gate) * scaled_up
        y = packed_affine_matmul(scaled_hidden, codes[2], scales[2], biases[2]) * down_scale
        return self._weighted_sum(y, route_weights, x.shape)

    def forward_codes_affine(
        self: Self,
        x: torch.Tensor,
        codes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        biases: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """``forward`` with each projection as ``codes_affine_matmul`` over centered codes.

        ``codes`` are ``q - 8`` (``-8..7``, one per element, ``[top_k, out, in]``) for the 4-bit
        affine codes ``q`` of the ``[top_k, out, in // group_size]`` ``scales`` and ``biases``. The
        same power-of-two input scaling, ``exact_silu`` and slot-order sum as ``forward``.
        """
        k, d = self.top_k, self.hidden_size
        up_scale, down_scale = float(2**EXPERT_INPUT_SHIFT), float(2**-EXPERT_INPUT_SHIFT)
        xk = (x * up_scale).reshape(1, 1, d).expand(k, 1, d)
        gate = codes_affine_matmul(xk, codes[0], scales[0], biases[0]) * down_scale  # [K, 1, F]
        scaled_up = codes_affine_matmul(xk, codes[1], scales[1], biases[1])
        scaled_hidden = exact_silu(gate) * scaled_up
        y = codes_affine_matmul(scaled_hidden, codes[2], scales[2], biases[2]) * down_scale
        return self._weighted_sum(y, route_weights, x.shape)

    def _weighted_sum(
        self: Self, y: torch.Tensor, route_weights: torch.Tensor, shape: torch.Size
    ) -> torch.Tensor:
        k = self.top_k
        y = y * route_weights.reshape(k, 1, 1).to(y.dtype)
        out = y[0]
        for i in range(1, k):
            out = out + y[i]
        return out.reshape(shape)
