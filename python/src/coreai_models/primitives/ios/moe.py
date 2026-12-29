# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Token-choice mixture-of-experts layers for the Neural Engine.

Each token picks ``top_k`` of ``num_experts`` SwiGLU experts. Running every expert over every token
wastes ``num_experts / top_k`` of the expert compute, and gather/scatter by index does not run on
the Neural Engine, so these layers group tokens with static-shape matmuls instead:

1. Route: the router scores, ranks and gates are computed without ``topk`` or boolean tensors. A
   token's rank for an expert is the number of experts that score higher, from fixed pairwise
   difference and sum convolutions and clamped ramps in place of comparisons.
2. Dispatch: each expert gets ``capacity`` slots (positions in its batch of tokens, not weight
   slots). A token's slot in expert ``e`` is the number of earlier tokens routed to ``e`` (a matmul
   with a strictly upper-triangular ones matrix), and a one-hot
   ``[num_experts * capacity, num_tokens]`` matrix copies the tokens into the slots.
3. Experts: per-expert 1x1 convolutions over ``[num_experts, hidden_size, 1, capacity]``.
4. Combine: the transposed one-hot matrix, scaled by the gates, adds each slot back to its token.

``CapacityMoE`` does all four steps in the program. ``HostRoutedMoE`` takes the dispatch tables as
inputs (from ``build_dispatch_tables``), for callers that route on the CPU in float32: a float16
router flips the choice of tokens whose k-th and (k+1)-th scores are within float16 rounding.

Tokens routed to an expert beyond its capacity are dropped from that expert. With ``capacity``
at least the largest per-expert load (``num_tokens`` makes it exact for any routing) nothing is
dropped and the result matches ``primitives/macos/switch.py``'s ``SwitchGLU`` weighted by the
gates.

Activations use the iOS layout of ``primitives/ios/mlp.py``: ``(batch, query_len, 1, dim)``, with
``batch * query_len`` equal to the ``num_tokens`` the layer was built for.
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing_extensions import Self

from coreai_models.primitives.moe_routing import Routing, group_tokens_by_expert

ScoreFunction = Literal["softmax", "sigmoid"]

#: Slope of the ramp that stands in for ``a > b``: ``clamp((a - b) * slope, 0, 1)``. Scores that
#: differ by at least 2^-14 (any two distinct float16 values in [0.25, 2), or logits apart by
#: more than float16 rounding near their magnitude) compare exactly; closer pairs get a fraction.
_RAMP_SLOPE = 2.0**14


class NeuralEngineTopKRouter(nn.Module):
    """Top-k router that returns dense ``[1, num_experts, 1, num_tokens]`` masks and gates.

    Args:
        hidden_size: Token dimension.
        num_experts: Number of routed experts.
        top_k: Experts per token.
        score_function: ``"softmax"`` (Qwen3-MoE, Mixtral) or ``"sigmoid"`` (scores
            ``sigmoid(logits)``, chosen by ``scores + selection_bias``).
        norm_topk_prob: Divide the chosen experts' scores by their sum.
        selection_bias: Add a per-expert bias to the scores for selection only (sigmoid routers
            with auxiliary-loss-free load balancing). The gates use the unbiased scores.
    """

    pair_diff: torch.Tensor
    tie_break: torch.Tensor
    rank_sum: torch.Tensor

    def __init__(
        self: Self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        score_function: ScoreFunction = "softmax",
        norm_topk_prob: bool = True,
        selection_bias: bool = False,
    ) -> None:
        super().__init__()
        if not 0 < top_k <= num_experts:
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_function = score_function
        self.norm_topk_prob = norm_topk_prob
        self.gate = nn.Conv2d(hidden_size, num_experts, kernel_size=1, bias=False)
        if selection_bias:
            self.selection_bias = nn.Parameter(torch.zeros(num_experts))

        e = num_experts
        # pair_diff: channel e * E + j holds score_j - score_e.
        rows = torch.arange(e * e)
        pair = torch.zeros(e * e, e)
        pair[rows, rows % e] += 1.0
        pair[rows, rows // e] -= 1.0
        self.register_buffer("pair_diff", pair.reshape(e * e, e, 1, 1), persistent=False)
        # A tie counts as "higher" for the lower expert index, so ranks are a strict order.
        tie = torch.tril(torch.ones(e, e), diagonal=-1).reshape(1, e * e, 1, 1)
        self.register_buffer("tie_break", tie, persistent=False)
        # rank_sum: rank_e = sum over j of channel e * E + j.
        rank_sum = (rows.unsqueeze(0) // e == torch.arange(e).unsqueeze(1)).float()
        self.register_buffer("rank_sum", rank_sum.reshape(e, e * e, 1, 1), persistent=False)

    def load_linear_weight(self: Self, weight: torch.Tensor) -> None:
        """Copy an ``nn.Linear(hidden_size, num_experts)`` weight into the router."""
        with torch.no_grad():
            self.gate.weight.copy_(weight.reshape(self.gate.weight.shape))

    def forward(self: Self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``x`` of shape ``(1, hidden_size, 1, num_tokens)``.

        Returns:
            ``(mask, gates)``, each ``(1, num_experts, 1, num_tokens)``: ``mask`` is 1 for the
            chosen experts and 0 elsewhere; ``gates`` holds the chosen experts' weights.
        """
        logits = self.gate(x)
        if self.score_function == "softmax":
            scores = torch.softmax(logits, dim=1)
            # softmax is monotonic: rank on the logits, which keep float16 resolution
            choice = logits
        else:
            scores = torch.sigmoid(logits)
            choice = scores
        if hasattr(self, "selection_bias"):
            choice = choice + self.selection_bias.reshape(1, -1, 1, 1).to(choice.dtype)
        diff = F.conv2d(choice, self.pair_diff.to(choice.dtype))
        higher = torch.clamp(diff * _RAMP_SLOPE + self.tie_break.to(choice.dtype), 0.0, 1.0)
        rank = F.conv2d(higher, self.rank_sum.to(choice.dtype))
        mask = torch.clamp(self.top_k - rank, 0.0, 1.0)
        gates = scores * mask
        if self.norm_topk_prob:
            gates = gates / gates.sum(dim=1, keepdim=True)
        return mask, gates


class NeuralEngineSwitchGLU(nn.Module):
    """SwiGLU experts applied per expert to ``[num_experts, capacity, hidden_size]`` slots.

    Weights follow ``primitives/macos/switch.py`` without the weight-set axis:
    ``gate_proj`` and ``up_proj`` are ``[num_experts, intermediate, hidden]``, ``down_proj`` is
    ``[num_experts, hidden, intermediate]``.

    Each expert is a 1x1 convolution over its own batch slice of channels-first slots
    ``[num_experts, hidden, 1, capacity]``, which the Neural Engine runs faster than one batched
    matmul over all experts.
    """

    def __init__(self: Self, hidden_size: int, intermediate_size: int, num_experts: int) -> None:
        super().__init__()
        self.gate_proj = nn.Parameter(torch.zeros(num_experts, intermediate_size, hidden_size))
        self.up_proj = nn.Parameter(torch.zeros(num_experts, intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.zeros(num_experts, hidden_size, intermediate_size))

    def load_switch_glu(self: Self, switch_glu: nn.Module) -> None:
        """Copy the weights of a ``primitives.macos.switch.SwitchGLU`` (no bias, one weight set)."""
        with torch.no_grad():
            if hasattr(switch_glu, "gate_up_proj"):
                gate_up = switch_glu.gate_up_proj.weight[0]
                gate, up = gate_up.split(self.gate_proj.shape[1], dim=1)
            else:
                gate, up = switch_glu.gate_proj.weight[0], switch_glu.up_proj.weight[0]
            self.gate_proj.copy_(gate)
            self.up_proj.copy_(up)
            self.down_proj.copy_(switch_glu.down_proj.weight[0])

    def forward(self: Self, xs: torch.Tensor) -> torch.Tensor:
        """``xs``: ``(num_experts, capacity, hidden_size)`` -> the same shape."""
        num_experts, capacity, hidden = xs.shape
        slots = xs.transpose(1, 2).reshape(num_experts, hidden, 1, capacity)
        outs = []
        for e in range(num_experts):
            x = slots[e : e + 1]
            gate = F.conv2d(x, self.gate_proj[e, :, :, None, None])
            up = F.conv2d(x, self.up_proj[e, :, :, None, None])
            outs.append(F.conv2d(F.silu(gate) * up, self.down_proj[e, :, :, None, None]))
        out = torch.cat(outs, dim=0).reshape(num_experts, hidden, capacity)
        return out.transpose(1, 2)


class _SlotMoE(nn.Module):
    """Shared dispatch, experts and combine of the two forms."""

    def __init__(
        self: Self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        capacity: int,
        num_tokens: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.capacity = capacity
        self.num_tokens = num_tokens
        self.experts = NeuralEngineSwitchGLU(hidden_size, intermediate_size, num_experts)

    def _tokens(self: Self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, query_len, 1, dim)`` -> ``(num_tokens, dim)``."""
        tokens = x.reshape(-1, self.hidden_size)
        if tokens.shape[0] != self.num_tokens:
            raise ValueError(
                f"built for {self.num_tokens} tokens, got batch * query_len = {tokens.shape[0]}"
            )
        return tokens

    def _dispatch_combine(
        self: Self, tokens: torch.Tensor, dispatch: torch.Tensor, combine: torch.Tensor
    ) -> torch.Tensor:
        """``dispatch``/``combine``: ``(num_experts * capacity, num_tokens)`` -> ``(T, dim)``."""
        slots = torch.matmul(dispatch, tokens)
        slots = slots.reshape(self.num_experts, self.capacity, self.hidden_size)
        out = self.experts(slots).reshape(self.num_experts * self.capacity, self.hidden_size)
        return torch.matmul(combine.transpose(0, 1), out)


class CapacityMoE(_SlotMoE):
    """Token-choice MoE with routing, slot assignment, experts and combine in one program.

    Args:
        hidden_size: Token dimension.
        intermediate_size: Expert SwiGLU width.
        num_experts: Number of routed experts.
        top_k: Experts per token.
        capacity: Slots per expert. Choices beyond an expert's capacity are dropped.
        num_tokens: Tokens per call (``batch * query_len``), fixed at build time. Slot positions
            are token counts, exact in float16 up to 2048 tokens.
        score_function, norm_topk_prob, selection_bias: See ``NeuralEngineTopKRouter``.
    """

    earlier: torch.Tensor
    slot_index: torch.Tensor

    def __init__(
        self: Self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        capacity: int,
        num_tokens: int,
        score_function: ScoreFunction = "softmax",
        norm_topk_prob: bool = True,
        selection_bias: bool = False,
    ) -> None:
        super().__init__(hidden_size, intermediate_size, num_experts, capacity, num_tokens)
        self.router = NeuralEngineTopKRouter(
            hidden_size,
            num_experts,
            top_k,
            score_function=score_function,
            norm_topk_prob=norm_topk_prob,
            selection_bias=selection_bias,
        )
        # earlier[s, t] = 1 for s < t: (mask @ earlier)[e, t] counts earlier tokens routed to e.
        earlier = torch.triu(torch.ones(num_tokens, num_tokens), diagonal=1)
        self.register_buffer("earlier", earlier, persistent=False)
        slot_index = torch.arange(capacity, dtype=torch.float32).reshape(1, capacity, 1)
        self.register_buffer("slot_index", slot_index, persistent=False)

    def forward(self: Self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(batch, query_len, 1, hidden_size)`` -> the same shape."""
        e, c, t = self.num_experts, self.capacity, self.num_tokens
        tokens = self._tokens(x)
        mask, gates = self.router(tokens.transpose(0, 1).reshape(1, self.hidden_size, 1, t))
        mask, gates = mask.reshape(e, t), gates.reshape(e, t)
        position = torch.matmul(mask, self.earlier.to(mask.dtype))  # [E, T]
        # one-hot of an integer position without boolean tensors: relu(1 - |position - slot|)
        slot_index = self.slot_index.to(mask.dtype)
        one_hot = torch.relu(1.0 - torch.abs(position.unsqueeze(1) - slot_index))
        one_hot = one_hot * mask.unsqueeze(1)  # [E, C, T]
        dispatch = one_hot.reshape(e * c, t)
        combine = (one_hot * gates.unsqueeze(1)).reshape(e * c, t)
        return self._dispatch_combine(tokens, dispatch, combine).reshape(x.shape)


class HostRoutedMoE(_SlotMoE):
    """Token-choice MoE whose dispatch tables are inputs (see ``build_dispatch_tables``).

    ``forward(x, dispatch_token, dispatch_gate)`` takes two ``(num_experts * capacity, 1)`` tables
    in the activation dtype: row ``e * capacity + i`` holds the token index of expert ``e``'s
    ``i``-th token and its gate, or -1 and 0 for an empty slot.
    """

    token_index: torch.Tensor

    def __init__(
        self: Self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        capacity: int,
        num_tokens: int,
    ) -> None:
        super().__init__(hidden_size, intermediate_size, num_experts, capacity, num_tokens)
        token_index = torch.arange(num_tokens, dtype=torch.float32).reshape(1, num_tokens)
        self.register_buffer("token_index", token_index, persistent=False)

    def forward(
        self: Self, x: torch.Tensor, dispatch_token: torch.Tensor, dispatch_gate: torch.Tensor
    ) -> torch.Tensor:
        """``x``: ``(batch, query_len, 1, hidden_size)`` -> the same shape."""
        tokens = self._tokens(x)
        token_index = self.token_index.to(tokens.dtype)
        dispatch = torch.relu(1.0 - torch.abs(dispatch_token - token_index))  # [E*C, T]
        combine = dispatch * dispatch_gate
        return self._dispatch_combine(tokens, dispatch, combine).reshape(x.shape)


def build_dispatch_tables(
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_experts: int,
    capacity: int,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build ``HostRoutedMoE`` dispatch tables from a router's top-k choices.

    Args:
        expert_ids: ``(num_tokens, top_k)`` chosen expert per token, in order of preference.
        route_weights: ``(num_tokens, top_k)`` gate per choice.
        num_experts: Number of routed experts.
        capacity: Slots per expert.
        dtype: dtype of the returned tables (the program's activation dtype). Token indices must
            be exact in it: float16 holds integers up to 2048.

    Returns:
        ``(dispatch_token, dispatch_gate, dropped)``: the two ``(num_experts * capacity, 1)`` tables
        and the number of choices dropped because their expert was full. Tokens fill an expert's
        slots in token order, as in ``CapacityMoE``; the slots are those of
        ``coreai_models.primitives.moe_routing.group_tokens_by_expert``.
    """
    num_tokens, _ = expert_ids.shape
    if dtype == torch.float16 and num_tokens > 2048:
        raise ValueError(f"float16 cannot hold token indices up to {num_tokens - 1}")
    routing = Routing(indices=expert_ids.to(torch.int32), weights=route_weights.to(torch.float32))
    groups = group_tokens_by_expert(routing, num_experts, capacity)
    # The shared grouping marks an empty slot with token index num_tokens; these tables use -1.
    empty = groups.slot_token == num_tokens
    dispatch_token = torch.where(empty, -1, groups.slot_token).reshape(-1, 1).to(torch.float32)
    dispatch_gate = groups.slot_weight.reshape(-1, 1)
    return dispatch_token.to(dtype), dispatch_gate.to(dtype), int(groups.dropped)


# ---------------------------------------------------------------------------------------------
# Decode with the selected experts as inputs
#
# When the experts do not fit in memory, the host keeps them in a cache, routes each token on the
# CPU, and passes the ``top_k`` selected experts of a layer to the program as inputs. Weight
# inputs stay on the Neural Engine as batched matmuls over ``[top_k, out, in]`` (a gather from a
# constant weight tensor, or weights held in a state, would move the layer to the GPU).
# ---------------------------------------------------------------------------------------------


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
    ``[top_k, hidden, intermediate]`` (down), the layout of ``NeuralEngineSwitchGLU`` with the
    expert axis replaced by the slot axis.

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
        ``packed_affine_matmul``. Same slot-order sum as ``forward``.
        """
        k, d = self.top_k, self.hidden_size
        xk = x.reshape(1, 1, d).expand(k, 1, d)
        gate = packed_affine_matmul(xk, codes[0], scales[0], biases[0])  # [K, 1, F]
        up = packed_affine_matmul(xk, codes[1], scales[1], biases[1])
        y = packed_affine_matmul(exact_silu(gate) * up, codes[2], scales[2], biases[2])  # [K, 1, D]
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
