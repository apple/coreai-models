# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Mixture-of-experts routing contract and static token grouping.

These functions define one routing result that every MoE path in this repo can share: the GPU
graph, a Neural Engine graph that takes its expert selection as an input, and a host runtime that
routes on the CPU. They are plain PyTorch with static shapes, so they run eagerly on the host and
also trace into an exported graph.

Routing (``route``)
    Scores are computed in float32. Experts are ranked by score (plus an optional selection bias)
    in descending order, and equal scores are broken by the lower expert index, so the selection
    is deterministic and the same on every backend. The returned weights are float32 and are
    meant to scale each expert's output after its down projection: scaling the activations before
    a float16 down projection can push small products below the float16 normal range.

Grouping (``group_tokens_by_expert``, ``dispatch``, ``combine``)
    For more than a few tokens, a graph cannot gather a different weight set per token cheaply, so
    tokens are grouped by expert into fixed-size slots: expert ``e`` owns slots
    ``e * capacity ... e * capacity + capacity - 1``. Picks fill an expert's slots in token order
    (token 0's pick first); a pick that finds its expert full is dropped and contributes nothing.
    A token never picks the same expert twice, so ``capacity = num_tokens`` drops nothing and
    reproduces the ungrouped layer exactly. Empty slots read a zero row.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RouterConfig:
    """How router logits become an expert selection and its weights.

    Args:
        num_experts: Routed experts in the layer.
        top_k: Experts selected per token.
        scoring: ``"softmax"`` (Qwen3-MoE, Mixtral, gpt-oss) or ``"sigmoid"`` (DeepSeek-V3 style).
        normalize_top_k: Divide the selected weights by their sum. For ``"softmax"`` this equals a
            softmax over the selected logits alone.
        route_scale: Multiplier applied to the final weights.
    """

    num_experts: int
    top_k: int
    scoring: Literal["softmax", "sigmoid"] = "softmax"
    normalize_top_k: bool = True
    route_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError(f"top_k must be in [1, {self.num_experts}], got {self.top_k}")
        if self.scoring not in ("softmax", "sigmoid"):
            raise ValueError(f"scoring must be 'softmax' or 'sigmoid', got {self.scoring!r}")


@dataclass
class Routing:
    """The experts each token uses and how much each contributes.

    Attributes:
        indices: ``[..., top_k]`` int32 expert indices, highest score first.
        weights: ``[..., top_k]`` float32 weights for the matching experts.
    """

    indices: torch.Tensor
    weights: torch.Tensor


def route(
    logits: torch.Tensor,
    config: RouterConfig,
    selection_bias: torch.Tensor | None = None,
) -> Routing:
    """Select ``config.top_k`` experts per token from router logits.

    Args:
        logits: ``[..., num_experts]`` router logits in any float dtype; computed in float32.
        config: The routing rule.
        selection_bias: Optional ``[num_experts]`` bias added to the scores for ranking only. It
            does not change the weights (the DeepSeek-V3 load-balancing correction).

    Returns:
        The selection, highest score first, with ties broken by the lower expert index.
    """
    if logits.shape[-1] != config.num_experts:
        raise ValueError(f"expected {config.num_experts} logits per token, got {logits.shape[-1]}")
    logits = logits.to(torch.float32)

    if config.scoring == "softmax":
        scores = logits if config.normalize_top_k else torch.softmax(logits, dim=-1)
    else:
        scores = torch.sigmoid(logits)

    ranking = scores if selection_bias is None else scores + selection_bias.to(torch.float32)
    # A stable descending sort keeps the lower index first among equal scores; torch.topk does
    # not specify an order for ties.
    _, order = torch.sort(ranking, dim=-1, descending=True, stable=True)
    indices = order[..., : config.top_k]
    selected = scores.gather(-1, indices)

    if config.scoring == "softmax" and config.normalize_top_k:
        # The softmax over the selected logits: the same value as softmax over all experts
        # renormalized over the selection, computed the way the GPU models compute it.
        weights = torch.softmax(selected, dim=-1)
    elif config.normalize_top_k:
        weights = selected / selected.sum(dim=-1, keepdim=True)
    else:
        weights = selected
    if config.route_scale != 1.0:
        weights = weights * config.route_scale
    return Routing(indices=indices.to(torch.int32), weights=weights)


@dataclass
class TokenGroups:
    """Tokens grouped into fixed-size per-expert slots.

    With ``T`` tokens, ``K`` picks per token, ``E`` experts and capacity ``C``:

    Attributes:
        slot_token: ``[E, C]`` int32 token held by each slot; ``T`` marks an empty slot.
        slot_weight: ``[E, C]`` float32 routing weight of each slot's pick; 0 for an empty slot.
        token_slot: ``[T, K]`` int32 flat slot (``e * C + c``) of each pick; ``E * C`` marks a
            dropped pick.
        expert_count: ``[E]`` int32 picks per expert before the capacity limit.
    """

    slot_token: torch.Tensor
    slot_weight: torch.Tensor
    token_slot: torch.Tensor
    expert_count: torch.Tensor

    @property
    def capacity(self) -> int:
        return self.slot_token.shape[1]

    @property
    def dropped(self) -> torch.Tensor:
        """Number of picks that found their expert full."""
        return (self.expert_count - self.capacity).clamp(min=0).sum()


def group_tokens_by_expert(routing: Routing, num_experts: int, capacity: int) -> TokenGroups:
    """Assign every pick in ``routing`` (``[T, K]``) a slot of its expert.

    Picks are ranked within their expert in token-major order (token, then pick), so earlier
    tokens keep their slots when an expert overflows. All shapes depend only on ``T``, ``K``,
    ``num_experts`` and ``capacity``.
    """
    if routing.indices.dim() != 2:
        raise ValueError(
            f"expected [tokens, top_k] indices, got shape {tuple(routing.indices.shape)}"
        )
    if capacity < 1:
        raise ValueError(f"capacity must be positive, got {capacity}")
    num_tokens, top_k = routing.indices.shape
    num_slots = num_experts * capacity

    expert = routing.indices.reshape(-1).to(torch.int64)  # [T*K], token-major
    one_hot = F.one_hot(expert, num_experts).to(torch.int32)  # [T*K, E]
    # Rank of each pick among the earlier picks of the same expert.
    rank = (one_hot.cumsum(dim=0) - 1).gather(1, expert.unsqueeze(1)).squeeze(1)
    kept = rank < capacity
    slot = torch.where(kept, expert * capacity + rank, torch.full_like(expert, num_slots))

    token = torch.arange(num_tokens, dtype=torch.int64).repeat_interleave(top_k)
    # One extra slot absorbs the dropped picks and is cut off afterwards.
    slot_token = torch.full((num_slots + 1,), num_tokens, dtype=torch.int64)
    slot_token = slot_token.scatter(0, slot, token)[:num_slots]
    slot_weight = torch.zeros(num_slots + 1, dtype=torch.float32)
    slot_weight = slot_weight.scatter(0, slot, routing.weights.reshape(-1).to(torch.float32))
    slot_weight = slot_weight[:num_slots]

    return TokenGroups(
        slot_token=slot_token.reshape(num_experts, capacity).to(torch.int32),
        slot_weight=slot_weight.reshape(num_experts, capacity),
        token_slot=slot.reshape(num_tokens, top_k).to(torch.int32),
        expert_count=one_hot.sum(dim=0).to(torch.int32),
    )


def dispatch(x: torch.Tensor, groups: TokenGroups) -> torch.Tensor:
    """Gather token activations ``[T, D]`` into expert slots ``[E, C, D]``; empty slots are zero."""
    padded = torch.cat([x, x.new_zeros(1, x.shape[-1])], dim=0)
    return padded[groups.slot_token.to(torch.int64)]


def combine(expert_out: torch.Tensor, groups: TokenGroups, weights: torch.Tensor) -> torch.Tensor:
    """Sum each token's weighted expert outputs.

    Args:
        expert_out: ``[E, C, D]`` expert outputs, one row per slot.
        groups: The grouping that produced the slots.
        weights: ``[T, K]`` routing weights (``Routing.weights``); dropped picks contribute zero.

    Returns:
        ``[T, D]`` in ``expert_out``'s dtype, accumulated in float32.
    """
    num_experts, capacity, dim = expert_out.shape
    flat = expert_out.reshape(num_experts * capacity, dim)
    padded = torch.cat([flat, flat.new_zeros(1, dim)], dim=0)
    picked = padded[groups.token_slot.to(torch.int64)].to(torch.float32)  # [T, K, D]
    out = (picked * weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return out.to(expert_out.dtype)
