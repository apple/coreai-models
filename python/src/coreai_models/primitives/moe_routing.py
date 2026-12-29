# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Mixture-of-experts routing contract.

``route`` turns router logits into an expert selection and its weights. It is the host side of
the streaming Qwen3-MoE iOS export (``coreai_models.models.ios.qwen3_moe``); the Swift runtime's
``ExpertRouting`` reproduces it.

Scores are computed in float32. Experts are ranked by score (plus an optional selection bias) in
descending order, and equal scores are broken by the lower expert index, so the selection is
deterministic and the same on every backend. The returned weights are float32 and are meant to
scale each expert's output after its down projection: scaling the activations before a float16
down projection can push small products below the float16 normal range.
"""

from dataclasses import dataclass
from typing import Literal

import torch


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
