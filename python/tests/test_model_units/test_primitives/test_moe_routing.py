# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the MoE routing contract."""

import pytest
import torch

from coreai_models.models.macos.qwen3_moe import SparseMoeBlock
from coreai_models.primitives.moe_routing import RouterConfig, route

DIM = 32
HIDDEN = 24
NUM_EXPERTS = 8
TOP_K = 3


def _block(norm_topk_prob: bool) -> SparseMoeBlock:
    torch.manual_seed(0)
    block = SparseMoeBlock(
        dim=DIM,
        hidden_dim=HIDDEN,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        norm_topk_prob=norm_topk_prob,
    ).eval()
    with torch.no_grad():
        for param in block.parameters():
            param.copy_(torch.randn_like(param) / param.shape[-1] ** 0.5)
    return block


class TestRoute:
    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    def test_matches_qwen3_moe_selection_and_weights(self, norm_topk_prob: bool) -> None:
        block = _block(norm_topk_prob)
        x = torch.randn(16, DIM)
        logits = block.gate(x).to(torch.float32)

        routing = route(logits, RouterConfig(NUM_EXPERTS, TOP_K, normalize_top_k=norm_topk_prob))

        if norm_topk_prob:
            ref_logits, ref_indices = torch.topk(logits, TOP_K, dim=-1)
            ref_weights = torch.softmax(ref_logits, dim=-1)
        else:
            ref_weights, ref_indices = torch.topk(torch.softmax(logits, dim=-1), TOP_K, dim=-1)
        assert routing.indices.dtype == torch.int32
        assert routing.weights.dtype == torch.float32
        torch.testing.assert_close(routing.indices, ref_indices.to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(routing.weights, ref_weights, rtol=0, atol=0)

    def test_normalized_softmax_equals_renormalized_full_softmax(self) -> None:
        logits = torch.randn(10, NUM_EXPERTS)
        routing = route(logits, RouterConfig(NUM_EXPERTS, TOP_K))
        probs = torch.softmax(logits, dim=-1).gather(-1, routing.indices.long())
        torch.testing.assert_close(routing.weights, probs / probs.sum(-1, keepdim=True))

    def test_ties_go_to_the_lower_expert_index(self) -> None:
        logits = torch.tensor([[1.0, 3.0, 2.0, 3.0, 2.0, 3.0, 0.0, 2.0]])
        routing = route(logits, RouterConfig(NUM_EXPERTS, 4))
        assert routing.indices.tolist() == [[1, 3, 5, 2]]

    def test_sigmoid_bias_changes_selection_not_weights(self) -> None:
        logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
        bias = torch.tensor([0.0, 0.0, 0.0, 10.0])
        config = RouterConfig(4, 2, scoring="sigmoid", normalize_top_k=True, route_scale=2.5)

        routing = route(logits, config, selection_bias=bias)

        assert routing.indices.tolist() == [[3, 0]]
        scores = torch.sigmoid(logits[0, [3, 0]])
        torch.testing.assert_close(routing.weights[0], 2.5 * scores / scores.sum())

    def test_sigmoid_without_normalization_returns_scores(self) -> None:
        logits = torch.randn(5, NUM_EXPERTS)
        routing = route(
            logits, RouterConfig(NUM_EXPERTS, TOP_K, scoring="sigmoid", normalize_top_k=False)
        )
        torch.testing.assert_close(
            routing.weights, torch.sigmoid(logits).gather(-1, routing.indices.long())
        )

    def test_keeps_leading_dimensions(self) -> None:
        routing = route(torch.randn(2, 5, NUM_EXPERTS), RouterConfig(NUM_EXPERTS, TOP_K))
        assert routing.indices.shape == (2, 5, TOP_K)
        assert routing.weights.shape == (2, 5, TOP_K)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"num_experts": 0, "top_k": 1}, "num_experts"),
            ({"num_experts": 4, "top_k": 5}, "top_k"),
            ({"num_experts": 4, "top_k": 0}, "top_k"),
            ({"num_experts": 4, "top_k": 2, "scoring": "relu"}, "scoring"),
        ],
    )
    def test_rejects_invalid_config(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            RouterConfig(**kwargs)

    def test_rejects_wrong_logit_width(self) -> None:
        with pytest.raises(ValueError, match="logits per token"):
            route(torch.randn(3, NUM_EXPERTS + 1), RouterConfig(NUM_EXPERTS, TOP_K))
