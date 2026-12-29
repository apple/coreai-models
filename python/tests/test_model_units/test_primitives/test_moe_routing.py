# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the MoE routing contract and static token grouping."""

import pytest
import torch

from coreai_models.models.macos.qwen3_moe import SparseMoeBlock
from coreai_models.primitives.moe_routing import (
    RouterConfig,
    Routing,
    combine,
    dispatch,
    group_tokens_by_expert,
    route,
)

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


def _experts(block: SparseMoeBlock, x_slots: torch.Tensor) -> torch.Tensor:
    """Every expert of ``block`` over its own slots: ``[E, C, D] -> [E, C, D]``."""
    mlp = block.switch_mlp
    gate = mlp.gate_proj.weight[0]  # [E, F, D]
    up = mlp.up_proj.weight[0]
    down = mlp.down_proj.weight[0]  # [E, D, F]
    h = torch.nn.functional.silu(x_slots @ gate.transpose(1, 2)) * (x_slots @ up.transpose(1, 2))
    return h @ down.transpose(1, 2)


def _grouped_forward(block: SparseMoeBlock, x: torch.Tensor, capacity: int) -> torch.Tensor:
    config = RouterConfig(NUM_EXPERTS, TOP_K, normalize_top_k=block.norm_topk_prob)
    routing = route(block.gate(x), config)
    groups = group_tokens_by_expert(routing, NUM_EXPERTS, capacity)
    return combine(_experts(block, dispatch(x, groups)), groups, routing.weights)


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


class TestGrouping:
    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    @pytest.mark.parametrize("num_tokens", [1, 8, 37])
    def test_capacity_of_num_tokens_matches_qwen3_moe(
        self, norm_topk_prob: bool, num_tokens: int
    ) -> None:
        block = _block(norm_topk_prob)
        x = torch.randn(num_tokens, DIM)
        with torch.no_grad():
            expected = block(x.unsqueeze(0)).squeeze(0)
            actual = _grouped_forward(block, x, capacity=num_tokens)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_slots_fill_in_token_order(self) -> None:
        indices = torch.tensor([[0, 1], [1, 2], [0, 1], [3, 0]], dtype=torch.int32)
        weights = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        groups = group_tokens_by_expert(Routing(indices, weights), num_experts=4, capacity=4)

        # Expert 0 gets tokens 0, 2, 3; expert 1 gets tokens 0, 1, 2; empty slots hold T = 4.
        assert groups.slot_token.tolist() == [
            [0, 2, 3, 4],
            [0, 1, 2, 4],
            [1, 4, 4, 4],
            [3, 4, 4, 4],
        ]
        assert groups.slot_weight.tolist() == [
            [0.0, 4.0, 7.0, 0.0],
            [1.0, 2.0, 5.0, 0.0],
            [3.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0],
        ]
        assert groups.token_slot.tolist() == [[0, 4], [5, 8], [1, 6], [12, 2]]
        assert groups.expert_count.tolist() == [3, 3, 1, 1]
        assert int(groups.dropped) == 0

    def test_overflow_drops_later_tokens(self) -> None:
        indices = torch.tensor([[0, 1], [0, 2], [0, 1]], dtype=torch.int32)
        weights = torch.ones(3, 2)
        groups = group_tokens_by_expert(Routing(indices, weights), num_experts=3, capacity=2)

        assert groups.slot_token.tolist() == [[0, 1], [0, 2], [1, 3]]
        # Token 2's pick of expert 0 finds both slots taken: flat slot E * C = 6.
        assert groups.token_slot.tolist() == [[0, 2], [1, 4], [6, 3]]
        assert int(groups.dropped) == 1

    def test_dropped_picks_contribute_nothing(self) -> None:
        block = _block(norm_topk_prob=True)
        x = torch.randn(12, DIM)
        capacity = 2
        config = RouterConfig(NUM_EXPERTS, TOP_K)
        with torch.no_grad():
            routing = route(block.gate(x), config)
            groups = group_tokens_by_expert(routing, NUM_EXPERTS, capacity)
            actual = combine(_experts(block, dispatch(x, groups)), groups, routing.weights)

            # Reference: each kept pick's expert applied to its token, dropped picks skipped.
            expected = torch.zeros_like(x)
            all_out = _experts(block, x.unsqueeze(0).expand(NUM_EXPERTS, -1, -1))  # [E, T, D]
            kept = groups.token_slot < NUM_EXPERTS * capacity
            for t in range(x.shape[0]):
                for k in range(TOP_K):
                    if kept[t, k]:
                        e = int(routing.indices[t, k])
                        expected[t] += routing.weights[t, k] * all_out[e, t]
        assert int(groups.dropped) > 0
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_empty_slots_dispatch_zeros(self) -> None:
        indices = torch.tensor([[2, 0]], dtype=torch.int32)
        groups = group_tokens_by_expert(
            Routing(indices, torch.ones(1, 2)), num_experts=3, capacity=2
        )
        x = torch.randn(1, DIM)
        slots = dispatch(x, groups)
        assert slots.shape == (3, 2, DIM)
        torch.testing.assert_close(slots[0, 0], x[0])
        torch.testing.assert_close(slots[2, 0], x[0])
        assert torch.count_nonzero(slots[1]) == 0
        assert torch.count_nonzero(slots[:, 1]) == 0

    def test_rejects_bad_shapes(self) -> None:
        routing = Routing(torch.zeros(2, 3, 1, dtype=torch.int32), torch.ones(2, 3, 1))
        with pytest.raises(ValueError, match="tokens, top_k"):
            group_tokens_by_expert(routing, num_experts=4, capacity=2)
        flat = Routing(torch.zeros(2, 1, dtype=torch.int32), torch.ones(2, 1))
        with pytest.raises(ValueError, match="capacity"):
            group_tokens_by_expert(flat, num_experts=4, capacity=0)

    def test_traces_with_static_shapes(self) -> None:
        """The grouping exports with torch.export: no shape depends on the routing values."""

        class GroupedMoE(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = _block(norm_topk_prob=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return _grouped_forward(self.block, x, capacity=4)

        module = GroupedMoE().eval()
        x = torch.randn(6, DIM)
        exported = torch.export.export(module, (x,), strict=False)
        with torch.no_grad():
            torch.testing.assert_close(exported.module()(x), module(x))
