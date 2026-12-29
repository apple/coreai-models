# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the iOS (Neural Engine) mixture-of-experts primitive against the SwitchGLU math."""

import pytest
import torch

from coreai_models.primitives.ios.moe import (
    CENTERED_CODE_OFFSET,
    EXPERT_INPUT_SHIFT,
    CapacityMoE,
    HostRoutedMoE,
    NeuralEngineTopKRouter,
    SelectedExpertsSwiGLU,
    build_dispatch_tables,
    codes_affine_matmul,
    dequantize_affine_groups,
    exact_silu,
    pack_nibbles,
    packed_affine_matmul,
    quantize_affine_groups,
    unpack_nibbles,
)
from coreai_models.primitives.macos.switch import SwitchGLU
from coreai_models.primitives.moe_routing import RouterConfig, route

HIDDEN, INTER, EXPERTS, TOP_K, TOKENS = 32, 24, 8, 2, 16


def _switch_glu(seed: int = 0, fuse_gate_up: bool = False) -> SwitchGLU:
    torch.manual_seed(seed)
    switch = SwitchGLU(HIDDEN, INTER, EXPERTS, fuse_gate_up=fuse_gate_up).eval()
    with torch.no_grad():
        for p in switch.parameters():
            p.normal_(0.0, 0.2)
    return switch


def _route(
    logits: torch.Tensor, norm_topk_prob: bool, k: int = TOP_K
) -> tuple[torch.Tensor, torch.Tensor]:
    """The macOS Qwen3-MoE routing: (indices, gates), each (tokens, k)."""
    if norm_topk_prob:
        top, idx = torch.topk(logits, k, dim=-1)
        return idx, torch.softmax(top, dim=-1)
    gates, idx = torch.topk(torch.softmax(logits, dim=-1), k, dim=-1)
    return idx, gates


def _reference(x: torch.Tensor, switch: SwitchGLU, idx: torch.Tensor, gates: torch.Tensor):
    """SparseMoeBlock combine: sum_k gate_k * SwitchGLU(x)[k]. x: (tokens, hidden)."""
    y = switch(x.reshape(1, -1, HIDDEN), idx.reshape(1, -1, idx.shape[-1]).to(torch.int32))
    return (y.reshape(-1, idx.shape[-1], HIDDEN) * gates.unsqueeze(-1)).sum(1)


def _capacity_moe(switch: SwitchGLU, router_weight: torch.Tensor, capacity: int, **kw):
    moe = CapacityMoE(HIDDEN, INTER, EXPERTS, TOP_K, capacity, TOKENS, **kw).eval()
    moe.experts.load_switch_glu(switch)
    moe.router.load_linear_weight(router_weight)
    return moe


class TestRouter:
    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    def test_softmax_matches_topk(self, norm_topk_prob):
        torch.manual_seed(1)
        router = NeuralEngineTopKRouter(HIDDEN, EXPERTS, TOP_K, norm_topk_prob=norm_topk_prob)
        w = torch.randn(EXPERTS, HIDDEN)
        router.load_linear_weight(w)
        x = torch.randn(TOKENS, HIDDEN)
        mask, gates = router(x.T.reshape(1, HIDDEN, 1, TOKENS))
        idx, ref_gates = _route(x @ w.T, norm_topk_prob)
        ref_mask = torch.zeros(TOKENS, EXPERTS).scatter(1, idx, 1.0)
        dense_ref = torch.zeros(TOKENS, EXPERTS).scatter(1, idx, ref_gates)
        torch.testing.assert_close(mask.reshape(EXPERTS, TOKENS).T, ref_mask)
        torch.testing.assert_close(gates.reshape(EXPERTS, TOKENS).T, dense_ref)

    @pytest.mark.parametrize(
        ("score_function", "norm_topk_prob", "selection_bias"),
        [("softmax", True, False), ("softmax", False, False), ("sigmoid", True, True)],
    )
    def test_matches_shared_routing_contract(self, score_function, norm_topk_prob, selection_bias):
        """The in-graph router selects and weighs experts as ``moe_routing.route`` does."""
        torch.manual_seed(3)
        router = NeuralEngineTopKRouter(
            HIDDEN,
            EXPERTS,
            TOP_K,
            score_function=score_function,
            norm_topk_prob=norm_topk_prob,
            selection_bias=selection_bias,
        )
        w = torch.randn(EXPERTS, HIDDEN)
        w[3] = w[5]  # experts 3 and 5 always tie
        router.load_linear_weight(w)
        bias = None
        if selection_bias:
            with torch.no_grad():
                router.selection_bias.normal_(0.0, 0.1)
                router.selection_bias[5] = router.selection_bias[3]
            bias = router.selection_bias.detach()
        x = torch.randn(TOKENS, HIDDEN)
        mask, gates = router(x.T.reshape(1, HIDDEN, 1, TOKENS))

        config = RouterConfig(
            EXPERTS, TOP_K, scoring=score_function, normalize_top_k=norm_topk_prob
        )
        routing = route(x @ w.T, config, selection_bias=bias)
        idx = routing.indices.long()
        ref_mask = torch.zeros(TOKENS, EXPERTS).scatter(1, idx, 1.0)
        ref_gates = torch.zeros(TOKENS, EXPERTS).scatter(1, idx, routing.weights)
        torch.testing.assert_close(mask.reshape(EXPERTS, TOKENS).T, ref_mask)
        torch.testing.assert_close(gates.reshape(EXPERTS, TOKENS).T, ref_gates)

    def test_sigmoid_with_selection_bias(self):
        torch.manual_seed(2)
        router = NeuralEngineTopKRouter(
            HIDDEN, EXPERTS, TOP_K, score_function="sigmoid", selection_bias=True
        )
        w = torch.randn(EXPERTS, HIDDEN)
        bias = torch.randn(EXPERTS)
        router.load_linear_weight(w)
        with torch.no_grad():
            router.selection_bias.copy_(bias)
        x = torch.randn(TOKENS, HIDDEN)
        mask, gates = router(x.T.reshape(1, HIDDEN, 1, TOKENS))
        scores = torch.sigmoid(x @ w.T)
        idx = torch.topk(scores + bias, TOP_K, dim=-1).indices
        chosen = scores.gather(1, idx)
        dense_ref = torch.zeros(TOKENS, EXPERTS).scatter(
            1, idx, chosen / chosen.sum(-1, keepdim=True)
        )
        torch.testing.assert_close(gates.reshape(EXPERTS, TOKENS).T, dense_ref)
        assert mask.sum().item() == TOKENS * TOP_K

    def test_ties_pick_exactly_top_k_lowest_indices(self):
        router = NeuralEngineTopKRouter(HIDDEN, EXPERTS, 3).half()
        with torch.no_grad():
            router.gate.weight.zero_()  # every expert scores the same
        mask, gates = router(torch.randn(1, HIDDEN, 1, TOKENS, dtype=torch.float16))
        mask = mask.reshape(EXPERTS, TOKENS)
        assert torch.equal(mask[:3], torch.ones(3, TOKENS, dtype=torch.float16))
        assert torch.equal(mask[3:], torch.zeros(EXPERTS - 3, TOKENS, dtype=torch.float16))
        torch.testing.assert_close(
            gates.reshape(EXPERTS, TOKENS).sum(0).float(), torch.ones(TOKENS)
        )

    def test_rejects_bad_top_k(self):
        with pytest.raises(ValueError):
            NeuralEngineTopKRouter(HIDDEN, EXPERTS, EXPERTS + 1)


class TestCapacityMoE:
    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    @pytest.mark.parametrize("fuse_gate_up", [False, True])
    def test_matches_switch_glu(self, norm_topk_prob, fuse_gate_up):
        switch = _switch_glu(fuse_gate_up=fuse_gate_up)
        w = torch.randn(EXPERTS, HIDDEN)
        moe = _capacity_moe(switch, w, capacity=TOKENS, norm_topk_prob=norm_topk_prob)
        x = torch.randn(1, TOKENS, 1, HIDDEN)
        idx, gates = _route(x.reshape(TOKENS, HIDDEN) @ w.T, norm_topk_prob)
        ref = _reference(x.reshape(TOKENS, HIDDEN), switch, idx, gates)
        out = moe(x)
        assert out.shape == x.shape
        torch.testing.assert_close(out.reshape(TOKENS, HIDDEN), ref, rtol=1e-4, atol=1e-5)

    def test_batch_folds_into_tokens(self):
        switch = _switch_glu()
        moe = _capacity_moe(switch, torch.randn(EXPERTS, HIDDEN), capacity=TOKENS)
        x = torch.randn(2, TOKENS // 2, 1, HIDDEN)
        torch.testing.assert_close(
            moe(x).reshape(TOKENS, HIDDEN),
            moe(x.reshape(1, TOKENS, 1, HIDDEN)).reshape(TOKENS, HIDDEN),
        )

    def test_wrong_token_count_raises(self):
        moe = _capacity_moe(_switch_glu(), torch.randn(EXPERTS, HIDDEN), capacity=4)
        with pytest.raises(ValueError, match="built for"):
            moe(torch.randn(1, TOKENS + 1, 1, HIDDEN))

    def test_overflow_matches_host_routed_drop_policy(self):
        """Both forms fill slots in token order and drop the same overflowing choices."""
        switch = _switch_glu(3)
        w = torch.randn(EXPERTS, HIDDEN)
        capacity = 2  # TOKENS * TOP_K / EXPERTS = 4 choices per expert on average
        moe = _capacity_moe(switch, w, capacity=capacity)
        x = torch.randn(1, TOKENS, 1, HIDDEN)
        idx, gates = _route(x.reshape(TOKENS, HIDDEN) @ w.T, True)
        dispatch_token, dispatch_gate, dropped = build_dispatch_tables(
            idx, gates, EXPERTS, capacity, dtype=torch.float32
        )
        assert dropped > 0
        host = HostRoutedMoE(HIDDEN, INTER, EXPERTS, capacity, TOKENS).eval()
        host.experts.load_switch_glu(switch)
        torch.testing.assert_close(
            moe(x), host(x, dispatch_token, dispatch_gate), rtol=1e-4, atol=1e-5
        )
        # the kept choices alone reproduce the result
        kept_gates = gates.clone()
        load = torch.zeros(EXPERTS, dtype=torch.long)
        for t in range(TOKENS):
            for k in range(TOP_K):
                e = idx[t, k]
                if load[e] >= capacity:
                    kept_gates[t, k] = 0.0
                load[e] += 1
        ref = _reference(x.reshape(TOKENS, HIDDEN), switch, idx, kept_gates)
        torch.testing.assert_close(moe(x).reshape(TOKENS, HIDDEN), ref, rtol=1e-4, atol=1e-5)


class TestHostRoutedMoE:
    def test_matches_switch_glu(self):
        switch = _switch_glu(4)
        x = torch.randn(1, TOKENS, 1, HIDDEN)
        idx, gates = _route(x.reshape(TOKENS, HIDDEN) @ torch.randn(HIDDEN, EXPERTS), True)
        dispatch_token, dispatch_gate, dropped = build_dispatch_tables(
            idx, gates, EXPERTS, TOKENS, dtype=torch.float32
        )
        assert dropped == 0
        moe = HostRoutedMoE(HIDDEN, INTER, EXPERTS, TOKENS, TOKENS).eval()
        moe.experts.load_switch_glu(switch)
        ref = _reference(x.reshape(TOKENS, HIDDEN), switch, idx, gates)
        out = moe(x, dispatch_token, dispatch_gate)
        torch.testing.assert_close(out.reshape(TOKENS, HIDDEN), ref, rtol=1e-4, atol=1e-5)

    def test_slot_tables_layout(self):
        idx = torch.tensor([[1, 0], [1, 2], [1, 0]])
        gates = torch.tensor([[0.75, 0.25], [0.5, 0.5], [0.875, 0.125]])
        dispatch_token, dispatch_gate, dropped = build_dispatch_tables(idx, gates, 3, 2)
        assert dropped == 1  # token 2's choice of expert 1 overflows
        assert dispatch_token.dtype == torch.float16 and dispatch_token.shape == (6, 1)
        assert dispatch_token.flatten().tolist() == [0.0, 2.0, 0.0, 1.0, 1.0, -1.0]
        assert dispatch_gate.flatten().tolist() == [0.25, 0.125, 0.75, 0.5, 0.5, 0.0]

    def test_float16_token_limit(self):
        with pytest.raises(ValueError, match="float16"):
            build_dispatch_tables(torch.zeros(4096, 1, dtype=torch.long), torch.ones(4096, 1), 2, 8)


@pytest.mark.parametrize("form", ["capacity", "host"])
def test_export_has_no_index_or_boolean_ops(form):
    """The traced graph uses only ops that lower to the Neural Engine (no topk, gather,
    scatter, sort or comparisons)."""
    if form == "capacity":
        moe = CapacityMoE(HIDDEN, INTER, EXPERTS, TOP_K, 4, TOKENS).half().eval()
        args = (torch.randn(1, TOKENS, 1, HIDDEN, dtype=torch.float16),)
    else:
        moe = HostRoutedMoE(HIDDEN, INTER, EXPERTS, 4, TOKENS).half().eval()
        args = (
            torch.randn(1, TOKENS, 1, HIDDEN, dtype=torch.float16),
            torch.zeros(EXPERTS * 4, 1, dtype=torch.float16),
            torch.zeros(EXPERTS * 4, 1, dtype=torch.float16),
        )
    with torch.no_grad():
        graph = torch.export.export(moe, args).graph
    targets = {str(n.target) for n in graph.nodes if n.op == "call_function"}
    banned = ("topk", "gather", "scatter", "index", "sort", ".gt.", ".lt.", ".eq.", ".ge.", ".le.")
    assert not [t for t in targets if any(b in t for b in banned)], targets


# ---------------------------------------------------------------------------------------------
# Decode with the selected experts as inputs
# ---------------------------------------------------------------------------------------------


class TestAffineQuantization:
    """4-bit affine group quantization and nibble packing of expert weights."""

    def test_affine_round_trip_error(self):
        torch.manual_seed(0)
        w = torch.randn(6, 16, 128)
        q, s, b = quantize_affine_groups(w, bits=4, group_size=64)
        assert q.dtype == torch.uint8 and int(q.max()) <= 15
        assert s.shape == b.shape == (6, 16, 2)
        back = dequantize_affine_groups(q, s, b, torch.float32)
        # Half a step, plus the float16 rounding of scale and bias.
        bound = s.float().repeat_interleave(64, dim=-1) * 0.5 + 2e-3
        assert torch.all((back - w).abs() <= bound)

    def test_nibbles_round_trip(self):
        q = torch.randint(0, 16, (3, 5, 64), dtype=torch.uint8)
        packed = pack_nibbles(q)
        assert packed.shape == (3, 5, 32)
        assert torch.equal(packed[..., 0] & 0xF, q[..., 0])
        assert torch.equal(packed[..., 0] >> 4, q[..., 1])
        assert torch.equal(unpack_nibbles(packed), q)


class TestSelectedExperts:
    def test_matches_switch_glu(self):
        torch.manual_seed(0)
        d, f, e, k = 32, 24, 8, 3
        switch = SwitchGLU(d, f, e).eval()
        with torch.no_grad():
            for p in switch.parameters():
                p.normal_(0, 0.2)
        x = torch.randn(1, 1, 1, d)
        ids = torch.tensor([5, 0, 6])
        weights = torch.softmax(torch.randn(1, k), dim=-1)
        expected = switch(x.reshape(1, 1, d), ids.reshape(1, 1, k).to(torch.int32))
        expected = (expected.reshape(k, d) * weights.reshape(k, 1)).sum(0)
        layer = SelectedExpertsSwiGLU(d, k)
        out = layer(
            x,
            switch.gate_proj.weight[0][ids],
            switch.up_proj.weight[0][ids],
            switch.down_proj.weight[0][ids],
            weights,
        )
        torch.testing.assert_close(out.reshape(-1), expected, atol=1e-5, rtol=1e-5)

    def test_sum_runs_in_slot_order(self):
        torch.manual_seed(1)
        d, f, k = 64, 32, 4
        x = torch.randn(1, 1, 1, d).half()
        g, u = torch.randn(k, f, d).half() * 0.3, torch.randn(k, f, d).half() * 0.3
        dn = torch.randn(k, d, f).half() * 0.3
        w = torch.softmax(torch.randn(1, k), dim=-1).half()
        out = SelectedExpertsSwiGLU(d, k)(x, g, u, dn, w)
        acc = None
        scale = float(2**EXPERT_INPUT_SHIFT)
        xs = x.reshape(1, d) * scale
        for i in range(k):
            gate = (xs @ g[i].T) / scale
            y = (exact_silu(gate) * (xs @ u[i].T)) @ dn[i].T / scale
            y = y * w[0, i]
            acc = y if acc is None else acc + y
        assert torch.equal(out.reshape(-1), acc.reshape(-1))

    def test_scaling_and_exact_silu_keep_the_function(self):
        torch.manual_seed(2)
        d, f, k = 64, 32, 4
        x = torch.randn(1, 1, 1, d, dtype=torch.float64)
        g, u = torch.randn(k, f, d).double() * 0.3, torch.randn(k, f, d).double() * 0.3
        dn = torch.randn(k, d, f).double() * 0.3
        w = torch.softmax(torch.randn(1, k), dim=-1).double()
        out = SelectedExpertsSwiGLU(d, k)(x, g, u, dn, w)
        xr = x.reshape(1, d)
        want = sum(
            w[0, i] * (torch.nn.functional.silu(xr @ g[i].T) * (xr @ u[i].T)) @ dn[i].T
            for i in range(k)
        )
        torch.testing.assert_close(out.reshape(-1), want.reshape(-1), rtol=1e-12, atol=1e-12)
        z = torch.tensor([-1e4, -30.0, -11.5, 0.0, 3.0, 1e4], dtype=torch.float16)
        torch.testing.assert_close(
            exact_silu(z).float(), torch.nn.functional.silu(z.float()), rtol=2e-3, atol=2e-4
        )


class TestPackedAffine:
    """Packed 4-bit affine experts multiply without unpacking into input order."""

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
    def test_matmul_matches_dequantized_weights(self, dtype, tol):
        torch.manual_seed(0)
        k, rows, n, group = 3, 24, 128, 32
        codes = torch.randint(0, 16, (k, rows, n), dtype=torch.uint8)
        scale = (torch.rand(k, rows, n // group) * 0.1).to(dtype)
        bias = (torch.randn(k, rows, n // group) * 0.1).to(dtype)
        x = torch.randn(k, 1, n).to(dtype)
        w = dequantize_affine_groups(codes, scale, bias, torch.float32)
        expected = x.float() @ w.transpose(1, 2)
        actual = packed_affine_matmul(x, pack_nibbles(codes), scale, bias)
        assert actual.dtype == dtype and actual.shape == (k, 1, rows)
        torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)

    def test_packed_experts_match_unpacked(self):
        torch.manual_seed(1)
        d, f, k, group = 64, 32, 4, 16
        x = torch.randn(1, 1, 1, d)
        shapes = ((k, f, d), (k, f, d), (k, d, f))
        codes = [torch.randint(0, 16, s, dtype=torch.uint8) for s in shapes]
        scales = [torch.rand(*s[:-1], s[-1] // group) * 0.05 for s in shapes]
        biases = [torch.randn(*s[:-1], s[-1] // group) * 0.05 for s in shapes]
        w = torch.softmax(torch.randn(1, k), dim=-1)
        layer = SelectedExpertsSwiGLU(d, k)
        weights = [
            dequantize_affine_groups(c, s, b, torch.float32)
            for c, s, b in zip(codes, scales, biases, strict=True)
        ]
        expected = layer(x, *weights, w)
        actual = layer.forward_packed_affine(
            x, tuple(pack_nibbles(c) for c in codes), tuple(scales), tuple(biases), w
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class TestCodesMatmul:
    """codes_affine_matmul: expert codes multiplied without forming the dequantized weights."""

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
    def test_matmul_matches_dequantized_weights(self, dtype, tol):
        torch.manual_seed(2)
        k, rows, n, group = 3, 24, 128, 32
        q = torch.randint(0, 16, (k, rows, n), dtype=torch.int8)
        scale = (torch.rand(k, rows, n // group) * 0.1).to(dtype)
        bias = (torch.randn(k, rows, n // group) * 0.1).to(dtype)
        w = dequantize_affine_groups(q, scale, bias, torch.float32)
        for x in (torch.randn(1, 1, n).to(dtype), torch.randn(k, 1, n).to(dtype)):
            expected = x.float() @ w.transpose(1, 2)
            actual = codes_affine_matmul(x, q - CENTERED_CODE_OFFSET, scale, bias)
            assert actual.dtype == dtype and actual.shape == (k, 1, rows)
            torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)
            uncentered = codes_affine_matmul(x, q, scale, bias, code_offset=0)
            torch.testing.assert_close(uncentered.float(), expected, atol=tol, rtol=tol)
