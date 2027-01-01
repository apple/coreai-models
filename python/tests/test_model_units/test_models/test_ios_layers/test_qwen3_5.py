# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Unit and parity tests for the Qwen3.5 iOS hybrid decoder.

The conv state is a ring buffer read back through a one-hot selector, so its correctness
depends on three values the runner computes (`in_step`, `conv_step` and the selector's
`block_start`) agreeing with each other on every call. The parity tests here check that.

Every parity assertion is paired with a mutation check that perturbs the value under test
and asserts the comparison then fails.
"""

import functools
import inspect
import json
import math
import os
import pathlib

import pytest
import torch

pytest.importorskip("transformers")

try:  # transformers>=5.5 (qwen3_5)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5TextRotaryEmbedding,
    )
except Exception:  # pragma: no cover - requires transformers>=5.5
    Qwen3_5TextConfig = None
    Qwen3_5ForCausalLM = None
    Qwen3_5TextRotaryEmbedding = None

from coreai_models._constants import (  # noqa: E402
    EXTEND_FUNCTION_NAME,
    POSITION_IDS_INPUT_NAME,
    ROPE_COS_INPUT_NAME,
    ROPE_SIN_INPUT_NAME,
)
from coreai_models.models.ios.qwen3_5 import (  # noqa: E402
    Qwen3_5Extend,
    Qwen3_5ForCausalLMForiOS,
    Qwen3_5HostRoPEExtend,
    Qwen3_5HostRoPEForCausalLMForiOS,
    _chunk_gated_delta_rule,
    _l2norm,
    _layer_maps,
    _rotary_dim,
    host_rope_cos_sin,
    mrope_config,
    text_mrope_positions,
)
from coreai_models.primitives.ios.rope import (  # noqa: E402
    mrope_axis_map,
    mrope_cos_sin,
    rope_inv_freq,
)
from coreai_models.primitives.ios.ssm_cache import (  # noqa: E402
    MAX_QUERY_LEN,
    SSMStateHandler,
)

pytestmark = pytest.mark.skipif(
    Qwen3_5ForCausalLM is None, reason="qwen3_5 requires transformers>=5.5"
)

CTX = 128
QUERY_LEN = 8
# Not a multiple of QUERY_LEN, so the last block is padded.
N_TOKENS = 21


def tiny_config(n_layers: int = 4, ctx: int = CTX) -> Qwen3_5TextConfig:
    """A 4-layer Qwen3.5 whose shapes are small enough to run on CPU in a test.

    Built from the checkpoint's config class, so the test needs no network and no HF cache.
    """
    cfg = Qwen3_5TextConfig()
    cfg.num_hidden_layers = n_layers
    cfg.layer_types = list(cfg.layer_types)[:n_layers]
    cfg.vocab_size = 512
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 32
    cfg.linear_num_key_heads = 2
    cfg.linear_num_value_heads = 4
    cfg.linear_key_head_dim = 16
    cfg.linear_value_head_dim = 16
    cfg.max_position_embeddings = ctx
    # The checkpoints tie the LM head to the embedding table, and our decoder assumes it —
    # a default-constructed config does not, which would give a comparison model an
    # independent random head.
    cfg.tie_word_embeddings = True
    return cfg


def randomize(model: torch.nn.Module) -> None:
    """Replace every weight with noise so no logit is structurally zero."""
    for p in model.parameters():
        if p.data.numel() <= 1:
            continue  # emb_scale / emb_zero_point: leave the quantization params alone
        if p.data.is_floating_point():
            p.data = torch.randn_like(p.data) * 0.05
        else:
            # The tied embedding table is int8; an all-zero table makes every logit zero
            # and any comparison against it vacuous.
            p.data = torch.randint(-8, 9, p.data.shape, dtype=p.data.dtype)


def fresh_state(cfg, ctx: int = CTX):
    dims = Qwen3_5ForCausalLMForiOS._deltanet_dims(cfg)
    kv = torch.zeros(dims["n_attn"], 1, Qwen3_5ForCausalLMForiOS._kv_embed_size(cfg), 1, ctx)
    conv = torch.zeros(dims["n_delta"], dims["conv_dim"], 1, dims["ring_width"])
    recurrent = torch.zeros(
        dims["n_delta"], dims["num_v_heads"], dims["head_k_dim"], dims["head_v_dim"]
    )
    return kv, kv.clone(), conv, recurrent, dims


def causal_mask(ctx: int, block_start: int, query_len: int) -> torch.Tensor:
    """(1, ctx, 1, q) additive mask: query i (absolute `block_start + i`) sees key j <= it."""
    mask = torch.full((1, ctx, 1, query_len), -40000.0)
    for i in range(query_len):
        mask[0, : block_start + i + 1, 0, i] = 0.0
    return mask


# ---------------------------------------------------------------------------
# Layer-index maps
# ---------------------------------------------------------------------------


class TestLayerMaps:
    def test_every_layer_gets_exactly_one_index(self):
        cfg = tiny_config(n_layers=8)
        attn_idx, delta_idx, n_attn, n_delta = _layer_maps(cfg)
        assert n_attn + n_delta == cfg.num_hidden_layers
        for layer, kind in enumerate(cfg.layer_types):
            if kind == "linear_attention":
                assert delta_idx[layer] >= 0 and attn_idx[layer] == -1
            else:
                assert attn_idx[layer] >= 0 and delta_idx[layer] == -1

    def test_indices_are_dense_and_ordered(self):
        """Each family's indices must be 0..n-1 in layer order — they index state slots."""
        cfg = tiny_config(n_layers=8)
        attn_idx, delta_idx, n_attn, n_delta = _layer_maps(cfg)
        assert [i for i in attn_idx if i >= 0] == list(range(n_attn))
        assert [i for i in delta_idx if i >= 0] == list(range(n_delta))

    def test_matches_the_3_to_1_pattern(self):
        cfg = tiny_config(n_layers=8)
        _, _, n_attn, n_delta = _layer_maps(cfg)
        assert (n_delta, n_attn) == (6, 2)


# ---------------------------------------------------------------------------
# Conv-ring seed selector
# ---------------------------------------------------------------------------


class TestSeedSelector:
    RING, KW, Q = 16, 3, 8

    def test_shape_is_window_wide_and_ring_tall(self):
        sel = SSMStateHandler.build_seed_selector(self.RING, self.KW, 0, self.Q)
        assert sel.shape == (1, self.RING, self.KW + self.Q)

    def test_exactly_one_hot_per_column(self):
        sel = SSMStateHandler.build_seed_selector(self.RING, self.KW, 5, self.Q)
        assert torch.equal(sel.sum(dim=1).flatten(), torch.ones(self.KW + self.Q))

    @pytest.mark.parametrize("block_start", [0, 1, 5, 8, 15, 16, 31])
    def test_column_j_selects_position_block_start_minus_window_plus_j(self, block_start):
        """The window is the KW causal left-context positions, then the block's own."""
        sel = SSMStateHandler.build_seed_selector(self.RING, self.KW, block_start, self.Q)
        for j in range(self.KW + self.Q):
            expected_row = (block_start - self.KW + j) % self.RING
            assert sel[0, expected_row, j] == 1.0

    def test_wraps_past_the_end_of_the_ring(self):
        """A window straddling the ring's end must select both the tail and the head."""
        sel = SSMStateHandler.build_seed_selector(self.RING, self.KW, self.RING - 2, self.Q)
        rows = sel[0].argmax(dim=0).tolist()
        assert max(rows) > min(rows) + self.Q, "expected a wrap, got a contiguous window"
        assert set(rows) == {
            (self.RING - 2 - self.KW + j) % self.RING for j in range(self.KW + self.Q)
        }

    def test_negative_positions_select_the_ring_tail(self):
        """Position 0's left context is negative; it must read the tail, which is zero
        on a fresh ring — exactly the padding the first token should see."""
        sel = SSMStateHandler.build_seed_selector(self.RING, self.KW, 0, self.Q)
        for j in range(self.KW):
            assert sel[0, (-self.KW + j) % self.RING, j] == 1.0


# ---------------------------------------------------------------------------
# Whole-decoder parity: blocked calls vs one shot
# ---------------------------------------------------------------------------


def run_one_shot(model, ids, cfg, n_tokens):
    kv, v, conv, recurrent, dims = fresh_state(cfg)
    with torch.no_grad():
        out = model(
            ids,
            torch.arange(n_tokens).to(torch.uint16).unsqueeze(0),
            torch.zeros((1,), dtype=torch.int32),
            causal_mask(CTX, 0, n_tokens),
            torch.ones(1, n_tokens),
            torch.zeros((1,), dtype=torch.int32),
            SSMStateHandler.build_seed_selector(
                dims["ring_width"], dims["kernel_window"], 0, n_tokens, dtype=torch.float32
            ),
            kv,
            v,
            conv,
            recurrent,
        )
    last = out.reshape(n_tokens, -1)[-1]
    return last, recurrent.clone()


def run_blocked(model, ids, cfg, n_tokens, query_len=QUERY_LEN, conv_step_bias=0):
    """Walk the sequence in `query_len`-wide blocks, carrying state across calls.

    `conv_step_bias` exists for the mutation check.
    """
    kv, v, conv, recurrent, dims = fresh_state(cfg)
    ring_w, kw = dims["ring_width"], dims["kernel_window"]
    processed, out, last_start = 0, None, 0
    while processed < n_tokens:
        start = (processed // query_len) * query_len
        block = torch.zeros(1, query_len, dtype=torch.int32)
        n_real = min(query_len, n_tokens - start)
        block[0, :n_real] = ids[0, start : start + n_real]
        # 1.0 only for genuinely-new positions: re-sent tokens must be exact no-ops for
        # the recurrent state, and padding beyond the sequence must be too.
        flag = torch.tensor(
            [[1.0 if (start + i >= processed and i < n_real) else 0.0 for i in range(query_len)]]
        )
        with torch.no_grad():
            out = model(
                block,
                (torch.arange(query_len) + start).to(torch.uint16).unsqueeze(0),
                torch.tensor([start], dtype=torch.int32),
                causal_mask(CTX, start, query_len),
                flag,
                torch.tensor([(start + conv_step_bias) % ring_w], dtype=torch.int32),
                SSMStateHandler.build_seed_selector(
                    ring_w, kw, start, query_len, dtype=torch.float32
                ),
                kv,
                v,
                conv,
                recurrent,
            )
        last_start, processed = start, start + n_real

    idx = (n_tokens - 1) - last_start
    last = out.reshape(query_len, -1)[idx]
    return last, recurrent.clone()


def run_prefill_then_decode(model, ids, cfg, n_prefill, query_len=QUERY_LEN, flag_override=None):
    """Prefill `n_prefill` tokens in one call, then take one decode step.

    This is the only walk that re-sends: the decode block's start is aligned
    down to a multiple of `query_len`, so when `n_prefill` is not a multiple of it the
    block re-sends the tail of the prompt. Those positions must be exact no-ops for the
    recurrent state, which is what `ssm_update_flag` is for. A walk that only ever starts
    on a multiple of `query_len` never exercises this.

    `flag_override` exists for the mutation check.
    """
    kv, v, conv, recurrent, dims = fresh_state(cfg)
    ring_w, kw = dims["ring_width"], dims["kernel_window"]

    with torch.no_grad():
        model(
            ids[:, :n_prefill],
            torch.arange(n_prefill).to(torch.uint16).unsqueeze(0),
            torch.zeros((1,), dtype=torch.int32),
            causal_mask(CTX, 0, n_prefill),
            torch.ones(1, n_prefill),
            torch.zeros((1,), dtype=torch.int32),
            SSMStateHandler.build_seed_selector(ring_w, kw, 0, n_prefill, dtype=torch.float32),
            kv,
            v,
            conv,
            recurrent,
        )

    processed = n_prefill
    total = n_prefill + 1
    start = (processed // query_len) * query_len
    assert start < processed, "test must re-send: pick n_prefill off a query_len boundary"

    n_real = min(query_len, total - start)
    block = torch.zeros(1, query_len, dtype=torch.int32)
    block[0, :n_real] = ids[0, start : start + n_real]
    if flag_override is not None:
        flag = flag_override(query_len)
    else:
        flag = torch.tensor(
            [[1.0 if (start + i >= processed and i < n_real) else 0.0 for i in range(query_len)]]
        )

    with torch.no_grad():
        out = model(
            block,
            (torch.arange(query_len) + start).to(torch.uint16).unsqueeze(0),
            torch.tensor([start], dtype=torch.int32),
            causal_mask(CTX, start, query_len),
            flag,
            torch.tensor([start % ring_w], dtype=torch.int32),
            SSMStateHandler.build_seed_selector(ring_w, kw, start, query_len, dtype=torch.float32),
            kv,
            v,
            conv,
            recurrent,
        )

    idx = (total - 1) - start
    last = out.reshape(query_len, -1)[idx]
    return last, recurrent.clone()


@pytest.fixture(scope="module")
def parity_setup():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Qwen3_5ForCausalLMForiOS(cfg, torch.device("cpu")).eval()
    randomize(model)
    ids = torch.randint(1, cfg.vocab_size, (1, N_TOKENS), dtype=torch.int32)
    reference, _ = run_one_shot(model, ids, cfg, N_TOKENS)
    # A vacuous comparison (all-zero logits) would pass every assertion below.
    assert reference.abs().max().item() > 1e-3
    return model, ids, cfg, reference


@pytest.fixture(scope="module")
def resend_setup():
    """Prefill 21 then decode: the decode block starts at 16 and re-sends 5 tokens."""
    torch.manual_seed(2)
    cfg = tiny_config()
    model = Qwen3_5ForCausalLMForiOS(cfg, torch.device("cpu")).eval()
    randomize(model)
    n_prefill = N_TOKENS
    ids = torch.randint(1, cfg.vocab_size, (1, n_prefill + 1), dtype=torch.int32)
    reference, reference_state = run_one_shot(model, ids, cfg, n_prefill + 1)
    assert reference.abs().max().item() > 1e-3
    assert reference_state.abs().max().item() > 1e-6
    return model, ids, cfg, n_prefill, reference, reference_state


@pytest.mark.parametrize("length", [8, 57, 64])
def test_delta_rule_stays_finite_in_fp16_for_any_block_length(length):
    """Correlated keys make the triangular inverse's series grow with chunk length; a
    57-long single chunk overflows fp16. Every length must be sub-chunked."""
    torch.manual_seed(0)
    b, h, dk, dv = 1, 4, 128, 128
    base = torch.randn(b, h, 1, dk)
    key = _l2norm(0.9 * base + 0.1 * torch.randn(b, h, length, dk))
    query = _l2norm(0.9 * base + 0.1 * torch.randn(b, h, length, dk))
    value = torch.randn(b, h, length, dv)
    g = -torch.rand(b, h, length) * 0.05
    beta = torch.full((b, h, length), 0.95)
    state = torch.zeros(b, h, dk, dv)
    inputs = (query, key, value, g, beta, state)
    expected, _ = _chunk_gated_delta_rule(*(t.double() for t in inputs))
    got, new_state = _chunk_gated_delta_rule(*(t.half() for t in inputs))
    assert torch.isfinite(got).all() and torch.isfinite(new_state).all()
    assert (got.double() - expected).abs().max().item() < 0.05


class TestConvRingParity:
    # A mutation must exceed the baseline error by this factor.
    MUTATION_RATIO = 100.0

    def test_blocked_matches_one_shot(self, parity_setup):
        """Walking the sequence in query-length blocks, carrying ring state across calls,
        must not change the final token's logits."""
        model, ids, cfg, reference = parity_setup
        got, _ = run_blocked(model, ids, cfg, N_TOKENS)
        scale = reference.abs().max().item()
        assert (got - reference).abs().max().item() < 1e-3 * scale

    def test_resend_after_prefill_matches_one_shot(self, resend_setup):
        """A decode block that re-sends the tail of the prompt across a
        ring-buffer write produces the same logits as one uninterrupted call."""
        model, ids, cfg, n_prefill, reference, _ = resend_setup
        got, _ = run_prefill_then_decode(model, ids, cfg, n_prefill)
        scale = reference.abs().max().item()
        assert (got - reference).abs().max().item() < 1e-3 * scale

    # -- mutation checks: prove the assertions above can actually fail --

    def test_wrong_conv_step_breaks_blocked_parity(self, parity_setup):
        """Mutation check: writing the conv window at the wrong ring offset must show up.
        If this passes, `test_blocked_matches_one_shot` is inert."""
        model, ids, cfg, reference = parity_setup
        baseline = (run_blocked(model, ids, cfg, N_TOKENS)[0] - reference).abs().max().item()
        mutated = (
            (run_blocked(model, ids, cfg, N_TOKENS, conv_step_bias=1)[0] - reference)
            .abs()
            .max()
            .item()
        )
        assert mutated > self.MUTATION_RATIO * baseline

    def test_resend_leaves_the_recurrent_state_matching_one_shot(self, resend_setup):
        """Re-sent positions must leave the recurrent state unchanged, so the state after
        prefill+decode must match one uninterrupted call."""
        model, ids, cfg, n_prefill, _, reference_state = resend_setup
        _, state = run_prefill_then_decode(model, ids, cfg, n_prefill)
        scale = reference_state.abs().max().item()
        assert (state - reference_state).abs().max().item() < 1e-3 * scale

    def test_all_ones_update_flag_corrupts_the_recurrent_state(self, resend_setup):
        """Mutation check for the flag gate. With the re-sent positions unmasked their
        recurrent update is applied twice, so the state diverges.

        Asserted on the state because the logit change is too small to detect.
        """
        model, ids, cfg, n_prefill, _, reference_state = resend_setup
        _, good = run_prefill_then_decode(model, ids, cfg, n_prefill)
        _, bad = run_prefill_then_decode(
            model, ids, cfg, n_prefill, flag_override=lambda q: torch.ones(1, q)
        )
        baseline = (good - reference_state).abs().max().item()
        mutated = (bad - reference_state).abs().max().item()
        assert mutated > self.MUTATION_RATIO * baseline


class TestConvRingWrap:
    """Ring wrap at the primitive level.

    The model's ring is `MAX_QUERY_LEN`-derived (128 wide), which no sequence short enough
    to run in a unit test can wrap. So drive `SSMStateHandler` directly with a small ring.
    """

    KERNEL, MAX_Q = 4, 8

    def test_ring_width_is_a_multiple_of_max_query_len(self):
        """A block of width b starting at a multiple of b must never straddle the wrap,
        because a straddling write cannot be expressed as one slice."""
        width = SSMStateHandler.ring_width(self.KERNEL, self.MAX_Q)
        assert width % self.MAX_Q == 0
        assert width >= self.MAX_Q + self.KERNEL - 1

    def test_write_then_read_round_trips_across_a_wrap(self):
        """Write successive blocks around the ring and read each one's window back through
        the selector; the values must survive the wrap."""
        width = SSMStateHandler.ring_width(self.KERNEL, self.MAX_Q)
        conv_dim, kernel_window = 6, self.KERNEL - 1
        handler = SSMStateHandler(1, conv_dim, width, num_v_heads=1, head_k_dim=1, head_v_dim=1)
        handler.register_state(torch.zeros(1, conv_dim, 1, width), torch.zeros(1, 1, 1, 1))

        # Walk past the end of the ring so at least one block wraps. Each block goes through
        # the model's write primitive, so its begin/end arithmetic is what is tested.
        for start in range(0, 2 * width, self.MAX_Q):
            block = torch.full((1, conv_dim, 1, self.MAX_Q), float(start + 1))
            conv_step = torch.tensor([start % width], dtype=torch.int32)
            ring = handler.conv_update_and_fetch(0, conv_step, block, self.MAX_Q)

            selector = SSMStateHandler.build_seed_selector(
                width, kernel_window, start, self.MAX_Q, dtype=torch.float32
            )
            # The read is a matmul against the one-hot: (1, C, 1, W) @ (1, W, K-1+Q).
            window = ring.squeeze(2) @ selector
            own = window[:, :, kernel_window:]
            assert torch.allclose(own, block.squeeze(2)), f"lost the block written at {start}"
            # The left context is the previous block's tail; for a block at offset 0 it is
            # read from the end of the ring.
            if start:
                assert torch.all(window[:, :, :kernel_window] == start - self.MAX_Q + 1)


# ---------------------------------------------------------------------------
# The engine's block protocol
# ---------------------------------------------------------------------------
#
# `CoreAIStaticShapeEngine` starts a block on a multiple of its query length, so a block can
# send processed tokens again. For a model with recurrent state it saves the conv and
# recurrent states before a block that ends mid-block, restores them when the next block
# re-sends from the same start, and flags every real slot new (`ssm_update_flag` 1), so the
# re-sent tokens' K/V and conv inputs are recomputed from the same state and written with the
# same values. Only padding slots get flag 0. Run in float64 with large weights, so the
# DeltaNet output is not drowned out and the comparisons can be tight.

F64 = torch.float64


def _float64_model(seed: int) -> Qwen3_5ForCausalLMForiOS:
    torch.manual_seed(seed)
    cfg = tiny_config()
    model = Qwen3_5ForCausalLMForiOS(cfg, torch.device("cpu")).eval().double()
    for p in model.parameters():  # weights large enough that DeltaNet output matters
        if p.numel() <= 1:
            continue
        if p.is_floating_point():
            p.data = torch.randn_like(p) * 0.3
        else:  # int8 embedding table
            p.data = torch.randint(-8, 9, p.shape, dtype=p.dtype)
    return model


def _block_call(model, state, ids, start, flag) -> torch.Tensor:
    """One graph call on the block ``ids`` ``(1, q)`` at ``start``; returns ``(q, vocab)``."""
    kv, v, conv, rec, dims = state
    q = ids.shape[1]
    with torch.no_grad():
        out = model(
            ids,
            (torch.arange(q) + start).to(torch.uint16).unsqueeze(0),
            torch.tensor([start], dtype=torch.int32),
            causal_mask(CTX, start, q).to(F64),
            flag.to(F64).unsqueeze(0),
            torch.tensor([start % dims["ring_width"]], dtype=torch.int32),
            SSMStateHandler.build_seed_selector(
                dims["ring_width"], dims["kernel_window"], start, q, dtype=F64
            ),
            kv,
            v,
            conv,
            rec,
        )
    return out.reshape(q, -1)


def _one_shot_logits(model, cfg, ids) -> torch.Tensor:
    """Every position's logits from one call over the whole sequence, ``(n, vocab)``."""
    n = ids.shape[1]
    state = [t.double() if torch.is_tensor(t) else t for t in fresh_state(cfg)]
    return _block_call(model, state, ids, 0, torch.ones(n))


def _engine_logits(
    model, cfg, ids, prompt_len, query_len, restore=True, block_call=_block_call
) -> torch.Tensor:
    """Every position's logits as the static-shape engine produces them: the prompt in
    query-length blocks, then one new token per step, each block starting on a multiple of
    ``query_len``. ``restore=False`` is the mutation: no saved state, and re-sent slots flagged
    as processed (0) instead of new. ``block_call`` runs one graph call."""
    n = ids.shape[1]
    state = [t.double() if torch.is_tensor(t) else t for t in fresh_state(cfg)]
    conv, rec = state[2], state[3]
    checkpoint = None  # (position, conv, recurrent)
    logits = torch.zeros(n, model.config.vocab_size, dtype=F64)
    cursor = 0
    while cursor < n:
        total = prompt_len if cursor < prompt_len else cursor + 1
        start = (cursor // query_len) * query_len
        tokens = min(start + query_len, total) - start
        new_from = cursor
        if restore:  # `prepareRecurrentStates`
            if start < cursor:
                assert checkpoint is not None and checkpoint[0] == start
                conv.copy_(checkpoint[1])
                rec.copy_(checkpoint[2])
            elif tokens < query_len:
                checkpoint = (start, conv.clone(), rec.clone())
            if tokens == query_len:
                checkpoint = None
            new_from = start
        block = torch.zeros(1, query_len, dtype=torch.int32)
        block[0, :tokens] = ids[0, start : start + tokens]
        slots = torch.arange(query_len)
        flag = ((slots < tokens) & (start + slots >= new_from)).to(F64)
        out = block_call(model, state, block, start, flag)
        logits[cursor : start + tokens] = out[cursor - start : tokens]
        cursor = start + tokens
    return logits


@pytest.mark.parametrize("prompt_len", [13, 17, 21, 23])
def test_engine_block_protocol_matches_one_shot(prompt_len):
    """With the engine's save/restore, re-sent slots write the same K/V and conv values, so
    every token's logits match a single call over the whole sequence."""
    model = _float64_model(seed=prompt_len)
    cfg = model.config
    n = prompt_len + 6
    ids = torch.randint(1, cfg.vocab_size, (1, n), dtype=torch.int32)
    reference = _one_shot_logits(model, cfg, ids)
    got = _engine_logits(model, cfg, ids, prompt_len, QUERY_LEN)
    scale = reference.abs().max().item()
    assert scale > 1e-3
    assert (got - reference).abs().max().item() < 1e-9 * scale


@pytest.mark.parametrize("prompt_len", [13, 21])
def test_engine_block_protocol_without_restore_breaks_parity(prompt_len):
    """Mutation check: without the saved state, a re-sent slot's K/V and conv input are
    recomputed against a recurrent state that already includes it, and the logits drift. If
    this passes, `test_engine_block_protocol_matches_one_shot` is inert."""
    model = _float64_model(seed=prompt_len)
    cfg = model.config
    n = prompt_len + 6
    ids = torch.randint(1, cfg.vocab_size, (1, n), dtype=torch.int32)
    reference = _one_shot_logits(model, cfg, ids)
    got = _engine_logits(model, cfg, ids, prompt_len, QUERY_LEN, restore=False)
    scale = reference.abs().max().item()
    assert (got - reference).abs().max().item() > 1e-3 * scale


# ---------------------------------------------------------------------------
# Export contract
# ---------------------------------------------------------------------------


@functools.cache
def _recipe():
    """Load ``models/qwen3_5/export.py`` by path.

    It is a script under ``models/``, not an importable package, so there is no module name to
    import it by. Cached: executing it imports the converter, which is slow.
    """
    import importlib.util

    path = pathlib.Path(__file__).resolve().parents[5] / "models" / "qwen3_5" / "export.py"
    spec = importlib.util.spec_from_file_location("qwen3_5_export_recipe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestExportRecipe:
    def test_graph_io_names_match_the_forward_signature(self):
        """Input and state names must match Qwen3_5Extend.forward's parameter order; the
        converter binds them positionally."""
        params = list(inspect.signature(Qwen3_5Extend.forward).parameters)[1:]  # drop self
        inputs = list(Qwen3_5ForCausalLMForiOS.export_input_names()[EXTEND_FUNCTION_NAME])
        states = list(Qwen3_5ForCausalLMForiOS.export_state_names()[EXTEND_FUNCTION_NAME])

        # `embedding_table` is last in the signature but is an input, not a state, so the
        # declared order is inputs-minus-embedding-table, then states, then embedding_table.
        expected = inputs[:-1] + states + [inputs[-1]]
        assert params == expected

    def test_ladder_is_the_shipping_buckets_and_collapses_for_small_caps(self):
        recipe = _recipe()
        assert recipe.context_ladder(32768) == [256, 1024, 8192, 32768]
        assert recipe.context_ladder(1024) == [256, 1024]
        assert recipe.context_ladder(256) == [256]
        # Not a power of two: rounds up to the next one and keeps the rungs below it.
        assert recipe.context_ladder(5000) == [256, 1024, 8192]

    def test_query_lengths_fit_the_conv_ring(self):
        """The ring is sized from MAX_QUERY_LEN, which bounds the re-sent tail."""
        recipe = _recipe()
        assert recipe.PREFILL_QUERY_LEN <= MAX_QUERY_LEN
        assert recipe.DECODE_QUERY_LEN <= MAX_QUERY_LEN

    def test_deltanet_states_are_pinned_fixed(self):
        """The runner must not infer these from shape: a DeltaNet state cannot be truncated,
        so a partial reset would leave it matching no prefix."""
        recipe = _recipe()
        states = recipe._ios_metadata_extras()["states"]
        assert states == {
            "conv_state": "fixed",
            "recurrent_state": "fixed",
        }

    def test_kv_caches_are_not_pinned(self):
        """KV caches are left to the runner's footprint heuristic."""
        recipe = _recipe()
        states = recipe._ios_metadata_extras()["states"]
        assert "key_cache" not in states and "value_cache" not in states
        # Everything that is pinned must still be a real state name.
        declared = set(Qwen3_5ForCausalLMForiOS.export_state_names()[EXTEND_FUNCTION_NAME])
        assert set(states) <= declared

    def test_kv_seq_alignment_is_the_buckets_own_ctx(self):
        """Each bucket's KV seq stride is aligned to its own ctx."""
        recipe = _recipe()
        interleave = Qwen3_5ForCausalLMForiOS.KV_CACHE_INTERLEAVE_FACTOR
        for ctx in recipe.context_ladder(32768):
            alignments = recipe.forward_constraints(ctx)["key_cache"].alignments
            assert alignments[4] == interleave * ctx, (
                f"ctx {ctx} aligns the seq stride to {alignments[4]}, "
                f"expected {interleave * ctx} (its own ctx)"
            )

    def test_registry_points_ios_export_at_the_recipe(self):
        """`coreai.llm.export --variant iOS` must refuse Qwen3.5 up front and name the recipe,
        so the registry entry has to point at a script that exists, and the iOS presets at the
        same one."""
        from coreai_models.model_registry import LLM_PRESETS
        from coreai_models.models.registry import get_model_entry

        entry = get_model_entry("qwen3_5")
        assert entry.ios_export_script == "models/qwen3_5/export.py"
        repo_root = pathlib.Path(__file__).resolve().parents[5]
        assert (repo_root / entry.ios_export_script).is_file()
        presets = [p for p in LLM_PRESETS if p.family == "qwen3.5" and p.variant == "iOS"]
        assert {p.hf_id for p in presets} == set(_recipe().SUPPORTED_MODELS)
        assert {p.export_script for p in presets} == {entry.ios_export_script}

    def test_constraints_name_real_graph_io(self):
        """Constraints are looked up by I/O name, so a name the graph does not have is
        silently ignored. Every constrained name must be an input, state or state output."""
        recipe = _recipe()
        cls = Qwen3_5ForCausalLMForiOS
        io_names = (
            set(cls.export_input_names()[EXTEND_FUNCTION_NAME])
            | set(cls.export_state_names()[EXTEND_FUNCTION_NAME])
            | set(cls.export_state_output_names()[EXTEND_FUNCTION_NAME])
        )
        constraints = recipe.forward_constraints(1024)
        assert set(constraints) <= io_names, sorted(set(constraints) - io_names)
        for name in ("key_cache", "value_cache", "conv_state", "recurrent_state"):
            assert name in constraints, f"{name} has no layout constraint"

    def test_both_deltanet_states_interleave_the_channel_axis(self):
        """Rank 4, so the channel axis is index 1."""
        recipe = _recipe()
        constraints = recipe.forward_constraints(1024)
        factor = Qwen3_5ForCausalLMForiOS.KV_CACHE_INTERLEAVE_FACTOR
        for name in ("conv_state", "recurrent_state"):
            assert tuple(constraints[name].interleave) == (1, factor, 1, 1)

    def test_kv_caches_are_sized_by_attention_layers_not_total_layers(self):
        """Only the full-attention layers keep a KV cache; sizing by `num_hidden_layers`
        would over-allocate by 4x."""
        cfg = tiny_config(n_layers=8)
        n_attn = Qwen3_5ForCausalLMForiOS._deltanet_dims(cfg)["n_attn"]
        assert n_attn == cfg.layer_types.count("full_attention")
        assert n_attn < cfg.num_hidden_layers


# ---------------------------------------------------------------------------
# Prefill output
# ---------------------------------------------------------------------------
# The prefill (`prompt_opt_*`) graph skips the LM head, and the runner never reads its output.
# Its state writes must still reach the exported program as input mutations, and the output
# must not read a state back: that read aborts the macOS AOT Neural Engine compile for h14 in
# its interleave assignment.

STATE_NAMES = ("key_cache", "value_cache", "conv_state", "recurrent_state")
# Ops that select, reshape or combine elements without computing on them.
_PASS_THROUGH = {
    torch.ops.aten.select.int,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.clone.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten.add.Tensor,
}


def _summed_states_prefill_forward(original):
    """``Qwen3_5Extend.forward`` with the earlier prefill output, one element of each state
    summed. The reference the comparisons below run against."""

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if not self.prefill_mode:
            return out
        return (
            self.kv_cache.k_cache[0, 0, 0, 0, 0]
            + self.kv_cache.v_cache[0, 0, 0, 0, 0]
            + self.delta_state.recurrent_state[0, 0, 0, 0]
            + self.delta_state.conv_state[0, 0, 0, 0]
        )

    return forward


def _export_tiny_ladder(summed_states: bool) -> dict[str, torch.export.ExportedProgram]:
    """The recipe's ``{extend, prompt_opt}`` programs for one ``CTX`` bucket of the tiny model."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Qwen3_5ForCausalLMForiOS(cfg, torch.device("cpu")).eval().half()
    with pytest.MonkeyPatch.context() as mp:
        if summed_states:
            forward = _summed_states_prefill_forward(Qwen3_5Extend.forward)
            mp.setattr(Qwen3_5Extend, "forward", forward)
        programs = _recipe()._export_ladder_programs(model, cfg, [CTX])
    return {name.split(f"_{CTX}_")[0]: program for name, program in programs.items()}


@pytest.fixture(scope="module")
def tiny_ladder():
    return _export_tiny_ladder(summed_states=False)


@pytest.fixture(scope="module")
def summed_states_ladder():
    return _export_tiny_ladder(summed_states=True)


def _is_slice_update(node) -> bool:
    # Matched by name: the op is registered when the exporter imports it, not at collection.
    target = "coreai.immutable_slice_update.default"
    return node.op == "call_function" and str(node.target) == target


def _state_root(node):
    """The state input a chain of slice updates starts from, or ``None``."""
    while _is_slice_update(node):
        node = node.args[0]
    return node.name if node.op == "placeholder" and node.name in STATE_NAMES else None


def _state_writes(program) -> dict[str, int]:
    """Per state, the number of slice updates chained into its exported input mutation."""
    nodes = {n.name: n for n in program.graph.nodes}
    writes = {}
    for node_name, state in program.graph_signature.user_inputs_to_mutate.items():
        node, count = nodes[node_name], 0
        while _is_slice_update(node):
            node, count = node.args[0], count + 1
        assert node.op == "placeholder" and node.name == state, f"{state} chain ends at {node}"
        writes[state] = count
    return writes


def _user_output(program):
    from torch.export.graph_signature import OutputKind

    (spec,) = [s for s in program.graph_signature.output_specs if s.kind == OutputKind.USER_OUTPUT]
    return next(n for n in program.graph.nodes if n.name == spec.arg.name)


def _states_read_by_output(program) -> set[str]:
    """States the graph output reaches through element selection, views and adds alone, that
    is, reads back without any computation in between."""
    reads, stack, seen = set(), [_user_output(program)], set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        state = _state_root(node)
        if state is not None:
            reads.add(state)
        elif node.op == "call_function" and node.target in _PASS_THROUGH:
            stack.extend(a for a in node.args if isinstance(a, torch.fx.Node))
    return reads


class TestPrefillOutput:
    def test_every_layer_writes_its_states_in_both_graphs(self, tiny_ladder):
        """Each full-attention layer writes K and V, each DeltaNet layer conv and recurrent
        state, in the decode and the prefill graph alike."""
        dims = Qwen3_5ForCausalLMForiOS._deltanet_dims(tiny_config())
        expected = {
            "key_cache": dims["n_attn"],
            "value_cache": dims["n_attn"],
            "conv_state": dims["n_delta"],
            "recurrent_state": dims["n_delta"],
        }
        assert _state_writes(tiny_ladder["extend"]) == expected
        assert _state_writes(tiny_ladder["prompt_opt"]) == expected

    def test_prefill_keeps_the_state_writes_of_the_summed_states_output(
        self, tiny_ladder, summed_states_ladder
    ):
        assert _state_writes(tiny_ladder["prompt_opt"]) == _state_writes(
            summed_states_ladder["prompt_opt"]
        )

    def test_prefill_output_reads_no_state(self, tiny_ladder):
        assert _states_read_by_output(tiny_ladder["prompt_opt"]) == set()

    def test_summed_states_output_reads_every_state(self, summed_states_ladder):
        """Mutation check: the earlier output reads all four states back. If this fails,
        `test_prefill_output_reads_no_state` is inert."""
        assert _states_read_by_output(summed_states_ladder["prompt_opt"]) == set(STATE_NAMES)

    def test_prefill_output_adds_no_computation(self, tiny_ladder, summed_states_ladder):
        """The output only selects an element, so the prefill graph computes exactly what its
        state writes need: no more ops than the earlier graph, which also read four states back.
        An element of the final hidden state would keep the last layer's tail live."""

        def compute_ops(program) -> int:
            return sum(
                n.op == "call_function" and n.target not in _PASS_THROUGH
                for n in program.graph.nodes
            )

        assert compute_ops(tiny_ladder["prompt_opt"]) <= compute_ops(
            summed_states_ladder["prompt_opt"]
        )

    def test_prefill_output_is_a_float16_scalar(self, tiny_ladder, summed_states_ladder):
        """The runner requires the `out_logits` output but never reads it; its shape and dtype
        stay those of the earlier output."""
        new = _user_output(tiny_ladder["prompt_opt"]).meta["val"]
        old = _user_output(summed_states_ladder["prompt_opt"]).meta["val"]
        assert new.shape == old.shape == torch.Size([])
        assert new.dtype == old.dtype == torch.float16

    def test_prefill_states_match_the_summed_states_output_and_decode(self):
        """Eager, float64: a prefill call leaves every state bitwise identical to the earlier
        output's and to a decode-mode call on the same block."""
        model = _float64_model(seed=0)
        cfg = model.config
        q = _recipe().PREFILL_QUERY_LEN
        ids = torch.randint(1, cfg.vocab_size, (1, q), dtype=torch.int32)

        def states_after(prefill: bool, summed_states: bool = False) -> list[torch.Tensor]:
            state = [t.double() if torch.is_tensor(t) else t for t in fresh_state(cfg)]
            model.set_prefill_mode(prefill)
            with pytest.MonkeyPatch.context() as mp:
                if summed_states:
                    forward = _summed_states_prefill_forward(Qwen3_5Extend.forward)
                    mp.setattr(Qwen3_5Extend, "forward", forward)
                kv, v, conv, rec, dims = state
                with torch.no_grad():
                    model(
                        ids,
                        torch.arange(q).to(torch.uint16).unsqueeze(0),
                        torch.zeros((1,), dtype=torch.int32),
                        causal_mask(CTX, 0, q).to(F64),
                        torch.ones(1, q, dtype=F64),
                        torch.zeros((1,), dtype=torch.int32),
                        SSMStateHandler.build_seed_selector(
                            dims["ring_width"], dims["kernel_window"], 0, q, dtype=F64
                        ),
                        kv,
                        v,
                        conv,
                        rec,
                    )
            model.set_prefill_mode(False)
            return state[:4]

        got = states_after(prefill=True)
        summed = states_after(prefill=True, summed_states=True)
        decode = states_after(prefill=False)
        for name, g, s, d in zip(STATE_NAMES, got, summed, decode, strict=True):
            assert g.abs().max().item() > 0, f"{name} was never written"
            assert torch.equal(g, s), f"{name} differs from the summed-states output"
            assert torch.equal(g, d), f"{name} differs from a decode-mode call"


# ---------------------------------------------------------------------------
# HuggingFace parity
# ---------------------------------------------------------------------------


def _psnr(reference: torch.Tensor, actual: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB between two logit tensors."""
    error = (reference - actual).pow(2).mean().item()
    if error == 0.0:
        return float("inf")
    peak = reference.abs().max().item() ** 2
    return 10.0 * math.log10(peak / error)


@pytest.fixture(scope="module")
def hf_pair():
    """The same weights loaded into HuggingFace's decoder and ours.

    Built from a tiny random checkpoint, so this needs no network. Embedding quantization is
    off, since int8 embeddings would dominate the error.
    """
    torch.manual_seed(3)
    cfg = tiny_config()
    hf = Qwen3_5ForCausalLM(cfg).to(torch.float32).eval()

    ios = Qwen3_5ForCausalLMForiOS(
        cfg, torch.device("cpu"), disable_embedding_quantization=True
    ).eval()
    state_dict = dict(hf.state_dict())
    ios._mutate_state_dict(state_dict)
    ios.load_state_dict(state_dict, assign=True, strict=True)
    return hf, ios, cfg


class TestHuggingFaceParity:
    """Our reauthored decoder against ``transformers``' own, on identical weights.

    The self-consistency tests above pin our graph against itself under different block
    walks; only this one pins it against the reference implementation.
    """

    def test_single_shot_prefill_matches_hf(self, hf_pair):
        hf, ios, cfg = hf_pair
        ids = torch.randint(1, cfg.vocab_size, (1, N_TOKENS), dtype=torch.int32)
        with torch.no_grad():
            expected = hf(ids.to(torch.long)).logits[0, -1].to(torch.float32)
        actual, _ = run_one_shot(ios, ids, cfg, N_TOKENS)
        assert expected.abs().max().item() > 1e-3
        assert _psnr(expected, actual.to(torch.float32)) > 40.0
        assert int(expected.argmax()) == int(actual.argmax())

    def test_forward_sequence_matches_hf_at_every_position(self, hf_pair):
        """The eval hook walks past a ``MAX_QUERY_LEN`` boundary; every position must match."""
        hf, ios, cfg = hf_pair
        n = MAX_QUERY_LEN + 36
        ids = torch.randint(1, cfg.vocab_size, (1, n), dtype=torch.int32)
        with torch.no_grad():
            expected = hf(ids.to(torch.long)).logits[0].to(torch.float32)
        actual = ios.forward_sequence(ids, ios.fresh_states(CTX, torch.float32))
        assert actual.shape == expected.shape
        assert _psnr(expected, actual) > 40.0
        assert torch.equal(expected.argmax(-1), actual.argmax(-1))

    def test_forward_sequence_continues_from_an_unaligned_offset(self, hf_pair):
        """Scoring a prefix, then the rest from its end, matches one call (decode's shape)."""
        _, ios, cfg = hf_pair
        n, split = MAX_QUERY_LEN + 36, 37
        ids = torch.randint(1, cfg.vocab_size, (1, n), dtype=torch.int32)
        whole = ios.forward_sequence(ids, ios.fresh_states(CTX, torch.float32))
        states = ios.fresh_states(CTX, torch.float32)
        head = ios.forward_sequence(ids[:, :split], states)
        tail = ios.forward_sequence(ids[:, split:], states, offset=split)
        assert _psnr(whole, torch.cat([head, tail])) > 100.0

    def test_blocked_walk_matches_hf(self, hf_pair):
        """A blocked walk must match HF."""
        hf, ios, cfg = hf_pair
        ids = torch.randint(1, cfg.vocab_size, (1, N_TOKENS), dtype=torch.int32)
        with torch.no_grad():
            expected = hf(ids.to(torch.long)).logits[0, -1].to(torch.float32)
        actual, _ = run_blocked(ios, ids, cfg, N_TOKENS)
        assert _psnr(expected, actual.to(torch.float32)) > 40.0
        assert int(expected.argmax()) == int(actual.argmax())


@pytest.mark.parametrize("rope_type", ["linear", "yarn"])
@pytest.mark.parametrize("model_cls", [Qwen3_5ForCausalLMForiOS, Qwen3_5HostRoPEForCausalLMForiOS])
def test_rejects_scaled_rope(model_cls, rope_type):
    """Both the gather table and the host rows are default RoPE, so scaling must not load."""
    cfg = tiny_config()
    cfg.rope_parameters = {"rope_type": rope_type, "rope_theta": 10000.0, "factor": 4.0}
    with pytest.raises(ValueError, match=f"Unsupported RoPE scaling.*{rope_type}"):
        model_cls(cfg, "meta")


# ---------------------------------------------------------------------------
# Host-computed multimodal RoPE (`--host-rope`)
# ---------------------------------------------------------------------------
#
# With `--host-rope` the graph takes `rope_cos`/`rope_sin` rows built from a (time, height,
# width) position per token instead of gathering a 1-D table from `position_ids`. The rows are
# pinned against HF's Qwen3.5 rotary embedding, for text and for image-grid positions; the
# graph is pinned against the default (gather) graph for text, and against HF's decoder for
# grid positions.

# The Qwen3.5-2B / 4B text config's RoPE (`config.json`, `text_config.rope_parameters`).
CHECKPOINT_ROPE = {
    "rope_type": "default",
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.25,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}


def checkpoint_rope_config() -> Qwen3_5TextConfig:
    """A text config with the checkpoint's head dim and RoPE parameters (no weights)."""
    cfg = Qwen3_5TextConfig(head_dim=256, rope_parameters=dict(CHECKPOINT_ROPE))
    cfg.max_position_embeddings = 32768
    return cfg


def grid_positions(prefix: int, grid_h: int, grid_w: int, suffix: int) -> torch.Tensor:
    """``(1, n, 3)`` positions of ``prefix`` text tokens, one ``grid_h x grid_w`` image, then
    ``suffix`` text tokens, as Qwen-VL's ``get_rope_index`` lays them out: the image keeps one
    time position and walks the grid on height and width, and text resumes after the image's
    largest coordinate."""
    rows = [[p, p, p] for p in range(prefix)]
    rows += [[prefix, prefix + h, prefix + w] for h in range(grid_h) for w in range(grid_w)]
    resume = prefix + max(grid_h, grid_w)
    rows += [[p, p, p] for p in range(resume, resume + suffix)]
    return torch.tensor(rows).unsqueeze(0)


def hf_rotary(cfg, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """HF's Qwen3.5 cos/sin for ``(1, n, 3)`` positions, ``(1, n, rotary_dim)`` float32."""
    rotary = Qwen3_5TextRotaryEmbedding(cfg)
    x = torch.zeros(1, dtype=torch.float32)
    return rotary(x, positions.permute(2, 0, 1))  # HF takes (3, B, n)


class TestHostRoPERows:
    """``host_rope_cos_sin`` (the runner's reference) against HF's rotary embedding."""

    def test_metadata_records_the_checkpoint_layout(self):
        assert mrope_config(checkpoint_rope_config()) == {
            "rotary_dim": 64,
            "rope_theta": 10_000_000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        }

    def test_missing_section_falls_back_to_hfs_default(self):
        cfg = Qwen3_5TextConfig(head_dim=256)
        assert "mrope_section" not in cfg.rope_parameters
        assert mrope_config(cfg)["mrope_section"] == [11, 11, 10]

    def test_interleaving_is_hfs_even_when_the_config_says_chunked(self):
        """HF's Qwen3.5 rotary embedding always interleaves; ``mrope_interleaved`` is ignored."""
        cfg = Qwen3_5TextConfig(
            head_dim=256, rope_parameters={**CHECKPOINT_ROPE, "mrope_interleaved": False}
        )
        assert mrope_config(cfg)["mrope_interleaved"] is True
        pos = grid_positions(3, 4, 5, 2)
        assert torch.equal(host_rope_cos_sin(cfg, pos, torch.float32)[0], hf_rotary(cfg, pos)[0])

    def test_text_rows_match_hf_exactly(self):
        cfg = checkpoint_rope_config()
        pos = text_mrope_positions(0, 32768)
        cos, sin = host_rope_cos_sin(cfg, pos, torch.float32)
        hf_cos, hf_sin = hf_rotary(cfg, pos)
        assert cos.shape == (1, 32768, 64)
        assert torch.equal(cos, hf_cos) and torch.equal(sin, hf_sin)

    @pytest.mark.parametrize(("prefix", "grid_h", "grid_w"), [(5, 4, 6), (0, 7, 3), (100, 16, 16)])
    def test_grid_rows_match_hf_exactly(self, prefix, grid_h, grid_w):
        cfg = checkpoint_rope_config()
        pos = grid_positions(prefix, grid_h, grid_w, suffix=4)
        assert not torch.equal(pos[..., 1], pos[..., 2]), "the grid must separate the axes"
        cos, sin = host_rope_cos_sin(cfg, pos, torch.float32)
        hf_cos, hf_sin = hf_rotary(cfg, pos)
        assert torch.equal(cos, hf_cos) and torch.equal(sin, hf_sin)

    @pytest.mark.parametrize("mutation", ["chunked", "swap_hw", "time_only"])
    def test_a_wrong_layout_breaks_grid_parity(self, mutation):
        """Mutation check: a layout that differs from HF's must fail the comparison above."""
        cfg = checkpoint_rope_config()
        pos = grid_positions(5, 4, 6, suffix=4)
        spec = mrope_config(cfg)
        axes = mrope_axis_map(32, spec["mrope_section"], interleaved=True)
        if mutation == "chunked":
            axes = mrope_axis_map(32, spec["mrope_section"], interleaved=False)
        elif mutation == "swap_hw":
            axes = [{1: 2, 2: 1}.get(a, a) for a in axes]
        else:
            axes = [0] * 32
        cos, _ = mrope_cos_sin(pos, rope_inv_freq(64, spec["rope_theta"]), axes, torch.float32)
        assert (cos - hf_rotary(cfg, pos)[0]).abs().max().item() > 0.1

    def test_text_rows_are_the_gather_tables_bits(self, monkeypatch):
        """For text, the host rows are the default export's in-graph table, in float16 too.

        The export builds the table without ``USE_HF_IMPL``, which this directory turns on to
        round the frequencies to the model dtype first."""
        monkeypatch.setenv("USE_HF_IMPL", "false")
        cfg = tiny_config(ctx=CTX)
        model = Qwen3_5ForCausalLMForiOS(cfg, torch.device("cpu")).eval()
        model.extend.rope.to(torch.float16)
        rows = host_rope_cos_sin(cfg, text_mrope_positions(0, CTX), torch.float16)
        assert torch.equal(rows[0][0], model.extend.rope.cos_cached)
        assert torch.equal(rows[1][0], model.extend.rope.sin_cached)


def _host_rope_twin(model: Qwen3_5ForCausalLMForiOS) -> Qwen3_5HostRoPEForCausalLMForiOS:
    """A float64 ``--host-rope`` model with ``model``'s weights (see ``_float64_model``)."""
    twin = Qwen3_5HostRoPEForCausalLMForiOS(model.config, torch.device("cpu")).eval().double()
    twin.load_state_dict(model.state_dict(), strict=True)
    return twin


class TestHostRoPEGraphParity:
    """The ``--host-rope`` graph against the default graph (text) and HF (grid positions)."""

    @pytest.mark.parametrize("n", [N_TOKENS, MAX_QUERY_LEN + 9])
    def test_text_logits_match_the_gather_graph(self, n):
        """float64, every position, across a ``MAX_QUERY_LEN`` block boundary: identical."""
        model = _float64_model(seed=n)
        host = _host_rope_twin(model)
        ids = torch.randint(1, model.config.vocab_size, (1, n), dtype=torch.int32)
        expected = model.forward_sequence(ids, model.fresh_states(CTX, F64))
        actual = host.forward_sequence(ids, host.fresh_states(CTX, F64))
        assert expected.abs().max().item() > 1e-3
        assert torch.equal(actual, expected)

    def test_text_logits_match_on_the_engine_block_protocol(self):
        """The decode walk (block-aligned starts, save/restore) through the host-rope graph."""
        prompt_len = 13
        model = _float64_model(seed=prompt_len)
        host = _host_rope_twin(model)
        cfg = model.config
        ids = torch.randint(1, cfg.vocab_size, (1, prompt_len + 6), dtype=torch.int32)
        reference = _one_shot_logits(model, cfg, ids)

        def host_block_call(_, state, block, start, flag):
            kv, v, conv, rec, dims = state
            q = block.shape[1]
            rope_cos, rope_sin = host_rope_cos_sin(cfg, text_mrope_positions(start, start + q), F64)
            with torch.no_grad():
                out = host(
                    block,
                    rope_cos,
                    rope_sin,
                    torch.tensor([start], dtype=torch.int32),
                    causal_mask(CTX, start, q).to(F64),
                    flag.to(F64).unsqueeze(0),
                    torch.tensor([start % dims["ring_width"]], dtype=torch.int32),
                    SSMStateHandler.build_seed_selector(
                        dims["ring_width"], dims["kernel_window"], start, q, dtype=F64
                    ),
                    kv,
                    v,
                    conv,
                    rec,
                )
            return out.reshape(q, -1)

        got = _engine_logits(model, cfg, ids, prompt_len, QUERY_LEN, block_call=host_block_call)
        scale = reference.abs().max().item()
        assert (got - reference).abs().max().item() < 1e-9 * scale

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_an_unfilled_axis_breaks_text_parity(self, axis, monkeypatch):
        """Mutation check: one axis left at 0 (an unwritten row) must fail the comparison above.
        Every axis drives at least one frequency (the tiny model has 4: T, H, W, T). A constant
        offset would not do: RoPE only sees position differences."""
        n = N_TOKENS
        model = _float64_model(seed=n)
        host = _host_rope_twin(model)
        ids = torch.randint(1, model.config.vocab_size, (1, n), dtype=torch.int32)
        expected = model.forward_sequence(ids, model.fresh_states(CTX, F64))

        def shifted(self, start, stop, dtype, device):
            pos = text_mrope_positions(start, stop, device).clone()
            pos[..., axis] = 0
            return host_rope_cos_sin(self.config, pos, dtype)

        monkeypatch.setattr(Qwen3_5HostRoPEForCausalLMForiOS, "_rope_args", shifted)
        actual = host.forward_sequence(ids, host.fresh_states(CTX, F64))
        # Parity is exact, so anything far above float64 rounding is a detected mutation. The
        # width axis, on the tiny model's 0.01 rad/token frequency, moves the logits least.
        assert (actual - expected).abs().max().item() > 1e-6 * expected.abs().max().item()

    @staticmethod
    def _hf_and_host(seed: int):
        """HF's decoder and a host-rope twin on the same weights, float64."""
        torch.manual_seed(seed)
        cfg = tiny_config()
        hf = Qwen3_5ForCausalLM(cfg).to(F64).eval()
        for p in hf.parameters():  # large enough that attention is far from uniform
            p.data = torch.randn_like(p) * 0.3
        host = Qwen3_5HostRoPEForCausalLMForiOS(
            cfg, torch.device("cpu"), disable_embedding_quantization=True
        ).eval()
        state_dict = dict(hf.state_dict())
        host._mutate_state_dict(state_dict)
        host.load_state_dict(state_dict, assign=True, strict=True)
        return hf, host.to(F64), cfg

    @staticmethod
    def _host_logits(host, cfg, ids, rope_cos, rope_sin) -> torch.Tensor:
        states = host.fresh_states(CTX, F64)
        args = list(host.block_forward_args(ids, states, 0))
        args[1], args[2] = rope_cos, rope_sin
        with torch.no_grad():
            return host(*args).reshape(ids.shape[1], -1)

    def test_grid_positions_match_hf(self):
        """Image-style positions through the whole graph agree with HF's decoder given the
        same ``(3, B, n)`` position ids; a wrong layout does not.

        The tolerance is HF's: its delta rule runs in float32 even for a float64 model, which
        leaves ~3e-6 relative error on text positions too. The mutations sit >100x above it."""
        hf, host, cfg = self._hf_and_host(seed=11)
        pos = grid_positions(prefix=3, grid_h=3, grid_w=4, suffix=3)
        n = pos.shape[1]
        assert n <= MAX_QUERY_LEN
        ids = torch.randint(1, cfg.vocab_size, (1, n), dtype=torch.int32)
        with torch.no_grad():
            expected = hf(ids.to(torch.long), position_ids=pos.permute(2, 0, 1)).logits[0]

        actual = self._host_logits(host, cfg, ids, *host_rope_cos_sin(cfg, pos, F64))
        scale = expected.abs().max().item()
        error = (actual - expected).abs().max().item()
        assert scale > 1e-3
        assert error < 1e-5 * scale

        # Mutation: the chunked layout gives the grid's frequencies to the wrong axes.
        spec = mrope_config(cfg)
        chunked = mrope_axis_map(spec["rotary_dim"] // 2, [2, 1, 1], interleaved=False)
        inv_freq = rope_inv_freq(spec["rotary_dim"], spec["rope_theta"])
        wrong = self._host_logits(host, cfg, ids, *mrope_cos_sin(pos, inv_freq, chunked, F64))
        assert (wrong - expected).abs().max().item() > 100 * error
        # ... and so does the 1-D table of the text positions (what the gather path feeds).
        text = self._host_logits(
            host, cfg, ids, *host_rope_cos_sin(cfg, text_mrope_positions(0, n), F64)
        )
        assert (text - expected).abs().max().item() > 100 * error


class TestHostRoPEExportContract:
    def test_graph_io_names_match_the_forward_signature(self):
        params = list(inspect.signature(Qwen3_5HostRoPEExtend.forward).parameters)[1:]
        inputs = list(Qwen3_5HostRoPEForCausalLMForiOS.export_input_names()[EXTEND_FUNCTION_NAME])
        states = list(Qwen3_5HostRoPEForCausalLMForiOS.export_state_names()[EXTEND_FUNCTION_NAME])
        assert params == inputs[:-1] + states + [inputs[-1]]

    def test_only_the_rope_inputs_differ_from_the_default(self):
        default = list(Qwen3_5ForCausalLMForiOS.export_input_names()[EXTEND_FUNCTION_NAME])
        host = list(Qwen3_5HostRoPEForCausalLMForiOS.export_input_names()[EXTEND_FUNCTION_NAME])
        at = default.index(POSITION_IDS_INPUT_NAME)
        assert host == default[:at] + [ROPE_COS_INPUT_NAME, ROPE_SIN_INPUT_NAME] + default[at + 1 :]
        for hook in ("export_state_names", "export_output_names", "export_state_classification"):
            assert (
                getattr(Qwen3_5HostRoPEForCausalLMForiOS, hook)()
                == getattr(Qwen3_5ForCausalLMForiOS, hook)()
            )

    def test_default_metadata_is_unchanged(self):
        """Without ``--host-rope`` the bundle carries no ``overrides``, as before."""
        recipe = _recipe()
        assert recipe._ios_metadata_extras() == {
            "states": {"conv_state": "fixed", "recurrent_state": "fixed"}
        }
        assert recipe._ios_metadata_extras(tiny_config(), host_rope=False) == (
            recipe._ios_metadata_extras()
        )

    def test_host_rope_metadata_records_the_table(self):
        recipe = _recipe()
        extras = recipe._ios_metadata_extras(checkpoint_rope_config(), host_rope=True)
        assert extras["states"] == recipe._ios_metadata_extras()["states"]
        assert extras["overrides"] == {"mrope": mrope_config(checkpoint_rope_config())}
        # JSON round trip: the bundle's metadata.json carries exactly this.
        assert json.loads(json.dumps(extras)) == extras
        with pytest.raises(ValueError, match="text config"):
            recipe._ios_metadata_extras(host_rope=True)

    def test_parser_defaults_to_the_gather_graph(self):
        parser = _recipe().build_parser()
        assert parser.parse_args(["--model", "m"]).host_rope is False
        assert parser.parse_args(["--model", "m", "--host-rope"]).host_rope is True

    def test_reference_inputs_follow_the_graph_contract(self):
        recipe = _recipe()
        cfg = tiny_config()
        for cls in (Qwen3_5ForCausalLMForiOS, Qwen3_5HostRoPEForCausalLMForiOS):
            model = cls(cfg, torch.device("cpu")).eval()
            inputs = recipe._forward_inputs(model, cfg, CTX, QUERY_LEN)
            names = list(cls.export_input_names()[EXTEND_FUNCTION_NAME])
            states = list(cls.export_state_names()[EXTEND_FUNCTION_NAME])
            assert list(inputs) == names[:-1] + states + [names[-1]]
            assert (
                len(recipe._build_palettization_inputs(model, cfg, CTX))
                == len(inspect.signature(cls.forward).parameters) - 1
            )
        rope_shape = (1, QUERY_LEN, _rotary_dim(cfg))
        for name in (ROPE_COS_INPUT_NAME, ROPE_SIN_INPUT_NAME):
            assert inputs[name].shape == rope_shape and inputs[name].dtype == torch.float16

    @pytest.mark.parametrize("host_rope", [False, True])
    def test_traced_graph_gathers_rope_only_by_default(self, host_rope):
        """The host-rope trace has no RoPE gather composite and takes the rows as inputs."""
        recipe = _recipe()
        cfg = tiny_config()
        model = recipe._model_class(host_rope)(cfg, torch.device("cpu")).eval()
        with torch.no_grad():
            program = torch.export.export(
                model.extend, args=(), kwargs=recipe._forward_inputs(model, cfg, CTX, QUERY_LEN)
            )
        targets = {str(node.target) for node in program.graph.nodes}
        gathers = any("rope_gather_cached_cos_sin" in t for t in targets)
        user_inputs = program.graph_signature.user_inputs
        assert gathers is not host_rope
        assert (POSITION_IDS_INPUT_NAME in user_inputs) is not host_rope
        assert (ROPE_COS_INPUT_NAME in user_inputs) is host_rope


# ---------------------------------------------------------------------------
# Swift fixture
# ---------------------------------------------------------------------------
#
# `MRoPEInputHandlerTests` (Swift) checks the runner's rows against these values, which come
# from `host_rope_cos_sin` and `mrope_cos_sin`. Regenerate after a deliberate change with
# `UPDATE_MROPE_FIXTURE=1 uv run pytest ... -k swift_fixture`.

SWIFT_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[5]
    / "swift/Tests/LanguageModelsTests/Resources/mrope_reference.json"
)


def _fixture_case(name: str, spec: dict, positions: torch.Tensor) -> dict:
    inv_freq = rope_inv_freq(spec["rotary_dim"], spec["rope_theta"])
    axes = mrope_axis_map(spec["rotary_dim"] // 2, spec["mrope_section"], spec["mrope_interleaved"])
    cos, sin = mrope_cos_sin(positions, inv_freq, axes, torch.float32)
    return {
        "name": name,
        "mrope": spec,
        "inv_freq": inv_freq.tolist(),
        "axes": axes,
        "positions": positions.tolist(),
        "cos": cos.tolist(),
        "sin": sin.tolist(),
    }


def _swift_fixture() -> dict:
    spec = mrope_config(checkpoint_rope_config())
    text = text_mrope_positions(0, 3)[0]
    tail = text_mrope_positions(32760, 32762)[0]
    grid = grid_positions(prefix=2, grid_h=2, grid_w=3, suffix=1)[0]
    # A host check that the checkpoint case is HF's table, not only ours.
    for positions in (text, tail, grid):
        cos, _ = host_rope_cos_sin(checkpoint_rope_config(), positions, torch.float32)
        assert torch.equal(cos, hf_rotary(checkpoint_rope_config(), positions[None])[0][0])
    chunked = {"rotary_dim": 16, "rope_theta": 10_000.0, "mrope_section": [2, 3, 3]}
    return {
        "cases": [
            _fixture_case("qwen3_5_text", spec, torch.cat([text, tail])),
            _fixture_case("qwen3_5_grid", spec, grid),
            _fixture_case(
                "chunked", {**chunked, "mrope_interleaved": False}, grid_positions(1, 2, 2, 1)[0]
            ),
        ]
    }


def test_swift_fixture_matches_python():
    fixture = _swift_fixture()
    if os.environ.get("UPDATE_MROPE_FIXTURE"):
        SWIFT_FIXTURE.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    committed = json.loads(SWIFT_FIXTURE.read_text())
    assert committed == json.loads(json.dumps(fixture)), (
        "the Swift M-RoPE fixture is stale; regenerate it (see above)"
    )


@pytest.mark.parametrize(
    ("model_class", "extend_class"),
    [
        (Qwen3_5ForCausalLMForiOS, Qwen3_5Extend),
        (Qwen3_5HostRoPEForCausalLMForiOS, Qwen3_5HostRoPEExtend),
    ],
)
def test_extend_forward_binds_the_export_input_names_in_order(model_class, extend_class):
    """The converter binds ``export_input_names()`` to ``forward``'s parameters by position, so
    the two must list the same inputs in the same order (the states bind by name)."""
    states = set(model_class.export_state_names()[EXTEND_FUNCTION_NAME])
    parameters = list(inspect.signature(extend_class.forward).parameters)[1:]
    inputs = [name for name in parameters if name not in states]
    assert inputs == list(model_class.export_input_names()[EXTEND_FUNCTION_NAME])
