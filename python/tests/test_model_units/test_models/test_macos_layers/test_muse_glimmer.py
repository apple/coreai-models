# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for macOS Muse Glimmer model.

Note: Muse Glimmer is not in our transformers version, so we cannot
do HF parity tests. These tests verify structural correctness, weight
loading, and numerical stability.
"""

from types import SimpleNamespace

import pytest
import torch

from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
    _sliding_window_mask,
)
from coreai_models.primitives.macos.cache import KVCache, RingKVCache, linear_window_causal_mask

from .._tiny_muse_glimmer import muse_glimmer_1_5_text_config, tiny_muse_glimmer_1_5_config

_DECODERS = (MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings)


def _make_glimmer_config(**overrides) -> SimpleNamespace:
    defaults = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=8,
        intermediate_size=128,
        vocab_size=200,
        max_position_embeddings=32,
        head_dim=16,
        attention_bias=False,
        hidden_activation="silu",
        rms_norm_eps=1e-5,
        sliding_window=8,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        output_multiplier=0.196,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta=[500000, 500000, 500000, 0, 500000, 500000, 500000, 0],
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_caches(
    config, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create global + sliding KV cache tensors for the Muse Glimmer model.

    Returns (global_k, global_v, sliding_k, sliding_v).
    """
    n_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    max_seq = config.max_position_embeddings
    window = config.sliding_window

    # Count layers per pool
    n_global = sum(1 for t in config.layer_types if t == "full_attention")
    n_sliding = sum(1 for t in config.layer_types if t == "sliding_attention")

    global_k = torch.zeros(n_global, 1, n_kv_heads, max_seq, head_dim, dtype=dtype)
    global_v = torch.zeros(n_global, 1, n_kv_heads, max_seq, head_dim, dtype=dtype)
    sliding_k = torch.zeros(n_sliding, 1, n_kv_heads, window, head_dim, dtype=dtype)
    sliding_v = torch.zeros(n_sliding, 1, n_kv_heads, window, head_dim, dtype=dtype)
    return global_k, global_v, sliding_k, sliding_v


class TestMuseGlimmerForCausalLM:
    """Test Muse Glimmer structural correctness and numerical stability."""

    def test_forward_produces_finite_output(self):
        config = _make_glimmer_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        model.to(torch.float32).eval()

        input_ids = torch.randint(0, 200, (1, 6))
        position_ids = torch.arange(6, dtype=torch.int32).unsqueeze(0)
        gk, gv, sk, sv = _make_caches(config)

        with torch.no_grad():
            out = model(input_ids, position_ids, gk, gv, sk, sv)

        assert out.shape == (1, 6, config.vocab_size)
        assert torch.isfinite(out).all()

    def test_logit_softcapping(self):
        """Logits should be bounded by softcap value."""
        config = _make_glimmer_config(final_logit_softcapping=20.0)
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        model.to(torch.float32).eval()

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        gk, gv, sk, sv = _make_caches(config)

        with torch.no_grad():
            out = model(input_ids, position_ids, gk, gv, sk, sv)

        assert out.abs().max() <= 20.0

    def test_output_multiplier_affects_output(self):
        """Different output_multiplier should produce different logits."""
        config1 = _make_glimmer_config(output_multiplier=1.0, final_logit_softcapping=None)
        config2 = _make_glimmer_config(output_multiplier=0.196, final_logit_softcapping=None)

        torch.manual_seed(42)
        model1 = MuseGlimmerForCausalLM(config1, model_device="cpu").to(torch.float32).eval()
        torch.manual_seed(42)
        model2 = MuseGlimmerForCausalLM(config2, model_device="cpu").to(torch.float32).eval()

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        gk1, gv1, sk1, sv1 = _make_caches(config1)
        gk2, gv2, sk2, sv2 = _make_caches(config2)

        with torch.no_grad():
            out1 = model1(input_ids, position_ids, gk1, gv1, sk1, sv1)
            out2 = model2(input_ids, position_ids, gk2, gv2, sk2, sv2)

        assert not torch.allclose(out1, out2, atol=1e-3)

    def test_gated_attention_structure(self):
        """Attention should have gate_proj with correct dimensions."""
        config = _make_glimmer_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        attn = model.model.layers[0].self_attn

        assert hasattr(attn, "gate_proj")
        n_heads = config.num_attention_heads
        head_dim = config.head_dim
        assert attn.gate_proj.weight.shape == (n_heads * head_dim, config.hidden_size)

    def test_sandwich_norms_structure(self):
        """Each layer should have 4 norms (pre+post for both attn and MLP)."""
        config = _make_glimmer_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        layer = model.model.layers[0]

        assert hasattr(layer, "input_layernorm")
        assert hasattr(layer, "post_attention_layernorm")
        assert hasattr(layer, "pre_feedforward_layernorm")
        assert hasattr(layer, "post_feedforward_layernorm")

    def test_per_layer_rope_control(self):
        """Local layers should have RoPE, global layers should not."""
        config = _make_glimmer_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")

        # Layer 0: sliding (has RoPE)
        assert model.model.layers[0].self_attn.has_rope is True
        assert model.model.layers[0].self_attn.is_sliding is True

        # Layer 3: full/global (no RoPE)
        assert model.model.layers[3].self_attn.has_rope is False
        assert model.model.layers[3].self_attn.is_sliding is False

    def test_sliding_window_pattern(self):
        """Should be [S,S,S,G] repeating."""
        config = _make_glimmer_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        pattern = [layer.self_attn.is_sliding for layer in model.model.layers]
        expected = [True, True, True, False, True, True, True, False]
        assert pattern == expected

    def test_deterministic_output(self):
        """Same input should produce same output."""
        config = _make_glimmer_config()
        torch.manual_seed(42)
        model = MuseGlimmerForCausalLM(config, model_device="cpu").to(torch.float32).eval()

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        gk1, gv1, sk1, sv1 = _make_caches(config)
        gk2, gv2, sk2, sv2 = _make_caches(config)

        with torch.no_grad():
            out1 = model(input_ids, position_ids, gk1, gv1, sk1, sv1)
            out2 = model(input_ids, position_ids, gk2, gv2, sk2, sv2)

        torch.testing.assert_close(out1, out2)

    def test_eager_step_past_the_ring_matches_decode(self):
        """One eager_step over several rings, as a scorer passes a whole window, gives the
        logits of a token-by-token decode through ``forward``, the exported ``main``."""
        config = _make_glimmer_config()
        torch.manual_seed(0)
        model = MuseGlimmerForCausalLM(config, model_device="cpu").to(torch.float32).eval()
        input_ids = torch.randint(0, config.vocab_size, (1, 3 * config.sliding_window + 3))

        with torch.no_grad():
            state = model.new_eager_state(dtype=torch.float32, device="cpu")
            eager = model.eager_step(input_ids.to(torch.int32), state)
            caches = _make_caches(config)
            decoded = torch.cat(
                [
                    model(
                        input_ids[:, t : t + 1],
                        torch.arange(t + 1, dtype=torch.int32).unsqueeze(0),
                        *caches,
                    )
                    for t in range(input_ids.shape[1])
                ],
                dim=1,
            )

        assert state.offset == input_ids.shape[1]
        torch.testing.assert_close(eager, decoded, rtol=1e-4, atol=1e-4)

    def test_mutate_state_dict_normalizes_keys(self):
        """_mutate_state_dict should handle both raw and stripped key forms."""
        config = _make_glimmer_config(
            num_hidden_layers=1, layer_types=["sliding_attention"], layer_rope_theta=[500000]
        )
        model = MuseGlimmerForCausalLM(config, model_device="cpu")

        # Simulate raw checkpoint keys
        sd = {}
        sd["model.language_model.embed_tokens.weight"] = torch.randn(200, 64)
        sd["model.language_model.layers.0.self_attn.q_proj.weight"] = torch.randn(64, 64)
        sd["model.language_model.layers.0.self_attn.k_proj.weight"] = torch.randn(32, 64)
        sd["model.language_model.layers.0.self_attn.v_proj.weight"] = torch.randn(32, 64)
        sd["model.language_model.layers.0.self_attn.o_proj.weight"] = torch.randn(64, 64)
        sd["model.language_model.layers.0.self_attn.gate_proj.weight"] = torch.randn(64, 64)
        sd["model.vision_tower.layers.0.attn.q_proj.weight"] = torch.randn(64, 64)
        sd["lm_head.weight"] = torch.randn(200, 64)

        model._mutate_state_dict(sd)

        assert "model.embed_tokens.weight" in sd
        assert "model.layers.0.self_attn.q_proj.weight" in sd
        assert "lm_head.weight" in sd
        assert "model.vision_tower.layers.0.attn.q_proj.weight" not in sd
        assert "model.language_model.embed_tokens.weight" not in sd

    def test_mutate_state_dict_stripped_keys(self):
        """_mutate_state_dict should handle already-stripped keys."""
        config = _make_glimmer_config(
            num_hidden_layers=1, layer_types=["sliding_attention"], layer_rope_theta=[500000]
        )
        model = MuseGlimmerForCausalLM(config, model_device="cpu")

        sd = {}
        sd["layers.0.self_attn.q_proj.weight"] = torch.randn(64, 64)
        sd["embed_tokens.weight"] = torch.randn(200, 64)
        sd["norm.weight"] = torch.randn(64)
        sd["lm_head.weight"] = torch.randn(200, 64)

        model._mutate_state_dict(sd)

        assert "model.layers.0.self_attn.q_proj.weight" in sd
        assert "model.embed_tokens.weight" in sd
        assert "model.norm.weight" in sd
        assert "lm_head.weight" in sd

    def test_qk_scale_factor(self):
        """qk_scale_factor should be stored on attention and applied to Q."""
        config = _make_glimmer_config(qk_scale_factor=3.87)
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        attn = model.model.layers[0].self_attn
        assert attn.qk_scale_factor == pytest.approx(3.87, rel=1e-5)
        assert hasattr(attn, "qk_norm")


class TestMuseGlimmer15Config:
    """The published configs build both decoders; values the decoder would ignore are refused."""

    @pytest.mark.parametrize("model_class", _DECODERS)
    @pytest.mark.parametrize(
        "release, num_layers",
        [("1.5", None), ("1.0", None), ("1.5", 6)],
        ids=["1.5", "1.0", "1.5-6"],
    )
    def test_published_configs_pass_the_checks(self, model_class, release, num_layers):
        """``num_layers`` is the --num-layers override, which trims the per-layer lists too."""
        text = muse_glimmer_1_5_text_config()
        if release == "1.0":  # the only text keys where 1.0's config.json differs
            text.update(max_position_embeddings=131072, pad_token_id=None)
        config = model_class._get_reauthored_config(
            SimpleNamespace(text_config=SimpleNamespace(**text)), num_layers=num_layers
        )
        assert config.num_hidden_layers == len(config.layer_rope_theta) == (num_layers or 52)
        model = model_class(config, model_device="meta")
        # NoPE exactly on the full-attention layers.
        assert [layer.self_attn.has_rope for layer in model.model.layers] == [
            kind == "sliding_attention" for kind in config.layer_types
        ]

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"rope_parameters": {"rope_theta": 500000.0, "rope_type": "yarn"}}, "rope_type"),
            ({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}, "RoPE base"),
            ({"attention_bias": True}, "attention_bias"),
            ({"hidden_activation": "gelu_pytorch_tanh"}, "hidden_activation"),
            ({"layer_types": ["sliding_attention", "chunked_attention"] * 4}, "unsupported layer"),
            ({"layer_rope_theta": None}, "layer_rope_theta has no entries"),
            ({"layer_rope_theta": [500000.0] * 7}, "layer_rope_theta has 7 entries"),
            ({"layer_rope_theta": [0.0] + [500000.0] * 7}, "layer 0 is sliding_attention"),
            ({"layer_rope_theta": [500000.0] * 8}, "layer 3 is full_attention"),
        ],
    )
    def test_refuses_unsupported_text_config(self, override, match):
        config = tiny_muse_glimmer_1_5_config()
        vars(config).update(override)
        for model_class in _DECODERS:
            with pytest.raises(ValueError, match=match):
                model_class(config, model_device="meta")


_WINDOW = 8
_OFFSET = 2 * _WINDOW  # the ring has wrapped twice, so every row's p - W is cached


@pytest.mark.parametrize(
    "ring, query_len",
    [(True, 1), (True, _WINDOW), (False, 1), (False, _WINDOW)],
    ids=["ring-decode", "ring-prefill", "linear-decode", "linear-prefill"],
)
def test_sliding_window_boundary(ring, query_len):
    """A sliding query at p reads the keys at (p - W, p]: perturbing the cached key at p - W leaves
    its row unchanged, perturbing p - W + 1 changes it. The ring is the text decoder's cache; the
    linear cache with the window in SDPA is the VL decoder's."""
    config = tiny_muse_glimmer_1_5_config(sliding_window=_WINDOW)
    model_class = MuseGlimmerForCausalLM if ring else MuseGlimmerForCausalLMEmbeddings
    attn = model_class(config, model_device="cpu").float().eval().model.layers[0].self_attn
    assert attn.is_sliding == ring  # layer 0 is sliding; the linear path masks the window
    torch.manual_seed(0)
    capacity = _WINDOW if ring else _OFFSET + query_len
    x = torch.randn(1, query_len, config.hidden_size)
    kv = torch.randn(2, 1, 1, config.num_key_value_heads, capacity, config.head_dim)
    position_ids = torch.arange(_OFFSET + query_len, dtype=torch.int32).unsqueeze(0)

    def attend(position: int | None = None) -> torch.Tensor:
        k, v = kv.clone()
        if position is not None:
            index = position % _WINDOW if ring else position
            k[0, 0, :, index] += 1.0
            v[0, 0, :, index] += 1.0
        with torch.no_grad():
            if not ring:
                mask = linear_window_causal_mask(query_len, capacity, _OFFSET, _WINDOW, x.device)
                return attn(
                    x,
                    position_ids,
                    _OFFSET,
                    query_len,
                    global_cache=KVCache(k, v),
                    attn_mask=mask,
                )
            prefill = query_len > 1
            mask = _sliding_window_mask(prefill, query_len, capacity, _OFFSET, _WINDOW, x.device)
            ring_cache = RingKVCache(k, v)
            return attn(
                x,
                position_ids,
                _OFFSET,
                query_len,
                sliding_kv_cache=ring_cache,
                sliding_mask=mask,
                prefill_mode=prefill,
            )

    base = attend()
    for row in range(query_len):
        p = _OFFSET + row
        # Outside the window the key gets exactly zero weight, so the row is unchanged.
        torch.testing.assert_close(attend(p - _WINDOW)[:, row], base[:, row], rtol=0, atol=1e-6)
        if p - _WINDOW + 1 < _OFFSET:  # otherwise that key is in this chunk, not the cache
            assert (attend(p - _WINDOW + 1)[:, row] - base[:, row]).abs().max() > 1e-3
