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
from transformers import AutoConfig

from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
    _sliding_window_mask,
)
from coreai_models.models.registry import _register_novel_configs
from coreai_models.primitives.macos.cache import KVCache, RingKVCache

from .._tiny_muse_glimmer import (
    MUSE_GLIMMER_1_5_DIR,
    muse_glimmer_1_5_text_config,
    tiny_muse_glimmer_1_5_config,
)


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
    """The published 1.5 config loads, builds the 1.0 decoder, and refuses unsupported values."""

    def test_published_config_loads_through_the_shims(self):
        _register_novel_configs()
        config = AutoConfig.from_pretrained(MUSE_GLIMMER_1_5_DIR)
        text = config.text_config
        assert config.model_type == "muse_glimmer"
        assert text.model_type == "muse_glimmer_text"
        assert text.num_hidden_layers == len(text.layer_types) == len(text.layer_rope_theta) == 52
        assert text.layer_types == (["sliding_attention"] * 3 + ["full_attention"]) * 13
        # NoPE exactly on the full-attention layers.
        assert [theta == 0 for theta in text.layer_rope_theta] == [
            kind == "full_attention" for kind in text.layer_types
        ]
        assert text.sliding_window == 2048
        assert text.max_position_embeddings == 1048576
        vision = config.vision_config
        use_ij = (
            vision["use_ij_pos_encoding"]
            if isinstance(vision, dict)
            else vision.use_ij_pos_encoding
        )
        assert use_ij is True
        assert config.image_token_id == 200092

    def test_tiny_decoder_from_the_published_text_config(self):
        config = tiny_muse_glimmer_1_5_config()
        model = MuseGlimmerForCausalLM(config, model_device="cpu")
        attentions = [layer.self_attn for layer in model.model.layers]
        assert [a.is_sliding for a in attentions] == [True, True, True, False] * 2
        assert [a.has_rope for a in attentions] == [True, True, True, False] * 2
        assert (model.model.n_sliding_layers, model.model.n_global_layers) == (6, 2)
        assert attentions[0].qk_scale_factor == 3.87
        assert model.model.output_multiplier == pytest.approx(0.19611613513818404)
        assert model._softcap == 20.0

    def test_reauthored_config_caps_the_context(self):
        text = SimpleNamespace(**muse_glimmer_1_5_text_config())
        reauthored = MuseGlimmerForCausalLM._get_reauthored_config(
            SimpleNamespace(text_config=text), max_context_length=131072
        )
        assert reauthored.max_position_embeddings == 131072

    @pytest.mark.parametrize("num_layers", [2, 4])
    @pytest.mark.parametrize(
        "model_class", [MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings]
    )
    def test_truncated_1_5_config_passes_the_checks(self, model_class, num_layers):
        """A --num-layers override trims the per-layer lists with num_hidden_layers.

        The LLM export and the VLM text decoder (vlm/export.py) both reach the config through
        ``_get_reauthored_config``, and the decoder runs the config checks when it is built.
        """
        text = SimpleNamespace(**muse_glimmer_1_5_text_config())
        config = model_class._get_reauthored_config(
            SimpleNamespace(text_config=text), num_layers=num_layers
        )
        assert config.num_hidden_layers == num_layers
        assert len(config.layer_types) == len(config.layer_rope_theta) == num_layers
        model = model_class(config, model_device="meta")
        assert len(model.model.layers) == num_layers

    @pytest.mark.parametrize(
        "model_class", [MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings]
    )
    def test_1_0_config_passes_the_checks(self, model_class):
        """The 1.0 checkpoint (`meta-models/Muse-Glimmer-30B`) still builds under the config checks.

        Its config.json differs from the 1.5 fixture only in these text keys (the vision side lacks
        `use_ij_pos_encoding` and `video_compression_ratio`); the per-layer lists are identical.
        """
        text_dict = muse_glimmer_1_5_text_config()
        text_dict.update(max_position_embeddings=131072, pad_token_id=None)
        config = model_class._get_reauthored_config(
            SimpleNamespace(text_config=SimpleNamespace(**text_dict))
        )
        model = model_class(config, model_device="meta")
        assert len(model.model.layers) == 52

    @pytest.mark.parametrize(
        "model_class", [MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings]
    )
    @pytest.mark.parametrize(
        "override, match",
        [
            ({"rope_parameters": {"rope_theta": 500000.0, "rope_type": "yarn"}}, "rope_type"),
            ({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}, "RoPE base"),
            ({"attention_bias": True}, "attention_bias"),
            ({"hidden_activation": "gelu_pytorch_tanh"}, "hidden_activation"),
            (
                {"layer_types": ["sliding_attention", "chunked_attention"] * 4},
                "unsupported layer types",
            ),
            ({"layer_rope_theta": [500000.0] * 7}, "layer_rope_theta has 7 entries"),
            (
                {"layer_rope_theta": [0.0] + [500000.0] * 7},
                "layer 0 is sliding_attention with layer_rope_theta 0",
            ),
            (
                {"layer_rope_theta": [500000.0] * 8},
                "layer 3 is full_attention with layer_rope_theta 500000.0",
            ),
        ],
    )
    def test_refuses_unsupported_text_config(self, model_class, override, match):
        config = tiny_muse_glimmer_1_5_config(**override)
        with pytest.raises(ValueError, match=match):
            model_class(config, model_device="cpu")

    @pytest.mark.parametrize(
        "model_class", [MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings]
    )
    def test_refuses_a_config_without_layer_rope_theta(self, model_class):
        config = tiny_muse_glimmer_1_5_config()
        del config.layer_rope_theta
        with pytest.raises(ValueError, match="layer_rope_theta has no entries"):
            model_class(config, model_device="cpu")


class TestSlidingWindowBoundary:
    """A sliding query at position p reads the keys at (p - W, p]: the key at p - W is outside
    the window and the key at p - W + 1 is inside it.

    Each check perturbs one cached key and value and compares the sliding layer's attention
    output at the query row. Covers the text decoder's ring cache (prefill concat with a
    chunk, decode write-first) and the VL decoder's linear cache with the SDPA window.
    """

    WINDOW = 8
    # The ring has wrapped twice, so every row's p - W is a cached position.
    OFFSET = 2 * WINDOW

    @classmethod
    def _config(cls):
        return tiny_muse_glimmer_1_5_config(sliding_window=cls.WINDOW)

    @classmethod
    def _attend(cls, attn, x, k, v, *, ring: bool):
        query_len = x.shape[1]
        offset = cls.OFFSET
        position_ids = torch.arange(offset + query_len, dtype=torch.int32).unsqueeze(0)
        k, v = k.clone(), v.clone()
        with torch.no_grad():
            if ring:
                prefill = query_len > 1
                mask = _sliding_window_mask(
                    prefill, query_len, k.shape[3], offset, cls.WINDOW, x.device
                )
                return attn(
                    x,
                    position_ids,
                    offset,
                    query_len,
                    sliding_kv_cache=RingKVCache(k, v),
                    sliding_mask=mask,
                    prefill_mode=prefill,
                )
            return attn(x, position_ids, offset, query_len, global_cache=KVCache(k, v))

    @classmethod
    def _perturb(cls, k, v, position, *, ring: bool):
        index = position % cls.WINDOW if ring else position
        k, v = k.clone(), v.clone()
        k[0, 0, :, index] += 1.0
        v[0, 0, :, index] += 1.0
        return k, v

    @pytest.mark.parametrize(
        "ring, query_len",
        [(True, 1), (True, WINDOW), (False, 1), (False, WINDOW)],
        ids=["ring-decode", "ring-prefill", "linear-decode", "linear-prefill"],
    )
    def test_only_keys_inside_the_window_are_read(self, ring, query_len):
        config = self._config()
        if ring:
            model = MuseGlimmerForCausalLM(config, model_device="cpu").float().eval()
        else:
            model = MuseGlimmerForCausalLMEmbeddings(config, model_device="cpu").float().eval()
        attn = model.model.layers[0].self_attn  # layer 0 is sliding in the 1.5 pattern
        if ring:
            assert attn.is_sliding
        else:
            # The embeddings variant keeps the layer in the linear cache, with the window in SDPA.
            assert not attn.is_sliding
            assert attn.sdpa.window_size == self.WINDOW

        torch.manual_seed(0)
        n_kv, head_dim = config.num_key_value_heads, config.head_dim
        capacity = self.WINDOW if ring else self.OFFSET + query_len
        x = torch.randn(1, query_len, config.hidden_size)
        k = torch.randn(1, 1, n_kv, capacity, head_dim)
        v = torch.randn(1, 1, n_kv, capacity, head_dim)
        base = self._attend(attn, x, k, v, ring=ring)

        for row in range(query_len):
            p = self.OFFSET + row
            outside = self._perturb(k, v, p - self.WINDOW, ring=ring)
            out = self._attend(attn, x, *outside, ring=ring)
            # Outside the window the key is masked to exactly zero weight, so the row is unchanged.
            torch.testing.assert_close(out[:, row], base[:, row], rtol=0, atol=1e-6)

            if p - self.WINDOW + 1 >= self.OFFSET:
                continue  # that key is in this chunk, not the cache
            inside = self._perturb(k, v, p - self.WINDOW + 1, ring=ring)
            out = self._attend(attn, x, *inside, ring=ring)
            assert (out[:, row] - base[:, row]).abs().max() > 1e-3
