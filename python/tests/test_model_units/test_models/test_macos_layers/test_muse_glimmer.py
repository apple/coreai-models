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
)

from .._tiny_muse_glimmer import muse_glimmer_1_5_text_config, tiny_muse_glimmer_1_5_config

_DECODERS = (MuseGlimmerForCausalLM, MuseGlimmerForCausalLMEmbeddings)


def _make_glimmer_config(**overrides) -> SimpleNamespace:
    """The tiny published-1.5 config (8 layers, window 64); see ``tiny_muse_glimmer_1_5_config``."""
    return tiny_muse_glimmer_1_5_config(**overrides)


def _make_caches(
    config, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create global + sliding KV cache tensors for the Muse Glimmer model.

    Returns (global_k, global_v, sliding_k, sliding_v).
    """
    return MuseGlimmerForCausalLM.create_cache_tensors(
        config, dtype, config.max_position_embeddings
    )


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
