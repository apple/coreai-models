# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the FastVLM text decoder (``inputs_embeds`` variant of Qwen2).

All tests use tiny configs with random weights: no Hugging Face downloads.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM as HFQwen2ForCausalLM

from coreai_models._constants import MAIN_GRAPH_NAME
from coreai_models.models.base import TraceSpec
from coreai_models.models.macos.fastvlm import FastVLMForCausalLMEmbeddings
from coreai_models.primitives.macos.cache import KVCache

_TINY = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "vocab_size": 100,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
}
_ROPE_THETA = 1_000_000.0

STATIC_SPEC = TraceSpec(max_context_length=64, cache_seq_len=64)
DYNAMIC_SPEC = TraceSpec(max_context_length=64, cache_seq_len=32)


def _flat_config(**overrides) -> SimpleNamespace:
    """A config shaped like FastVLM's config.json: the text fields at the top level."""
    return SimpleNamespace(**{**_TINY, "rope_theta": _ROPE_THETA, **overrides})


def _model(**overrides) -> FastVLMForCausalLMEmbeddings:
    config = FastVLMForCausalLMEmbeddings._get_reauthored_config(_flat_config(**overrides))
    return FastVLMForCausalLMEmbeddings(config, model_device="cpu").eval()


def _hf_model(**overrides) -> HFQwen2ForCausalLM:
    torch.manual_seed(0)
    rope = {"rope_type": "default", "rope_theta": _ROPE_THETA}
    config = Qwen2Config(**{**_TINY, **overrides}, rope_parameters=rope)
    return HFQwen2ForCausalLM(config).eval()


def _parity_pair(
    dtype: torch.dtype, **overrides
) -> tuple[FastVLMForCausalLMEmbeddings, HFQwen2ForCausalLM]:
    """A random HF Qwen2 and our decoder, strictly loaded with the same weights."""
    hf_model = _hf_model(**overrides).to(dtype)
    model = _model(**overrides).to(dtype)
    state_dict = dict(hf_model.state_dict())
    model._mutate_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=True)
    return model, hf_model


def _run_pair(
    model: FastVLMForCausalLMEmbeddings,
    hf_model: HFQwen2ForCausalLM,
    dtype: torch.dtype,
    chunks: tuple[int, ...] = (8,),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Our logits, fed ``chunks`` tokens at a time through the cache, and HF's in one pass."""
    seq_len = sum(chunks)
    torch.manual_seed(1)
    inputs_embeds = torch.randn(1, seq_len, _TINY["hidden_size"], dtype=dtype)
    position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
    k_cache, v_cache = KVCache.create_cache_tensors(model.config, dtype=dtype)

    ours = []
    end = 0
    with torch.no_grad():
        for chunk in chunks:
            start, end = end, end + chunk
            ours.append(model(inputs_embeds[:, start:end], position_ids[:, :end], k_cache, v_cache))
        hf_logits = hf_model(inputs_embeds=inputs_embeds, position_ids=position_ids.long()).logits
    return torch.cat(ours, dim=1), hf_logits


def _checkpoint(prefix: str = "model.", num_layers: int = 2, bias: bool = True) -> dict:
    """A FastVLM-shaped state dict whose decoder keys start with ``prefix``."""
    hidden, kv_dim = 64, 32
    dims = {"q_proj": hidden, "k_proj": kv_dim, "v_proj": kv_dim}
    state_dict = {
        f"{prefix}embed_tokens.weight": torch.randn(100, hidden),
        f"{prefix}norm.weight": torch.randn(hidden),
        "lm_head.weight": torch.randn(100, hidden),
        "model.vision_tower.vision_tower.model.head.proj": torch.randn(4, 4),
        "model.mm_projector.0.weight": torch.randn(4, 4),
        "model.mm_projector.0.bias": torch.randn(4),
    }
    for i in range(num_layers):
        layer = f"{prefix}layers.{i}"
        for proj, dim in dims.items():
            state_dict[f"{layer}.self_attn.{proj}.weight"] = torch.randn(dim, hidden)
            if bias:
                state_dict[f"{layer}.self_attn.{proj}.bias"] = torch.randn(dim)
        state_dict[f"{layer}.self_attn.o_proj.weight"] = torch.randn(hidden, hidden)
        state_dict[f"{layer}.mlp.gate_proj.weight"] = torch.randn(128, hidden)
        state_dict[f"{layer}.mlp.up_proj.weight"] = torch.randn(128, hidden)
        state_dict[f"{layer}.mlp.down_proj.weight"] = torch.randn(hidden, 128)
        state_dict[f"{layer}.input_layernorm.weight"] = torch.randn(hidden)
        state_dict[f"{layer}.post_attention_layernorm.weight"] = torch.randn(hidden)
    return state_dict


class TestHuggingFaceParity:
    """Our decoder against HF Qwen2, both fed the same ``inputs_embeds``."""

    @pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, 1e-5), (torch.float16, 5e-3)])
    @pytest.mark.parametrize("tie_word_embeddings", [False, True])
    def test_logits(self, dtype, tolerance, tie_word_embeddings):
        model, hf_model = _parity_pair(dtype, tie_word_embeddings=tie_word_embeddings)
        ours, theirs = _run_pair(model, hf_model, dtype)
        assert ours.shape == (1, 8, _TINY["vocab_size"])
        torch.testing.assert_close(ours, theirs, atol=tolerance, rtol=tolerance)

    def test_decoding_through_the_cache(self):
        """A prefill and two one-token steps give the logits of a single HF pass."""
        model, hf_model = _parity_pair(torch.float32)
        ours, theirs = _run_pair(model, hf_model, torch.float32, chunks=(6, 1, 1))
        torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-5)

    def test_tied_lm_head_is_the_embedding_table(self):
        """The decoder has no embedding table, so a tied head keeps its own copy of it."""
        model, hf_model = _parity_pair(torch.float32, tie_word_embeddings=True)
        assert torch.equal(model.lm_head.weight, hf_model.model.embed_tokens.weight)
        assert not hasattr(model.model, "embed_tokens")


class TestMutateStateDict:
    # Bare `model.*` is what the FastVLM checkpoints use; the wrapped form is also accepted.
    @pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
    def test_result_loads_strictly(self, prefix):
        model = _model()
        state_dict = _checkpoint(prefix)
        norm = state_dict[f"{prefix}norm.weight"]
        o_proj = state_dict[f"{prefix}layers.1.self_attn.o_proj.weight"]

        model._mutate_state_dict(state_dict)

        assert set(state_dict) == set(model.state_dict())
        assert state_dict["model.norm.weight"] is norm
        assert state_dict["model.layers.1.self_attn.o_proj.weight"] is o_proj
        model.load_state_dict(state_dict, strict=True)

    @pytest.mark.parametrize("dropped", ["vision_tower", "mm_projector", "embed_tokens"])
    def test_drops_weights_of_other_components(self, dropped):
        state_dict = _checkpoint()
        assert any(dropped in key for key in state_dict)
        _model()._mutate_state_dict(state_dict)
        assert not any(dropped in key for key in state_dict)

    @pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
    @pytest.mark.parametrize("bias", [True, False])
    def test_fuses_qkv_in_order(self, prefix, bias):
        model = _model(attention_bias=bias)
        state_dict = _checkpoint(prefix, bias=bias)
        kinds = ["weight", "bias"] if bias else ["weight"]
        expected = {
            f"model.layers.{i}.self_attn.qkv_proj.{kind}": torch.cat(
                [
                    state_dict[f"{prefix}layers.{i}.self_attn.{proj}.{kind}"]
                    for proj in ("q_proj", "k_proj", "v_proj")
                ]
            )
            for i in range(2)
            for kind in kinds
        }

        model._mutate_state_dict(state_dict)

        assert {key for key in state_dict if "qkv_proj" in key} == set(expected)
        for key, tensor in expected.items():
            assert torch.equal(state_dict[key], tensor), key
        assert not any(p in key for key in state_dict for p in (".q_proj", ".k_proj", ".v_proj"))
        model.load_state_dict(state_dict, strict=True)

    def test_drops_bias_the_config_does_not_expect(self):
        model = _model(attention_bias=False)
        state_dict = _checkpoint(bias=True)
        model._mutate_state_dict(state_dict)
        assert not any("self_attn" in key and key.endswith(".bias") for key in state_dict)
        model.load_state_dict(state_dict, strict=True)

    @pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
    def test_promotes_embed_tokens_when_tied_without_lm_head(self, prefix):
        model = _model(tie_word_embeddings=True)
        state_dict = _checkpoint(prefix)
        del state_dict["lm_head.weight"]
        embedding_table = state_dict[f"{prefix}embed_tokens.weight"].clone()

        model._mutate_state_dict(state_dict)

        assert torch.equal(state_dict["lm_head.weight"], embedding_table)
        assert not any("embed_tokens" in key for key in state_dict)
        model.load_state_dict(state_dict, strict=True)

    @pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
    def test_keeps_a_stored_lm_head_when_tied(self, prefix):
        model = _model(tie_word_embeddings=True)
        state_dict = _checkpoint(prefix)
        lm_head = state_dict["lm_head.weight"]

        model._mutate_state_dict(state_dict)

        assert state_dict["lm_head.weight"] is lm_head
        assert not any("embed_tokens" in key for key in state_dict)

    def test_missing_lm_head_stays_missing_when_untied(self):
        """An untied head cannot be recovered from the embeddings, so the load must fail."""
        model = _model(tie_word_embeddings=False)
        state_dict = _checkpoint()
        del state_dict["lm_head.weight"]

        model._mutate_state_dict(state_dict)

        assert "lm_head.weight" not in state_dict
        assert not any("embed_tokens" in key for key in state_dict)
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            model.load_state_dict(state_dict, strict=True)

    def test_rejects_a_state_dict_with_no_layers(self):
        with pytest.raises(ValueError, match="invalid state_dict"):
            _model()._mutate_state_dict(_checkpoint(num_layers=0))


class TestReauthoredConfig:
    @staticmethod
    def _reauthor(config, **kwargs):
        return FastVLMForCausalLMEmbeddings._get_reauthored_config(config, **kwargs)

    def test_flat_config(self):
        config = _flat_config(rope_theta=10_000, rope_scaling={"rope_type": "default"})
        text_config = self._reauthor(config)
        assert text_config is config
        assert text_config.rope_theta == 10_000.0
        assert text_config.rope_scaling is None
        assert text_config.max_position_embeddings == _TINY["max_position_embeddings"]
        assert text_config.num_hidden_layers == _TINY["num_hidden_layers"]

    @pytest.mark.parametrize("field", ["text_config", "llm_config"])
    def test_nested_config(self, field):
        """The text config is unwrapped, and takes the outer config's embedding tying."""
        inner = _flat_config(tie_word_embeddings=False)
        outer = SimpleNamespace(**{field: inner}, tie_word_embeddings=True)
        text_config = self._reauthor(outer, max_context_length=16, num_layers=1)
        assert text_config is inner
        assert text_config.tie_word_embeddings is True
        assert text_config.max_position_embeddings == 16
        assert text_config.num_hidden_layers == 1

    def test_rope_theta_defaults_to_the_fastvlm_value(self):
        config = _flat_config()
        del config.rope_theta
        assert self._reauthor(config).rope_theta == _ROPE_THETA

    def test_overrides_reach_the_model(self):
        config = self._reauthor(_flat_config(), max_context_length=16, num_layers=1)
        assert config.max_position_embeddings == 16
        model = FastVLMForCausalLMEmbeddings(config, model_device="meta")
        assert len(model.model.layers) == 1
        k_cache, _ = KVCache.create_cache_tensors(config)
        assert k_cache.shape == (1, 1, 2, 16, 16)


class TestExportContract:
    def test_input_names(self):
        assert _model().export_input_names() == {MAIN_GRAPH_NAME: ("inputs_embeds", "position_ids")}

    @pytest.mark.parametrize("spec", [STATIC_SPEC, DYNAMIC_SPEC], ids=["static", "dynamic"])
    def test_hooks_agree(self, spec):
        model = _model()
        refs = model.build_reference_inputs(model.config, torch.float16, spec)
        shapes = model.build_dynamic_shapes(model.config, spec)
        model.validate_export_contract(refs, shapes)

        assert list(refs) == list(shapes) == [MAIN_GRAPH_NAME]
        inputs = refs[MAIN_GRAPH_NAME]
        assert list(inputs) == list(inspect.signature(model.forward).parameters)
        assert inputs["inputs_embeds"].shape == (1, spec.query_len, _TINY["hidden_size"])
        assert inputs["inputs_embeds"].dtype == torch.float16
        assert inputs["position_ids"].shape == (1, spec.query_len + spec.offset)
        for name in ("k_cache", "v_cache"):
            assert inputs[name].shape == (2, 1, 2, spec.cache_seq_len, 16)
            assert inputs[name].dtype == torch.float16

    def test_static_cache_is_pinned(self):
        model = _model()
        shapes = model.build_dynamic_shapes(model.config, STATIC_SPEC)[MAIN_GRAPH_NAME]
        assert shapes["k_cache"] is None
        assert shapes["v_cache"] is None
        # Only the sequence dim varies: the embedding width is fixed.
        assert list(shapes["inputs_embeds"]) == [1]
        assert list(shapes["position_ids"]) == [1]

    def test_dynamic_cache_grows_to_the_context(self):
        model = _model()
        shapes = model.build_dynamic_shapes(model.config, DYNAMIC_SPEC)[MAIN_GRAPH_NAME]
        for name in ("k_cache", "v_cache"):
            (dim,) = shapes[name].values()
            assert list(shapes[name]) == [KVCache.seq_len_dim()]
            assert (dim.min, dim.max) == (32, 64)


def test_default_4bit_preset_prepares_the_tiny_model():
    """The default macOS preset prepares the decoder from its own export hooks."""
    from coreai_opt.quantization import Quantizer, QuantizerConfig

    from coreai_models.export.presets import get_preset

    model = _model()
    refs = model.build_reference_inputs(model.config, torch.float32, STATIC_SPEC)[MAIN_GRAPH_NAME]
    config = QuantizerConfig.from_dict(
        {"quantization_config": dict(get_preset("4bit")["torch_quantization_config"])}
    )
    args = model.reference_inputs_as_args(refs)
    with torch.no_grad():
        before = model(*args)
        prepared = Quantizer(model, config).prepare(
            example_inputs=args,
            dynamic_shapes=model.build_dynamic_shapes(model.config, STATIC_SPEC)[MAIN_GRAPH_NAME],
        )
        after = prepared(*model.reference_inputs_as_args(refs))
    # The weights are now fake-quantized: same shape, different logits.
    assert after.shape == before.shape
    assert torch.isfinite(after).all()
    assert not torch.equal(after, before)
