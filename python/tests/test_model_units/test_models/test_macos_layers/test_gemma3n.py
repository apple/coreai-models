# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for macOS Gemma 3n model parity with HuggingFace."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers.models.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import (
    Gemma3nForCausalLM as HFGemma3nForCausalLM,
)

from coreai_models.models.macos.gemma3n import Gemma3nForCausalLM
from coreai_models.primitives.macos.cache import KVCache


def _make_gemma3n_config(**overrides) -> Gemma3nTextConfig:
    n_layers = overrides.pop("num_hidden_layers", 10)
    defaults = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=n_layers,
        intermediate_size=[128] * n_layers,
        vocab_size=200,
        vocab_size_per_layer_input=200,
        max_position_embeddings=32,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        rope_local_base_freq=10000.0,
        hidden_size_per_layer_input=16,
        altup_num_inputs=4,
        altup_active_idx=0,
        altup_correct_scale=True,
        laurel_rank=8,
        num_kv_shared_layers=0,
        activation_sparsity_pattern=[0.0] * n_layers,
        sliding_window=8,
        hidden_activation="gelu_pytorch_tanh",
        tie_word_embeddings=True,
    )
    defaults.update(overrides)
    return Gemma3nTextConfig(**defaults)


def _build_models(config):
    torch.manual_seed(42)
    hf_model = HFGemma3nForCausalLM(config).to(torch.float32).eval()
    our_model = Gemma3nForCausalLM(config, model_device="cpu")
    our_model.to(torch.float32).eval()
    sd = dict(hf_model.state_dict())
    our_model._mutate_state_dict(sd)
    our_model.load_state_dict(sd, assign=True, strict=True)
    return hf_model, our_model


class TestGemma3nForCausalLM:
    """Test macOS Gemma3nForCausalLM against HuggingFace reference."""

    def test_forward_parity_single_token(self):
        config = _make_gemma3n_config(num_hidden_layers=5)
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 1))
        position_ids = torch.tensor([[0]], dtype=torch.int32)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    def test_forward_parity_float16(self):
        config = _make_gemma3n_config(num_hidden_layers=5)
        torch.manual_seed(42)
        hf_model = HFGemma3nForCausalLM(config).to(torch.float16).eval()
        our_model = Gemma3nForCausalLM(config, model_device="cpu")
        our_model.to(torch.float16).eval()
        sd = dict(hf_model.state_dict())
        our_model._mutate_state_dict(sd)
        our_model.load_state_dict(sd, assign=True, strict=True)

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float16)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=5e-2, rtol=5e-2)

    def test_forward_parity_multi_token(self):
        config = _make_gemma3n_config(num_hidden_layers=5)
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 6))
        position_ids = torch.arange(6, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "edits",
        [
            # transformers 5 writes `rope_parameters` and leaves out `rope_scaling`.
            pytest.param({}, id="transformers-5"),
            pytest.param(
                {
                    "rope_parameters": None,
                    "rope_scaling": None,
                    "rope_theta": 5e5,
                    "rope_local_base_freq": 5e3,
                },
                id="transformers-4",
            ),
            # One size for all layers, which Hugging Face expands to a list.
            pytest.param({"rope_scaling": None, "intermediate_size": 128}, id="one-mlp-size"),
        ],
    )
    def test_load_parity_config_layouts(self, tmp_path: Path, edits: dict[str, Any]) -> None:
        """The loader reads the raw ``config.json``, so it must accept every published layout."""
        config = _make_gemma3n_config(num_hidden_layers=5, rope_theta=5e5, rope_local_base_freq=5e3)
        torch.manual_seed(42)
        hf_model = HFGemma3nForCausalLM(config).to(torch.float32).eval()
        hf_model.save_pretrained(tmp_path)
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(json.loads(config_file.read_text()) | edits))

        our_model = Gemma3nForCausalLM.from_hf_memory_efficient(
            str(tmp_path), target_dtype=torch.float32, hf_state_dict_prefix="model."
        ).eval()

        seq_len = 12  # longer than the sliding window
        input_ids = torch.randint(0, 200, (1, seq_len))
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        ("edits", "layer_type"),
        [
            pytest.param(
                {"rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 4.0}}},
                "full_attention",
                id="transformers-5-full",
            ),
            pytest.param(
                {"rope_parameters": {"sliding_attention": {"rope_type": "linear", "factor": 4.0}}},
                "sliding_attention",
                id="transformers-5-sliding",
            ),
            # transformers 4 writes one flat dict, for the full-attention layers.
            pytest.param(
                {"rope_parameters": None, "rope_scaling": {"rope_type": "linear", "factor": 4.0}},
                "full_attention",
                id="transformers-4",
            ),
            pytest.param(
                {"rope_parameters": None, "rope_scaling": {"type": "linear", "factor": 4.0}},
                "full_attention",
                id="older-type-key",
            ),
        ],
    )
    def test_load_rejects_scaled_rope(
        self, tmp_path: Path, edits: dict[str, Any], layer_type: str
    ) -> None:
        """The model builds default RoPE, so a config that scales it must not load."""
        config = _make_gemma3n_config(num_hidden_layers=5).to_dict() | edits
        (tmp_path / "config.json").write_text(json.dumps(config))

        with pytest.raises(ValueError, match=f"Unsupported rope_type 'linear' for {layer_type}"):
            Gemma3nForCausalLM.from_hf_memory_efficient(str(tmp_path))

    def test_reauthored_config_keeps_rope_theta(self) -> None:
        """On a real config ``rope_scaling`` is an alias of ``rope_parameters``: do not clear it."""
        config = _make_gemma3n_config(num_hidden_layers=5, rope_theta=5e5, rope_local_base_freq=5e3)

        rope = Gemma3nForCausalLM._get_reauthored_config(config).rope_parameters

        assert rope["full_attention"]["rope_theta"] == 5e5
        assert rope["sliding_attention"]["rope_theta"] == 5e3

    def test_forward_parity_with_chunked_per_layer_table(self, monkeypatch):
        """A lowered limit splits the [200, 80] per-layer table; the HF checkpoint still loads."""
        from coreai_models.models.macos import gemma3n

        monkeypatch.setattr(gemma3n, "MAX_GATHER_CONSTANT_ELEMENTS", 200 * 32 + 1)
        config = _make_gemma3n_config(num_hidden_layers=5)
        hf_model, our_model = _build_models(config)
        assert our_model.model.embed_tokens_per_layer.widths == [32, 32, 16]

        input_ids = torch.randint(0, 200, (1, 6))
        position_ids = torch.arange(6, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    def test_forward_parity_with_kv_sharing(self):
        """KV sharing: last 2 layers reuse K/V from source layers."""
        config = _make_gemma3n_config(num_hidden_layers=10, num_kv_shared_layers=2)
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = Gemma3nForCausalLM.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(input_ids=input_ids, position_ids=position_ids.long(), use_cache=True)

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    def test_forward_parity_with_sparsity(self):
        """Gaussian TopK activation sparsity in early layers."""
        sparsity = [0.95, 0.95, 0.0, 0.0, 0.0]
        config = _make_gemma3n_config(num_hidden_layers=5, activation_sparsity_pattern=sparsity)
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(
                input_ids=input_ids, position_ids=position_ids.long(), use_cache=False
            )

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    def test_forward_parity_full_config(self):
        """Full config: KV sharing + sparsity + 10 layers."""
        sparsity = [0.95, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        config = _make_gemma3n_config(
            num_hidden_layers=10,
            num_kv_shared_layers=2,
            activation_sparsity_pattern=sparsity,
        )
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 4))
        position_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = Gemma3nForCausalLM.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            our_out = our_model(input_ids, position_ids, k_cache, v_cache)
            hf_out = hf_model(input_ids=input_ids, position_ids=position_ids.long(), use_cache=True)

        torch.testing.assert_close(our_out, hf_out.logits, atol=1e-4, rtol=1e-4)

    def test_output_shape(self):
        config = _make_gemma3n_config(num_hidden_layers=5)
        our_model = Gemma3nForCausalLM(config, model_device="cpu").to(torch.float32).eval()

        batch, seq_len = 1, 6
        input_ids = torch.randint(0, 200, (batch, seq_len))
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
        k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)

        with torch.no_grad():
            out = our_model(input_ids, position_ids, k_cache, v_cache)

        assert out.shape == (batch, seq_len, config.vocab_size)

    def test_kv_sharing_cache_compaction(self):
        """Cache should have fewer slots than layers when KV sharing is enabled."""
        config = _make_gemma3n_config(num_hidden_layers=10, num_kv_shared_layers=2)
        model = Gemma3nForCausalLM(config, model_device="cpu")

        assert model.model.num_cache_slots == 8
        k_cache, v_cache = Gemma3nForCausalLM.create_cache_tensors(config, dtype=torch.float32)
        assert k_cache.shape[0] == 8

    def test_kv_sharing_slot_mapping(self):
        """Shared layers should map to source layer's cache slot."""
        config = _make_gemma3n_config(num_hidden_layers=10, num_kv_shared_layers=2)
        model = Gemma3nForCausalLM(config, model_device="cpu")

        layers = model.model.layers
        # Layer 8 (sliding) should share with last non-shared sliding layer
        assert layers[8].self_attn.is_kv_shared
        assert layers[8].self_attn.cache_slot == layers[7].self_attn.cache_slot
        # Layer 9 (full) should share with last non-shared full layer (layer 4)
        assert layers[9].self_attn.is_kv_shared
        assert layers[9].self_attn.cache_slot == layers[4].self_attn.cache_slot

    def test_altup_predict_correct_shape(self):
        """AltUp should maintain list of [B, S, D] tensors through predict/correct."""
        config = _make_gemma3n_config(num_hidden_layers=5)
        model = Gemma3nForCausalLM(config, model_device="cpu").to(torch.float32).eval()
        altup = model.model.layers[0].altup

        hidden = [torch.randn(1, 3, 64) for _ in range(4)]
        predictions = altup.predict(hidden)
        assert isinstance(predictions, list)
        assert len(predictions) == 4
        for p in predictions:
            assert p.shape == (1, 3, 64)

        activated = torch.randn(1, 3, 64)
        corrected = altup.correct(predictions, activated)
        assert isinstance(corrected, list)
        assert len(corrected) == 4
        for c in corrected:
            assert c.shape == (1, 3, 64)

    def test_sliding_window_pattern(self):
        """Layers should alternate: 4 sliding + 1 full."""
        config = _make_gemma3n_config(num_hidden_layers=10)
        model = Gemma3nForCausalLM(config, model_device="cpu")
        pattern = [layer.self_attn.is_sliding for layer in model.model.layers]
        expected = [True, True, True, True, False, True, True, True, True, False]
        assert pattern == expected

    def test_tie_word_embeddings(self):
        config = _make_gemma3n_config(num_hidden_layers=5, tie_word_embeddings=True)
        hf_model = HFGemma3nForCausalLM(config).eval()
        our_model = Gemma3nForCausalLM(config, model_device="cpu").eval()
        sd = dict(hf_model.state_dict())
        our_model._mutate_state_dict(sd)
        our_model.load_state_dict(sd, assign=True, strict=True)

        assert our_model.lm_head.weight is our_model.model.embed_tokens.weight

    def test_new_eager_state_uses_compact_slots(self):
        config = _make_gemma3n_config(num_hidden_layers=10, num_kv_shared_layers=2)
        model = Gemma3nForCausalLM(config, model_device="cpu")

        state = model.new_eager_state(dtype=torch.float32, device="meta", max_seq_len=16)
        assert len(state.tensors) == 2
        assert state.offset == 0
        expected_shape = (8, 1, config.num_key_value_heads, 16, config.head_dim)
        assert state.tensors[0].shape == expected_shape
        assert state.tensors[1].shape == expected_shape
        assert state.tensors[0].dtype == torch.float32
        assert state.tensors[0].device == torch.device("meta")
        assert state.tensors[1].device == torch.device("meta")

        default_state = model.new_eager_state(dtype=torch.float16, device="cpu")
        assert default_state.tensors[0].shape == (
            8,
            1,
            config.num_key_value_heads,
            config.max_position_embeddings,
            config.head_dim,
        )
        assert default_state.tensors[0].dtype == torch.float16

        # Unshared config (num_kv_shared_layers=0) allocates one slot per layer.
        unshared_cfg = _make_gemma3n_config(num_hidden_layers=5, num_kv_shared_layers=0)
        unshared = Gemma3nForCausalLM(unshared_cfg, model_device="cpu")
        unshared_state = unshared.new_eager_state(dtype=torch.float32, device="meta", max_seq_len=8)
        assert unshared_state.tensors[0].shape[0] == 5

        # Truncated config (num_hidden_layers <= num_kv_shared_layers, e.g. --num-layers 5 on E2B).
        full_e2b = _make_gemma3n_config(num_hidden_layers=30, num_kv_shared_layers=10)
        trunc_cfg = Gemma3nForCausalLM._get_reauthored_config(full_e2b, num_layers=5)
        trunc = Gemma3nForCausalLM(trunc_cfg, model_device="cpu").eval()
        k_cls, _ = Gemma3nForCausalLM.create_cache_tensors(trunc_cfg, seq_len=8)
        assert k_cls.shape[0] == 5
        trunc_state = trunc.new_eager_state(dtype=torch.float32, device="cpu", max_seq_len=8)
        assert trunc_state.tensors[0].shape[0] == trunc.model.num_cache_slots == 5
        with torch.no_grad():
            logits = trunc.eager_step(torch.tensor([[1, 2, 3]], dtype=torch.int32), trunc_state)
        assert logits.shape == (1, 3, trunc_cfg.vocab_size)

    def test_eager_step_matches_hf_prefill_and_decode(self):
        sparsity = [0.95, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        config = _make_gemma3n_config(
            num_hidden_layers=10,
            num_kv_shared_layers=2,
            activation_sparsity_pattern=sparsity,
        )
        hf_model, our_model = _build_models(config)

        input_ids = torch.randint(0, 200, (1, 10))
        state = our_model.new_eager_state(dtype=torch.float32, device="cpu", max_seq_len=16)

        with torch.no_grad():
            hf_logits = hf_model(input_ids=input_ids, use_cache=True).logits

            chunks = [our_model.eager_step(input_ids[:, :6], state)]
            assert state.offset == 6
            for i in range(6, 10):
                chunks.append(our_model.eager_step(input_ids[:, i : i + 1], state))
            assert state.offset == 10
            our_logits = torch.cat(chunks, dim=1)

        torch.testing.assert_close(our_logits, hf_logits, atol=1e-4, rtol=1e-4)


class TestChunkedEmbedding:
    """Per-layer table split to stay under the GPU gather element limit (#313)."""

    def test_matches_unsplit_embedding(self):
        from coreai_models.models.macos.gemma3n import ChunkedEmbedding

        ref = torch.nn.Embedding(50, 21)
        chunked = ChunkedEmbedding(50, 21, max_elements=400, align=1)
        assert len(chunked.chunks) > 1
        assert all(c.weight.numel() < 400 for c in chunked.chunks)
        chunked.load_state_dict({"weight": ref.weight.detach()})
        ids = torch.randint(0, 50, (2, 7))
        assert torch.equal(chunked(ids), ref(ids))

    def test_chunks_stay_under_limit_when_width_rounds_up(self):
        """Splitting by element count alone gives 4-column chunks of 400 >= 351 here."""
        from coreai_models.models.macos.gemma3n import ChunkedEmbedding

        chunked = ChunkedEmbedding(100, 10, max_elements=351, align=1)
        assert sum(chunked.widths) == 10
        assert all(c.weight.numel() < 351 for c in chunked.chunks)

    def test_single_chunk_below_limit(self):
        from coreai_models.models.macos.gemma3n import ChunkedEmbedding

        assert len(ChunkedEmbedding(50, 21, max_elements=2**31).chunks) == 1

    def test_e4b_per_layer_table_is_split(self):
        from coreai_models.models.macos.gemma3n import ChunkedEmbedding, _per_layer_embedding

        with torch.device("meta"):
            e4b = _per_layer_embedding(262144, 35 * 256)
            e2b = _per_layer_embedding(262144, 30 * 256)
        assert isinstance(e4b, ChunkedEmbedding)
        assert e4b.widths == [4480, 4480]
        assert all(c.weight.numel() < 2**31 for c in e4b.chunks)
        assert isinstance(e2b, torch.nn.Embedding)

    def test_4bit_preset_quantizes_every_chunk(self):
        """Unaligned, this splits into two 48-wide chunks the 32-block int4 preset skips."""
        quantization = pytest.importorskip("coreai_opt.quantization")
        from coreai_models.export.presets import MACOS_PRESETS
        from coreai_models.models.macos.gemma3n import ChunkedEmbedding

        model = ChunkedEmbedding(64, 96, max_elements=64 * 48 + 1)
        assert model.widths == [32, 32, 32]
        qcfg = copy.deepcopy(MACOS_PRESETS["4bit"]["torch_quantization_config"])
        quantizer = quantization.Quantizer(
            model, quantization.QuantizerConfig.from_dict({"quantization_config": qcfg})
        )
        ids = torch.randint(0, 64, (1, 5), dtype=torch.int32)
        prepared = quantizer.prepare(example_inputs=(ids,), dynamic_shapes=None)
        assert all(hasattr(c, "parametrizations") for c in prepared.chunks)
