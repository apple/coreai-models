# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Logit parity for the macOS Mistral model against HuggingFace."""

import pytest
import torch
from transformers.models.mistral.modeling_mistral import MistralConfig
from transformers.models.mistral.modeling_mistral import (
    MistralForCausalLM as HFMistralForCausalLM,
)

from coreai_models.models.macos.mistral import MistralForCausalLM
from coreai_models.primitives.macos.cache import KVCache


def _config(**overrides) -> MistralConfig:
    config = MistralConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=32,
        head_dim=16,
        sliding_window=None,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _logits(config: MistralConfig, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hf_model = HFMistralForCausalLM(config).to(torch.float32).eval()
    our_model = MistralForCausalLM(config, model_device="cpu").to(torch.float32).eval()
    sd = dict(hf_model.state_dict())
    our_model._mutate_state_dict(sd)
    our_model.load_state_dict(sd, assign=True, strict=True)

    position_ids = torch.arange(input_ids.shape[-1], dtype=torch.int32).unsqueeze(0)
    k_cache, v_cache = KVCache.create_cache_tensors(config, dtype=torch.float32)
    with torch.no_grad():
        ours = our_model(input_ids, position_ids, k_cache, v_cache)
        hf = hf_model(input_ids=input_ids, position_ids=position_ids.long()).logits
    return ours, hf


def test_sliding_window_matches_hf():
    """A window narrower than the sequence masks the same keys as HF."""
    torch.manual_seed(0)
    config = _config(sliding_window=4)
    input_ids = torch.randint(0, 100, (1, 16))
    ours, hf = _logits(config, input_ids)
    torch.testing.assert_close(ours, hf, atol=1e-5, rtol=1e-5)


def test_sliding_window_none_matches_hf():
    """Full attention (sliding_window=None) still matches HF."""
    torch.manual_seed(0)
    config = _config(sliding_window=None)
    input_ids = torch.randint(0, 100, (1, 16))
    ours, hf = _logits(config, input_ids)
    torch.testing.assert_close(ours, hf, atol=1e-5, rtol=1e-5)


def test_rope_scaling_is_refused():
    """The model only builds default RoPE, so a scaled config must not load."""
    config = _config(rope_scaling={"rope_type": "yarn", "factor": 4.0})
    with pytest.raises(AssertionError, match="unsupported rope_scaling"):
        MistralForCausalLM(config, model_device="cpu")
