# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the macOS Qwen3-VL text decoder's export contract."""

import inspect

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

from coreai_models._constants import MAIN_GRAPH_NAME
from coreai_models.models.base import TraceSpec
from coreai_models.models.macos.qwen3_vl import Qwen3VLForCausalLMEmbeddings


@pytest.fixture
def model() -> Qwen3VLForCausalLMEmbeddings:
    """A tiny, randomly initialized embeddings decoder."""
    config = Qwen3VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    return Qwen3VLForCausalLMEmbeddings(config).float().eval()


def _contract(model, spec):
    refs = model.build_reference_inputs(model.config, torch.float32, spec)
    shapes = model.build_dynamic_shapes(model.config, spec)
    model.validate_export_contract(refs, shapes)
    return refs[MAIN_GRAPH_NAME], shapes[MAIN_GRAPH_NAME]


# A cache at the full context is pinned; a shorter one gets dynamic sequence dims.
@pytest.mark.parametrize("cache_seq_len", [32, 64], ids=["dynamic-cache", "static-cache"])
def test_embeddings_export_contract(model, cache_seq_len):
    """The decoder's hooks describe ``inputs_embeds``, not the base class's ``input_ids``."""
    spec = TraceSpec(max_context_length=64, cache_seq_len=cache_seq_len)
    refs, shapes = _contract(model, spec)
    assert model.export_input_names() == {MAIN_GRAPH_NAME: ("inputs_embeds", "position_ids")}
    # In forward's order: the quantizer binds them by position.
    assert list(refs) == list(inspect.signature(model.forward).parameters)
    assert refs["inputs_embeds"].shape == (1, spec.query_len, model.config.hidden_size)
    assert refs["inputs_embeds"].dtype == torch.float32
    assert list(shapes) == list(refs)
    assert list(shapes["inputs_embeds"]) == [1]
    assert (shapes["k_cache"] is None) == spec.caches_are_static


def test_default_4bit_preset_prepares_the_embeddings_decoder(model):
    """``coreai.vlm.export qwen3-vl --compression 4bit`` traces the decoder through the hooks."""
    from coreai_opt.quantization import Quantizer, QuantizerConfig

    from coreai_models.export.presets import get_preset

    refs, _ = _contract(model, TraceSpec(max_context_length=64, cache_seq_len=32))
    args = model.reference_inputs_as_args(refs)
    config = QuantizerConfig.from_dict(
        {"quantization_config": get_preset("4bit")["torch_quantization_config"]}
    )
    prepared = Quantizer(model, config).prepare(example_inputs=args, dynamic_shapes=None)
    assert prepared is not None
