# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for macOS HybridAgent model parity with the HuggingFace / HybridAgent reference.

The reference is what the HybridAgent engine runs: HF ``Qwen3ForCausalLM`` plus
HybridLink applied to ``hidden_states[-1]`` (the final-norm hidden state), with latent
steps fed back through ``inputs_embeds``. Tiny random configs on CPU, no HF weights.
The export contract (graph I/O, ``use_latent`` select, quantization, metadata) is pinned
by ``test_export/test_hybridagent_export.py``.
"""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM as HFQwen3ForCausalLM,
)

from coreai_models import hub
from coreai_models.models.macos.hybridagent import HybridAgentForCausalLM, HybridLink
from coreai_models.primitives.macos.cache import KVCache

VOCAB = 100
HIDDEN = 64
MAX_POS = 32

#: (atol, rtol) per dtype, as in test_qwen3.py's HF parity tests.
_TOLERANCES = {torch.float32: (1e-5, 1e-5), torch.float16: (5e-3, 5e-3)}


class _ReferenceHybridLink(nn.Module):
    """``hybrid_agent/hybridlink.py::HybridLink`` of the HybridAgent reference
    implementation (https://github.com/togethercomputer/HybridAgent), copied (return
    value annotated for mypy).
    Copyright (c) 2026 The HybridAgent Authors. Licensed under the MIT License."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(hidden_size, hidden_size)
        self.pre_ln = nn.LayerNorm(hidden_size)
        self.post_ln = nn.LayerNorm(hidden_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.proj2(self.act(self.proj1(self.pre_ln(h))))
        result: torch.Tensor = self.post_ln(h + out)
        return result


def _make_hf_config(num_hidden_layers: int = 2) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=HIDDEN,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=num_hidden_layers,
        intermediate_size=128,
        vocab_size=VOCAB,
        max_position_embeddings=MAX_POS,
        head_dim=16,
        tie_word_embeddings=False,
    )


def _make_config(num_hidden_layers: int = 2) -> Qwen3Config:
    """Same shapes as ``_make_hf_config``, with the RoPE settings our model asserts."""
    config = _make_hf_config(num_hidden_layers)
    config.rope_scaling = None
    config.rope_theta = 10000.0
    return config


def _reference_link(dtype: torch.dtype) -> _ReferenceHybridLink:
    """Random reference HybridLink with non-trivial LayerNorm affine params."""
    link = _ReferenceHybridLink(HIDDEN)
    with torch.no_grad():
        for ln in (link.pre_ln, link.post_ln):
            ln.weight.uniform_(0.5, 1.5)
            ln.bias.uniform_(-0.5, 0.5)
    return link.to(dtype).eval()


def _build_pair(
    dtype: torch.dtype,
) -> tuple[HFQwen3ForCausalLM, _ReferenceHybridLink, HybridAgentForCausalLM]:
    """HF backbone + reference HybridLink, and our model holding the same weights."""
    torch.manual_seed(0)
    hf_model = HFQwen3ForCausalLM(_make_hf_config()).eval()
    nn.Module.to(hf_model, dtype)  # in place; transformers' typed `.to` wrapper confuses mypy
    ref_link = _reference_link(dtype)

    ours = HybridAgentForCausalLM(_make_config(), model_device="cpu")
    ours.to(dtype).eval()
    sd = dict(hf_model.state_dict())
    ours._mutate_state_dict(sd)
    sd.update({f"hybridlink.{k}": v for k, v in ref_link.state_dict().items()})
    ours.load_state_dict(sd, assign=True, strict=True)
    return hf_model, ref_link, ours


def _caches(model: HybridAgentForCausalLM, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    return KVCache.create_cache_tensors(model.config, dtype=dtype, seq_len=MAX_POS)


def _positions(start: int, end: int) -> torch.Tensor:
    return torch.arange(start, end, dtype=torch.int32).unsqueeze(0)


_TOKEN = torch.zeros(1, dtype=torch.int32)
_LATENT = torch.ones(1, dtype=torch.int32)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_hybridlink_matches_reference(dtype: torch.dtype) -> None:
    """Our HybridLink loads the reference state dict strictly and computes the same R(h)."""
    torch.manual_seed(0)
    ref_link = _reference_link(dtype)
    link = HybridLink(HIDDEN).to(dtype).eval()
    link.load_state_dict(ref_link.state_dict(), strict=True)
    h = torch.randn(2, 5, HIDDEN, dtype=dtype) * 3
    with torch.no_grad():
        torch.testing.assert_close(link(h), ref_link(h), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_token_mode_matches_hf(dtype: torch.dtype) -> None:
    """Token chunk (use_latent=0): logits equal HF, and latent_next equals the reference
    HybridLink of HF's final-norm ``hidden_states[-1]`` at every position."""
    atol, rtol = _TOLERANCES[dtype]
    hf_model, ref_link, ours = _build_pair(dtype)
    seq_len = 8
    input_ids = torch.randint(0, VOCAB, (1, seq_len))
    latent_in = torch.randn(1, 1, HIDDEN, dtype=dtype)

    with torch.no_grad():
        logits, latent_next = ours(
            input_ids, _positions(0, seq_len), *_caches(ours, dtype), latent_in, _TOKEN
        )
        hf_out = hf_model(
            input_ids=input_ids,
            position_ids=_positions(0, seq_len).long(),
            output_hidden_states=True,
        )
        ref_latent = ref_link(hf_out.hidden_states[-1])

    torch.testing.assert_close(logits, hf_out.logits, atol=atol, rtol=rtol)
    torch.testing.assert_close(latent_next, ref_latent, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_latent_steps_match_hf_inputs_embeds(dtype: torch.dtype) -> None:
    """Prompt chunk, then two latent steps (use_latent=1) each fed the previous step's
    last ``latent_next`` row over the KV cache: equal to HF over ``inputs_embeds`` =
    [token embeddings of the prompt, latent_1, latent_2], as the reference engine runs."""
    atol, rtol = _TOLERANCES[dtype]
    hf_model, ref_link, ours = _build_pair(dtype)
    prompt_len, pad_id = 6, torch.tensor([[3]])
    prompt_ids = torch.randint(0, VOCAB, (1, prompt_len))
    k_cache, v_cache = _caches(ours, dtype)

    with torch.no_grad():
        _, latent_next = ours(
            prompt_ids,
            _positions(0, prompt_len),
            k_cache,
            v_cache,
            torch.zeros(1, 1, HIDDEN, dtype=dtype),
            _TOKEN,
        )
        embeds = [hf_model.get_input_embeddings()(prompt_ids)]
        for step in range(2):
            latent_in = latent_next[:, -1:]
            pos = prompt_len + step
            logits, latent_next = ours(
                pad_id, _positions(0, pos + 1), k_cache, v_cache, latent_in, _LATENT
            )

            embeds.append(latent_in)
            hf_out = hf_model(
                inputs_embeds=torch.cat(embeds, dim=1),
                position_ids=_positions(0, pos + 1).long(),
                output_hidden_states=True,
            )
            ref_latent = ref_link(hf_out.hidden_states[-1][:, -1:])

            assert logits.shape == (1, 1, VOCAB)
            torch.testing.assert_close(logits, hf_out.logits[:, -1:], atol=atol, rtol=rtol)
            torch.testing.assert_close(latent_next, ref_latent, atol=atol, rtol=rtol)


def test_load_hybridlink_round_trips_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_hybridlink`` reads ``adapter.pt`` from the snapshot, casts it to the target
    dtype and reproduces the saved adapter; a mismatched adapter is rejected."""
    torch.manual_seed(0)
    ref_link = _reference_link(torch.float32)
    torch.save(ref_link.state_dict(), tmp_path / "adapter.pt")
    calls: list[tuple[str, list[str]]] = []

    class _FakeHub:
        def snapshot(self, repo_id: str, allow_patterns: list[str]) -> str:
            calls.append((repo_id, allow_patterns))
            return str(tmp_path)

    monkeypatch.setattr(hub, "get_backend", lambda _backend: _FakeHub())

    model = HybridAgentForCausalLM(_make_config(), model_device="cpu").to(torch.float16).eval()
    model.load_hybridlink("org/hybrid-agent", torch.float16)
    assert calls == [("org/hybrid-agent", ["adapter.pt"])]

    loaded = model.hybridlink.state_dict()
    assert loaded.keys() == ref_link.state_dict().keys()
    for key, value in ref_link.state_dict().items():
        assert loaded[key].dtype == torch.float16
        torch.testing.assert_close(loaded[key], value.to(torch.float16), rtol=0, atol=0)
    h = torch.randn(1, 4, HIDDEN, dtype=torch.float16)
    with torch.no_grad():
        torch.testing.assert_close(
            model.hybridlink(h), ref_link.to(torch.float16)(h), rtol=0, atol=0
        )

    # strict=True: an adapter missing a parameter must fail loudly, not half-load.
    truncated = {k: v for k, v in ref_link.state_dict().items() if k != "post_ln.bias"}
    torch.save(truncated, tmp_path / "adapter.pt")
    with pytest.raises(RuntimeError, match="post_ln.bias"):
        model.load_hybridlink("org/hybrid-agent", torch.float16)


@pytest.mark.parametrize("parent", ["{home}", "~"])
def test_load_hybridlink_reads_a_local_checkpoint_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent: str
) -> None:
    """A local checkpoint directory is read in place, never fetched through the hub."""

    def no_hub(_backend: str) -> None:
        raise AssertionError("the hub must not be used for a local dir")

    monkeypatch.setattr(hub, "get_backend", no_hub)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "checkpoint").mkdir()
    checkpoint = parent.format(home=tmp_path) + "/checkpoint"
    model = HybridAgentForCausalLM(_make_config(), model_device="cpu").to(torch.float16).eval()
    with pytest.raises(FileNotFoundError, match="adapter.pt"):
        model.load_hybridlink(checkpoint, torch.float16)

    ref_link = _reference_link(torch.float32)
    torch.save(ref_link.state_dict(), tmp_path / "checkpoint" / "adapter.pt")
    model.load_hybridlink(checkpoint, torch.float16)
    for key, value in ref_link.state_dict().items():
        torch.testing.assert_close(
            model.hybridlink.state_dict()[key], value.to(torch.float16), rtol=0, atol=0
        )


@pytest.mark.parametrize("loader", ["from_hf", "from_hf_memory_efficient"])
def test_loaders_accept_the_pipeline_kwargs(tmp_path: Path, loader: str) -> None:
    """The real loaders, called with the keyword arguments ``export.pipeline.build_model``
    passes (``backend`` included), load the backbone and HybridLink in the target dtype."""
    torch.manual_seed(0)
    HFQwen3ForCausalLM(_make_hf_config()).save_pretrained(tmp_path)
    ref_link = _reference_link(torch.float32)
    torch.save(ref_link.state_dict(), tmp_path / "adapter.pt")
    common = {
        "max_context_length": MAX_POS,
        "target_dtype": torch.float16,
        "num_layers": None,
        "backend": "huggingface",
    }
    if loader == "from_hf":
        kwargs = {**common, "disable_embedding_quantization": False}
    else:
        kwargs = {**common, "mmap_path": None, "hf_config_attr": None, "hf_state_dict_prefix": ""}
    model = getattr(HybridAgentForCausalLM, loader)(str(tmp_path), **kwargs)
    assert model.lm_head.weight.dtype == torch.float16
    for key, value in ref_link.state_dict().items():
        loaded = model.hybridlink.state_dict()[key]
        assert loaded.dtype == torch.float16
        torch.testing.assert_close(loaded, value.to(torch.float16), rtol=0, atol=0)


def test_rejects_attention_mask_mode() -> None:
    """``forward`` has no mask input, so mask mode would only break causality."""
    with pytest.raises(ValueError, match="use_attention_mask"):
        HybridAgentForCausalLM(_make_config(), model_device="cpu", use_attention_mask=True)


def test_opts_out_of_graph_quantization() -> None:
    """Its prefill entrypoint drops inputs, which a flattened graph cannot."""
    assert HybridAgentForCausalLM.supports_graph_quantization is False
