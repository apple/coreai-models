# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export contract of the HybridAgent decoder (``models/macos/hybridagent.py``) and its
``hybridagent-8b-agentic`` preset (``coreai.llm.export``).

A tiny random Qwen3 config plus a random HybridLink, so no HuggingFace weights are
needed. Pins what the Swift HybridAgent runner relies on: ``main`` binds
``input_ids``/``position_ids``/``latent_in``/``use_latent`` and returns ``logits`` +
``latent_next``, ``use_latent`` selects the first-layer input, ``prefill`` is the stock
id-only entrypoint, HybridLink stays unquantized under the 4-bit recipe while the
embedding is quantized like the stock ``4bit`` preset, and the preset's bundle carries
the ``language.latent_reasoning`` metadata block.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    PREFILL_GRAPH_NAME,
    VALUE_CACHE_NAME,
)
from coreai_models.models.macos import hybridagent_latent_reasoning as latent_reasoning
from coreai_models.models.macos.hybridagent import HybridAgentForCausalLM, HybridLink
from coreai_models.models.registry import get_model_entry
from coreai_models.primitives.macos.cache import KVCache

try:
    import coreai.runtime as rt
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from coreai_models.export import bundle as export_bundle
    from coreai_models.export import pipeline as export_pipeline
    from coreai_models.export.compression import quantize_for_export
    from coreai_models.export.macos import export_macos_model, export_to_coreai
    from coreai_models.export.presets import get_preset
    from coreai_models.llm.export import _resolve_export_config, build_parser

    HAS_COREAI = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_COREAI = False

pytestmark = pytest.mark.skipif(not HAS_COREAI, reason="coreai-torch not available")

_REPO_ROOT = Path(__file__).resolve().parents[4]
MAX_CTX = 256
HIDDEN = 32


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=MAX_CTX,
        tie_word_embeddings=False,
    )


def _tiny_model(dtype: torch.dtype = torch.float16) -> HybridAgentForCausalLM:
    torch.manual_seed(0)
    model = HybridAgentForCausalLM(_tiny_config())
    # Non-trivial LayerNorm affine params, so a dropped pre_ln/post_ln would show.
    with torch.no_grad():
        for ln in (model.hybridlink.pre_ln, model.hybridlink.post_ln):
            ln.weight.uniform_(0.5, 1.5)
            ln.bias.uniform_(-0.5, 0.5)
    return model.to(dtype).eval()


def _caches(model, dtype: torch.dtype, seq_len: int = 32):
    return KVCache.create_cache_tensors(model.config, dtype=dtype, seq_len=seq_len)


def _stack_from(model, h0: torch.Tensor, position_ids: torch.Tensor, cache: KVCache):
    """Final-norm hidden states of the decoder layers run on first-layer input ``h0``."""
    h = h0
    for layer in model.model.layers:
        h = layer(h, position_ids, cache)
    return model.model.norm(h)


def test_registry_entry() -> None:
    entry = get_model_entry("hybridagent")
    assert entry.macos_class is HybridAgentForCausalLM
    assert entry.language_metadata is latent_reasoning.latent_reasoning_language_metadata


def test_hybridlink_math() -> None:
    torch.manual_seed(0)
    link = HybridLink(HIDDEN).eval()
    h = torch.randn(3, 5, HIDDEN)
    pre = F.layer_norm(h, (HIDDEN,), link.pre_ln.weight, link.pre_ln.bias, link.pre_ln.eps)
    inner = F.linear(F.gelu(F.linear(pre, link.proj1.weight, link.proj1.bias)),
                     link.proj2.weight, link.proj2.bias)  # fmt: skip
    expected = F.layer_norm(
        h + inner, (HIDDEN,), link.post_ln.weight, link.post_ln.bias, link.post_ln.eps
    )
    torch.testing.assert_close(link(h), expected)
    assert link.act.approximate == "none"
    assert set(link.state_dict()) == {
        f"{m}.{p}" for m in ("proj1", "proj2", "pre_ln", "post_ln") for p in ("weight", "bias")
    }


def test_eager_outputs() -> None:
    model = _tiny_model(torch.float32)
    q, offset = 5, 3
    input_ids = torch.randint(0, 64, (1, q), dtype=torch.int32)
    position_ids = torch.arange(q + offset, dtype=torch.int32).unsqueeze(0)
    latent_in = torch.randn(1, 1, HIDDEN)
    with torch.no_grad():
        logits, latent_next = model(
            input_ids, position_ids, latent_in, torch.zeros(1, dtype=torch.int32),
            *_caches(model, torch.float32),
        )  # fmt: skip
        h = _stack_from(
            model, model.model.embed_tokens(input_ids), position_ids,
            KVCache(*_caches(model, torch.float32)),
        )  # fmt: skip
    assert logits.shape == (1, q, 64)
    assert latent_next.shape == (1, q, HIDDEN)
    torch.testing.assert_close(logits, model.lm_head(h))
    torch.testing.assert_close(latent_next, model.hybridlink(h))


def test_eager_step_scores_token_mode() -> None:
    """Eager scoring goes through eager_step: chunked calls equal one token-mode forward over
    the whole sequence."""
    model = _tiny_model(torch.float32)
    ids = torch.randint(0, 64, (1, 6), dtype=torch.int32)
    state = model.new_eager_state(dtype=torch.float32, device="cpu", max_seq_len=6)
    with torch.no_grad():
        first = model.eager_step(ids[:, :4], state)
        second = model.eager_step(ids[:, 4:], state)
        k, v = _caches(model, torch.float32)
        full, _ = model(ids, torch.arange(6, dtype=torch.int32).unsqueeze(0), k_cache=k, v_cache=v)
    assert state.offset == 6
    torch.testing.assert_close(torch.cat([first, second], dim=1), full)


def test_use_latent_select() -> None:
    """use_latent=0 is the token-embedding path; use_latent=1 feeds latent_in, ignoring ids."""
    model = _tiny_model(torch.float32)
    offset = 3
    position_ids = torch.arange(1 + offset, dtype=torch.int32).unsqueeze(0)
    latent_in = torch.randn(1, 1, HIDDEN)
    off, on = torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.int32)

    def run(ids: int, use_latent: torch.Tensor | None):
        input_ids = torch.tensor([[ids]], dtype=torch.int32)
        latent = None if use_latent is None else latent_in
        with torch.no_grad():
            return model(
                input_ids, position_ids, latent, use_latent, *_caches(model, torch.float32)
            )

    # use_latent=0: identical to the stock id-only forward (what `prefill` traces).
    for got, want in zip(run(7, off), run(7, None), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    # use_latent=1: input_ids are ignored ...
    logits_a, latent_a = run(7, on)
    logits_b, latent_b = run(42, on)
    torch.testing.assert_close(logits_a, logits_b, rtol=0, atol=0)
    torch.testing.assert_close(latent_a, latent_b, rtol=0, atol=0)
    # ... and the layers see latent_in itself.
    with torch.no_grad():
        h = _stack_from(model, latent_in, position_ids, KVCache(*_caches(model, torch.float32)))
    torch.testing.assert_close(logits_a, model.lm_head(h))
    torch.testing.assert_close(latent_a, model.hybridlink(h))


def test_embed_tokens_kept_in_state_dict() -> None:
    model = _tiny_model()
    sd = {"model.embed_tokens.weight": torch.zeros(64, HIDDEN)}
    sd.update({f"model.layers.0.self_attn.{p}.weight": torch.zeros(8, HIDDEN) for p in "qkv"})
    model._mutate_state_dict(sd)
    assert "model.embed_tokens.weight" in sd
    assert "model.embed_tokens.weight" in dict(model.named_parameters())


def test_export_contract() -> None:
    model = _tiny_model()
    program = export_macos_model(
        model,
        model.config,
        SimpleNamespace(max_context_length=MAX_CTX, compute_precision="float16"),
    )
    assert model.prefill_mode is False

    q = 7
    prompt_ids = torch.randint(0, 64, (1, q), dtype=torch.int32)
    latent_in = torch.randn(1, 1, HIDDEN, dtype=torch.float16)
    pad_id = torch.tensor([[3]], dtype=torch.int32)
    off, on = torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.int32)
    # A q-token prompt chunk, then one latent step at position q.
    steps = [
        (prompt_ids, torch.arange(q, dtype=torch.int32).unsqueeze(0), off),
        (pad_id, torch.arange(q + 1, dtype=torch.int32).unsqueeze(0), on),
    ]

    async def run():
        with tempfile.TemporaryDirectory() as tmp:
            asset = program.save_asset(Path(tmp) / "m.aimodel", rt.AIModelAssetMetadata())
            # Default specialization, like the other on-device export tests: the explicit
            # GPU option (`rt.ComputeUnitKind`) is missing from older Core AI runtimes.
            async with asset.executable() as exe:
                descs = {n: exe.load_function(n).desc for n in exe.function_names}
                k, v = KVCache.create_cache_tensors(
                    model.config, dtype=torch.float16, seq_len=MAX_CTX
                )
                state = {KEY_CACHE_NAME: rt.NDArray(data=k), VALUE_CACHE_NAME: rt.NDArray(data=v)}
                main_fn = exe.load_function(MAIN_GRAPH_NAME)
                outs = []
                for ids, pos, flag in steps:
                    out = await main_fn(
                        {
                            "input_ids": rt.NDArray(data=ids),
                            "position_ids": rt.NDArray(data=pos),
                            "latent_in": rt.NDArray(data=latent_in),
                            "use_latent": rt.NDArray(data=flag),
                        },
                        state=state,
                    )
                    outs.append(
                        {name: torch.from_numpy(arr.numpy().copy()) for name, arr in out.items()}
                    )
                return descs, outs

    descs, outputs = asyncio.run(run())
    assert set(descs) == {MAIN_GRAPH_NAME, PREFILL_GRAPH_NAME}
    main, prefill = descs[MAIN_GRAPH_NAME], descs[PREFILL_GRAPH_NAME]
    assert list(main.input_names) == ["input_ids", "position_ids", "latent_in", "use_latent"]
    assert list(main.output_names) == ["logits", "latent_next"]
    assert set(main.state_names) == {KEY_CACHE_NAME, VALUE_CACHE_NAME}
    assert list(prefill.input_names) == ["input_ids", "position_ids"]
    assert list(prefill.output_names) == []
    assert set(prefill.state_names) == {KEY_CACHE_NAME, VALUE_CACHE_NAME}

    k, v = KVCache.create_cache_tensors(model.config, dtype=torch.float16, seq_len=MAX_CTX)
    for (ids, pos, flag), out in zip(steps, outputs, strict=True):
        with torch.no_grad():
            ref_logits, ref_latent = model(ids, pos, latent_in, flag, k, v)
        logits = out["logits"].reshape(ref_logits.shape)
        assert out["latent_next"].shape == (1, ids.shape[1], HIDDEN)
        torch.testing.assert_close(
            out["latent_next"].float(), ref_latent.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(logits.float(), ref_logits.float(), atol=2e-2, rtol=2e-2)


def test_4bit_recipe_keeps_hybridlink_fp16() -> None:
    recipe = yaml.safe_load(
        (_REPO_ROOT / "models/hybridagent/hybridagent_8b_4bit.yaml").read_text()
    )
    model = _tiny_model()
    quantized = quantize_for_export(
        model, model.config, torch.float16, dict(recipe["quantization_config"])
    )
    linear_types = {name: type(mod) for name, mod in quantized.named_modules()}
    for name in ("hybridlink.proj1", "hybridlink.proj2"):
        assert linear_types[name] is torch.nn.Linear
        assert quantized.get_submodule(name).weight.dtype == torch.float16
    for name in ("hybridlink.pre_ln", "hybridlink.post_ln"):
        assert linear_types[name] is torch.nn.LayerNorm
    # The backbone, by contrast, is quantized.
    for name in ("lm_head", "model.layers.0.self_attn.qkv_proj", "model.layers.1.mlp.down_proj"):
        assert linear_types[name] is not torch.nn.Linear
        state = quantized.get_submodule(name).state_dict()
        assert state["parametrizations.weight.0.quantized_data"].dtype == torch.int8

    # The in-graph embedding is quantized exactly as the stock macOS `4bit` preset does it.
    stock = quantize_for_export(
        _tiny_model(),
        model.config,
        torch.float16,
        dict(get_preset("4bit")["torch_quantization_config"]),
    )
    embed = quantized.get_submodule("model.embed_tokens").state_dict()
    stock_embed = stock.get_submodule("model.embed_tokens").state_dict()
    assert embed["parametrizations.weight.0.quantized_data"].dtype == torch.int8
    assert embed.keys() == stock_embed.keys()
    for key, value in embed.items():
        torch.testing.assert_close(value, stock_embed[key], rtol=0, atol=0)


_VOCAB = {
    "<|endoftext|>": 151643,
    "<|im_end|>": 151645,
    "<think>": 151667,
    "</think>": 151668,
    "<latent>": 151669,
    "</latent>": 151670,
}


def _fake_tokenizer() -> SimpleNamespace:
    return SimpleNamespace(
        eos_token_id=151645,
        unk_token_id=None,
        convert_tokens_to_ids=_VOCAB.get,
        get_vocab=lambda: _VOCAB,
    )


def _expected_block() -> dict:
    return {
        "latent_open_token_id": 151669,
        "latent_close_token_id": 151670,
        "think_open_token_id": 151667,
        "think_close_token_id": 151668,
        "eos_token_ids": [151643, 151645],
        "min_latent_steps": 4,
        "max_latent_steps": 200,
        "max_response_tokens": 4096,
        "max_tool_calls": 5,
        "max_python_calls": 5,
        "max_search_calls": 5,
        "terminate_on_tool_cap": True,
        "max_turns": 30,
        "tool_stop_tags": ["</python>", "</search>"],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.1,
        "think_guards": True,
        "reject_fabricated_result": True,
        "system_prompt": latent_reasoning.SYSTEM_PROMPT,
        "decoder_inputs": "ids_or_latent",
    }


def test_latent_reasoning_metadata_block() -> None:
    block = latent_reasoning.build_latent_reasoning_metadata(
        _fake_tokenizer(),
        SimpleNamespace(eos_token_id=151643),
        SimpleNamespace(eos_token_id=[151643, 151645]),
    )
    assert block == _expected_block()
    prompt = latent_reasoning.SYSTEM_PROMPT
    assert prompt.startswith("You are a helpful assistant")
    assert prompt.endswith(r"</think><answer>\boxed{answer here}</answer>")


def test_collect_eos_ids_merges_every_source() -> None:
    """Each source contributes a distinct id, so dropping any one changes the result."""
    hf_config = SimpleNamespace(eos_token_id=7, text_config=SimpleNamespace(eos_token_id=10))
    generation_config = SimpleNamespace(eos_token_id=[8, 9])
    eos = latent_reasoning.collect_eos_ids(_fake_tokenizer(), hf_config, generation_config)
    # tokenizer.eos_token_id (<|im_end|>) and the vocab's <|endoftext|> join the configs'.
    assert eos == [7, 8, 9, 10, 151643, 151645]


@pytest.mark.parametrize("unk_token_id", [None, 0])
def test_metadata_rejects_tokenizer_without_latent_token(unk_token_id: int | None) -> None:
    """``<latent>`` either unknown to the tokenizer or mapped to its unk id."""
    vocab = {k: v for k, v in _VOCAB.items() if k != "<latent>"}
    tokenizer = SimpleNamespace(
        eos_token_id=151645,
        unk_token_id=unk_token_id,
        convert_tokens_to_ids=lambda token: vocab.get(token, unk_token_id),
        get_vocab=lambda: vocab,
    )
    with pytest.raises(ValueError, match="<latent>"):
        latent_reasoning.build_latent_reasoning_metadata(
            tokenizer, SimpleNamespace(eos_token_id=151643), SimpleNamespace(eos_token_id=None)
        )


def test_export_rejects_prefill_inputs_outside_main() -> None:
    with pytest.raises(ValueError, match="must be a subset"):
        export_to_coreai(
            torch.nn.Identity(),
            {"x": torch.zeros(1)},
            input_names=("x",),
            export_prefill_graph=True,
            prefill_input_names=("x", "y"),
        )


def test_flattened_export_rejects_dropped_prefill_inputs_before_tracing() -> None:
    """Raised before the decode graph is traced, not after staging it."""
    with pytest.raises(ValueError, match="cannot drop inputs"):
        export_to_coreai(
            torch.fx.symbolic_trace(torch.nn.Identity()),
            {"x": torch.zeros(1), "y": torch.zeros(1)},
            input_names=("x", "y"),
            externalized_model=torch.nn.Identity(),
            export_prefill_graph=True,
            prefill_input_names=("x",),
        )


def test_preset_resolves_to_hybridagent() -> None:
    """The preset selects the HybridAgent class, the 4-bit recipe YAML and 32K context;
    ``--compression none`` keeps the class and drops the recipe."""
    config = _resolve_export_config(build_parser().parse_args(["hybridagent-8b-agentic"]))
    assert config.hf_model_id == "togethercomputer/HybridAgent-8B-Agentic"
    assert config.variant == "macOS"
    assert config.model_type_override == "hybridagent"
    assert config.compute_precision == "float16"
    assert config.max_context_length == 32768
    assert config.compression == "hybridagent_8b_4bit"
    assert config.compression_config_object is not None

    fp16 = _resolve_export_config(
        build_parser().parse_args(["hybridagent-8b-agentic", "--compression", "none"])
    )
    assert fp16.model_type_override == "hybridagent"
    assert fp16.compression == "none"
    assert fp16.compression_config_object is None


@pytest.fixture
def _stub_weights_and_conversion(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the real preset export path minus weights, conversion and tokenizer download:
    the checkpoint config is a tiny Qwen3 one and the decoder build/convert are stubbed."""
    hf_config = _tiny_config()
    hf_config.max_position_embeddings = 32768
    monkeypatch.setattr(
        export_pipeline, "AutoConfig", SimpleNamespace(from_pretrained=lambda _id: hf_config)
    )
    monkeypatch.setattr(export_pipeline, "build_model", lambda resolved, _tmp: (None, None))
    monkeypatch.setattr(export_pipeline, "warn_on_oversized_gather_tables", lambda _m: None)

    class _Program:
        def save_asset(self, path: Path, _metadata) -> None:
            path.mkdir(parents=True)

    monkeypatch.setattr(export_pipeline, "export_macos_model", lambda *_a, **_k: _Program())
    monkeypatch.setattr(export_bundle, "_write_tokenizer", lambda _dest, _id, **_kwargs: None)
    monkeypatch.setattr(
        latent_reasoning,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda _id: _fake_tokenizer()),
    )
    monkeypatch.setattr(
        latent_reasoning,
        "GenerationConfig",
        SimpleNamespace(from_pretrained=lambda _id: SimpleNamespace(eos_token_id=[151643])),
    )
    yield


@pytest.mark.usefixtures("_stub_weights_and_conversion")
@pytest.mark.parametrize("compression", [None, "none"])
def test_preset_export_writes_latent_reasoning(tmp_path: Path, compression: str | None) -> None:
    """``coreai.llm.export hybridagent-8b-agentic`` (4-bit and ``--compression none``)
    writes the ``language.latent_reasoning`` block the Swift runner needs, beside the
    standard ``language`` fields."""
    argv = ["hybridagent-8b-agentic", "--output-dir", str(tmp_path), "--output-name", "b"]
    if compression is not None:
        argv += ["--compression", compression]
    config = _resolve_export_config(build_parser().parse_args(argv))
    bundle_path = Path(export_pipeline.export_model(config))

    metadata = json.loads((bundle_path / "metadata.json").read_text())
    assert metadata["assets"] == {"main": "b.aimodel"}
    assert metadata["compression"] == (None if compression == "none" else "hybridagent_8b_4bit")
    language = metadata["language"]
    assert language["vocab_size"] == 64
    assert language["max_context_length"] == 32768
    assert language["latent_reasoning"] == _expected_block()
