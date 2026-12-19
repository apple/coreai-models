# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Muse Glimmer 1.5 at long context, converted: float16 graphs on the local runtime.

A tiny decoder built from the published 1.5 ``text_config`` (the [S, S, S, F] pattern, NoPE on
the full layers, the real qk scale, norm epsilons, output multiplier and softcap) with a
64-key sliding window runs two turns through 4197 positions the way the Swift engines run it:
``prefill`` in chunks, ``main`` for each turn's last prompt token and each decoded token. Every
sliding ring wraps over 60 times and the full-attention layers attend over every position, so
this covers the ring writes, both window masks, RoPE past 4096 positions and NoPE softmax over
thousands of keys in float16.

Logits and caches are checked against float32 eager on the same schedule, within the drift the
float16 eager model shows from float32 plus a fixed slack. A float16 eager reference would not
isolate the conversion: CPU eager and the GPU graph round differently, and two float16 runs drift
apart about as far as each drifts from float32. A wrong slot write still moves a row by O(1).
The VL decoder runs the ring-aligned schedule and the unaligned one Swift uses for long prompts.
"""

from __future__ import annotations

import asyncio
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    PREFILL_GRAPH_NAME,
    SLIDING_KEY_CACHE_NAME,
    SLIDING_VALUE_CACHE_NAME,
    VALUE_CACHE_NAME,
)

try:
    import coreai.runtime as rt

    from coreai_models.export.macos import export_macos_model, export_to_coreai
    from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLMEmbeddings
    from coreai_models.vlm.export import KV_STATE_NAMES
    from tests._runner_infra.testing_utils import MACOS_27_KNOWN_ISSUE, skip_os_coreai_below_macos

    from ..test_models._tiny_muse_glimmer import (
        LONG_TURNS,
        muse_caches,
        random_tiny_muse_glimmer,
        run_schedule_eager,
        swift_schedule,
        tiny_muse_glimmer_1_5_config,
    )

    HAS_COREAI = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_COREAI = False

pytestmark = pytest.mark.skipif(not HAS_COREAI, reason="coreai-torch not available")

MAX_CTX = 4608
_STATE_NAMES = (KEY_CACHE_NAME, VALUE_CACHE_NAME, SLIDING_KEY_CACHE_NAME, SLIDING_VALUE_CACHE_NAME)


async def _run_converted(program, caches, input_ids, steps):  # type: ignore[no-untyped-def]
    """Run ``steps`` on the converted program; the ``main`` logits and the final states."""

    def nd(t: torch.Tensor):  # type: ignore[no-untyped-def]
        return rt.NDArray(data=t.contiguous())

    with tempfile.TemporaryDirectory() as tmp:
        asset = program.save_asset(Path(tmp) / "m.aimodel", rt.AIModelAssetMetadata())
        async with asset.executable() as exe:
            assert set(exe.function_names) == {MAIN_GRAPH_NAME, PREFILL_GRAPH_NAME}
            functions = {name: exe.load_function(name) for name in exe.function_names}
            state = {name: nd(t) for name, t in zip(_STATE_NAMES, caches, strict=True)}
            rows = []
            for step in steps:
                inputs = {
                    "input_ids": nd(input_ids[:, step.start : step.end]),
                    "position_ids": nd(torch.arange(step.end, dtype=torch.int32).unsqueeze(0)),
                }
                out = await functions[step.graph](inputs, state=state)
                if step.graph == MAIN_GRAPH_NAME:
                    logits = torch.from_numpy(out["logits"].numpy().copy()).float()
                    rows.append(logits.reshape(-1, logits.shape[-1])[-1:])
            final = {
                name: torch.from_numpy(arr.numpy().copy()).float() for name, arr in state.items()
            }
    return torch.cat(rows), final


def test_converted_fp16_matches_eager_fp32_past_4096_positions() -> None:
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    config = tiny_muse_glimmer_1_5_config(max_position_embeddings=MAX_CTX)
    eager = random_tiny_muse_glimmer(config)
    model = copy.deepcopy(eager).half().eval()
    reference16 = copy.deepcopy(model)
    program = export_macos_model(
        model, config, SimpleNamespace(max_context_length=MAX_CTX, compute_precision="float16")
    )

    steps = swift_schedule(LONG_TURNS, ring=config.sliding_window)
    total = steps[-1].end
    assert 4096 < total < MAX_CTX
    torch.manual_seed(1)
    input_ids = torch.randint(0, config.vocab_size, (1, total), dtype=torch.int32)

    got, state = asyncio.run(
        _run_converted(
            program, muse_caches(eager, config, MAX_CTX, torch.float16), input_ids, steps
        )
    )
    ref32_caches = muse_caches(eager, config, MAX_CTX, torch.float32)
    want = run_schedule_eager(eager, input_ids, steps, ref32_caches)
    # The float16 eager model on the same schedule gives the drift that float16 alone costs. Two
    # float16 implementations (CPU eager, the GPU graph) round differently and drift apart about
    # as far as each drifts from float32, so the graph is bounded against float32 by that drift
    # plus a fixed slack, never against float16 eager directly.
    ref16_caches = muse_caches(reference16, config, MAX_CTX, torch.float16)
    want16 = run_schedule_eager(reference16, input_ids, steps, ref16_caches).float()

    n_main = sum(step.graph == MAIN_GRAPH_NAME for step in steps)
    assert got.shape == want.shape == want16.shape == (n_main, config.vocab_size)
    assert torch.isfinite(got).all()
    # Scale-free: the tiny model's logits are small (output_multiplier 0.196), so bound the error
    # by the reference's range, and require every row to point the same way.
    scale = want.abs().max()
    assert scale > 0
    drift = ((want16 - want).abs().max() / scale).item()
    error = ((got - want).abs().max() / scale).item()
    assert error < drift + 2e-2, f"logits: {error:.4g} from float32, drift {drift:.4g}"
    assert torch.nn.functional.cosine_similarity(got, want, dim=-1).min().item() > 0.999

    # The caches the graphs wrote, against float32 eager on the same schedule, within float16
    # eager's own drift plus the same slack; a wrong slot write moves a row by O(1) of the range.
    # The global caches are compared over every written position and must stay zero beyond it;
    # the sliding rings are compared whole, as left by the last write.
    for name, ref32, ref16 in zip(_STATE_NAMES, ref32_caches, ref16_caches, strict=True):
        got_cache, want_cache, want16_cache = state[name], ref32, ref16.float()
        if name in (KEY_CACHE_NAME, VALUE_CACHE_NAME):
            assert (got_cache[..., total:, :] == 0).all(), name
            got_cache, want_cache, want16_cache = (
                c[..., :total, :] for c in (got_cache, want_cache, want16_cache)
            )
        cache_scale = want_cache.abs().max()
        assert cache_scale > 0, name
        drift = ((want16_cache - want_cache).abs().max() / cache_scale).item()
        error = ((got_cache - want_cache).abs().max() / cache_scale).item()
        assert error < drift + 2e-2, f"{name}: {error:.4g} of its range, drift {drift:.4g}"
        cosine = torch.nn.functional.cosine_similarity(got_cache, want_cache, dim=-1)
        assert cosine.min().item() > 0.99, name


async def _run_converted_embeds(program, caches, inputs_embeds, steps):  # type: ignore[no-untyped-def]
    """Run ``steps`` on the converted inputs_embeds decoder; its ``main`` logits, one row per
    ``main`` step. The embeddings decoder exports one graph, so prefill chunks run on it too."""

    def nd(t: torch.Tensor):  # type: ignore[no-untyped-def]
        return rt.NDArray(data=t.contiguous())

    with tempfile.TemporaryDirectory() as tmp:
        asset = program.save_asset(Path(tmp) / "m.aimodel", rt.AIModelAssetMetadata())
        async with asset.executable() as exe:
            assert set(exe.function_names) == {MAIN_GRAPH_NAME}
            main = exe.load_function(MAIN_GRAPH_NAME)
            state = {name: nd(t) for name, t in zip(KV_STATE_NAMES, caches, strict=True)}
            rows = []
            for step in steps:
                inputs = {
                    "inputs_embeds": nd(inputs_embeds[:, step.start : step.end]),
                    "position_ids": nd(torch.arange(step.end, dtype=torch.int32).unsqueeze(0)),
                }
                out = await main(inputs, state=state)
                if step.graph == MAIN_GRAPH_NAME:
                    logits = torch.from_numpy(out["logits"].numpy().copy()).float()
                    rows.append(logits.reshape(-1, logits.shape[-1])[-1:])
    return torch.cat(rows)


def _eager_embeds_logits(model, config, embeds, dtype, steps) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """The ``main`` logits of the inputs_embeds decoder run eagerly over ``steps``."""
    shape = (config.num_hidden_layers, 1, config.num_key_value_heads, MAX_CTX, config.head_dim)
    k, v = torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)
    rows = []
    with torch.no_grad():
        for step in steps:
            position_ids = torch.arange(step.end, dtype=torch.int32).unsqueeze(0)
            out = model(embeds[:, step.start : step.end], position_ids, k, v)
            if step.graph == MAIN_GRAPH_NAME:
                rows.append(out[:, -1])
    return torch.cat(rows)


def test_converted_embeddings_decoder_matches_eager_fp32_past_4096_positions() -> None:
    """The VLM text decoder (inputs_embeds, one linear cache) at float16, past 4096 positions.

    Its sliding layers share the linear cache and window it with SDPA. Two schedules run: the
    ring-aligned chunks the ring decoder above runs, and the unaligned chunks Swift uses for a long
    VL prompt (2048 tokens, 32 windows at this window size). The reference is the float32 eager
    model; the float16 eager model gives the drift that float16 alone costs.
    """
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    config = tiny_muse_glimmer_1_5_config(max_position_embeddings=MAX_CTX)
    text = random_tiny_muse_glimmer(config)
    eager = MuseGlimmerForCausalLMEmbeddings(config, model_device="cpu").float().eval()
    eager.load_state_dict(
        {k: v for k, v in text.state_dict().items() if "embed_tokens" not in k}, strict=True
    )
    fp16 = copy.deepcopy(eager).half().eval()

    n_layers, n_kv, head_dim = config.num_hidden_layers, config.num_key_value_heads, config.head_dim
    program = export_to_coreai(
        fp16,
        {
            "inputs_embeds": torch.zeros(1, 64, config.hidden_size, dtype=torch.float16),
            "position_ids": torch.arange(128, dtype=torch.int32).unsqueeze(0),
            "k_cache": torch.zeros(n_layers, 1, n_kv, MAX_CTX, head_dim, dtype=torch.float16),
            "v_cache": torch.zeros(n_layers, 1, n_kv, MAX_CTX, head_dim, dtype=torch.float16),
        },
        dynamic_shapes={
            "inputs_embeds": {1: torch.export.Dim("query_len", max=MAX_CTX - 2)},
            "position_ids": {1: torch.export.Dim("seq_pos", min=64, max=MAX_CTX - 1)},
            "k_cache": None,
            "v_cache": None,
        },
        input_names=("inputs_embeds", "position_ids"),
        output_names=("logits",),
        state_names=KV_STATE_NAMES,
    )

    ring_steps = swift_schedule(LONG_TURNS, ring=config.sliding_window)
    unaligned_steps = swift_schedule(LONG_TURNS, ring=None)
    total = ring_steps[-1].end
    assert 4096 < total < MAX_CTX
    assert unaligned_steps[-1].end == total
    torch.manual_seed(1)
    input_ids = torch.randint(0, config.vocab_size, (1, total), dtype=torch.int32)
    with torch.no_grad():  # the embed asset's weight-less RMSNorm over the token table
        h = text.model.embed_tokens(input_ids)
        embeds = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps)

    for label, steps in (("ring-aligned", ring_steps), ("unaligned", unaligned_steps)):
        want32 = _eager_embeds_logits(eager, config, embeds, torch.float32, steps)
        want16 = _eager_embeds_logits(fp16, config, embeds.half(), torch.float16, steps)

        zeros16 = torch.zeros(n_layers, 1, n_kv, MAX_CTX, head_dim, dtype=torch.float16)
        got = asyncio.run(
            _run_converted_embeds(program, (zeros16.clone(), zeros16.clone()), embeds.half(), steps)
        )

        n_main = sum(step.graph == MAIN_GRAPH_NAME for step in steps)
        assert got.shape == want16.shape == want32.shape == (n_main, config.vocab_size), label
        assert torch.isfinite(got).all(), label
        # float16 eager's own drift from float32 on this schedule; the graph may not stray further
        # from float32 than that plus a 2e-2 slack. Not against float16 eager directly: the CPU
        # and the GPU round differently and drift apart about as far as each drifts from float32.
        scale32 = want32.abs().max()
        assert scale32 > 0, label
        drift = ((want16 - want32).abs().max() / scale32).item()
        error32 = ((got - want32).abs().max() / scale32).item()
        assert error32 < drift + 2e-2, f"{label}: {error32:.4g} from float32, drift {drift:.4g}"
        cosine32 = torch.nn.functional.cosine_similarity(got, want32, dim=-1).min().item()
        assert cosine32 > 0.999, label
