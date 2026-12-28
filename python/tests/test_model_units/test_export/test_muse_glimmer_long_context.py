# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Muse Glimmer 1.5 past 4096 positions, converted to float16 and run on the local runtime.

A tiny decoder from the published 1.5 ``text_config`` (window 64) runs two turns through 4197
positions as the Swift engines do, so every ring wraps over 60 times and the NoPE layers attend
over every position. The graph is checked against float32 eager on the same schedule, within the
drift float16 eager shows from float32 (``assert_within_float16_drift``): CPU eager and the GPU
graph round differently, so a float16 eager reference would not isolate the conversion.
"""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest
import torch

try:
    from coreai_models.export.macos import export_macos_model, export_to_coreai
    from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLMEmbeddings
    from coreai_models.vlm.export import KV_STATE_NAMES
    from tests._runner_infra.testing_utils import MACOS_27_KNOWN_ISSUE, skip_os_coreai_below_macos

    from ..test_models._tiny_muse_glimmer import (
        LONG_TURNS,
        STATE_NAMES,
        assert_within_float16_drift,
        muse_caches,
        normed_embeddings,
        random_tiny_muse_glimmer,
        run_embeds_schedule_eager,
        run_schedule_converted,
        run_schedule_eager,
        swift_schedule,
        tiny_muse_glimmer_1_5_config,
        xfail_on_os_coreai,
    )

    HAS_COREAI = True
except ImportError:  # pragma: no cover - depends on the installed toolchain
    HAS_COREAI = False

pytestmark = pytest.mark.skipif(not HAS_COREAI, reason="coreai-torch not available")

MAX_CTX = 4608


def _input_ids(config, steps) -> torch.Tensor:  # type: ignore[no-untyped-def]
    assert 4096 < steps[-1].end < MAX_CTX
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, config.vocab_size, (1, steps[-1].end), generator=generator).int()


def test_ring_decoder_converted_fp16_matches_eager_fp32_past_4096_positions() -> None:
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    xfail_on_os_coreai()
    config = tiny_muse_glimmer_1_5_config(max_position_embeddings=MAX_CTX)
    eager = random_tiny_muse_glimmer(config)
    fp16 = copy.deepcopy(eager).half().eval()
    export_config = SimpleNamespace(max_context_length=MAX_CTX, compute_precision="float16")
    program = export_macos_model(copy.deepcopy(fp16), config, export_config)

    steps = swift_schedule(LONG_TURNS, ring=config.sliding_window)
    ids = _input_ids(config, steps)
    state = dict(zip(STATE_NAMES, muse_caches(eager, config, MAX_CTX, torch.float16), strict=True))
    got = asyncio.run(run_schedule_converted(program, steps, {"input_ids": ids}, state))
    want32 = run_schedule_eager(
        eager, ids, steps, muse_caches(eager, config, MAX_CTX, torch.float32)
    )
    want16 = run_schedule_eager(fp16, ids, steps, muse_caches(fp16, config, MAX_CTX, torch.float16))
    assert_within_float16_drift(got, want32, want16)


def test_embeddings_decoder_converted_fp16_matches_eager_fp32_past_4096_positions() -> None:
    """The VL text decoder (inputs_embeds, one linear cache, the window in SDPA) on the unaligned
    2048-token chunks Swift uses for a long VL prompt: one chunk spans 32 windows."""
    skip_os_coreai_below_macos((27, 2), MACOS_27_KNOWN_ISSUE)
    xfail_on_os_coreai()
    config = tiny_muse_glimmer_1_5_config(max_position_embeddings=MAX_CTX)
    text = random_tiny_muse_glimmer(config)
    eager = MuseGlimmerForCausalLMEmbeddings(config, model_device="cpu").float().eval()
    eager.load_state_dict({k: v for k, v in text.state_dict().items() if "embed_tokens" not in k})
    fp16 = copy.deepcopy(eager).half().eval()

    shape = (config.num_hidden_layers, 1, config.num_key_value_heads, MAX_CTX, config.head_dim)
    program = export_to_coreai(
        copy.deepcopy(fp16),
        {
            "inputs_embeds": torch.zeros(1, 64, config.hidden_size, dtype=torch.float16),
            "position_ids": torch.arange(128, dtype=torch.int32).unsqueeze(0),
            "k_cache": torch.zeros(shape, dtype=torch.float16),
            "v_cache": torch.zeros(shape, dtype=torch.float16),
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

    steps = swift_schedule(LONG_TURNS, ring=None)
    embeds = normed_embeddings(text, _input_ids(config, steps), config.rms_norm_eps)
    state = {name: torch.zeros(shape, dtype=torch.float16) for name in KV_STATE_NAMES}
    got = asyncio.run(
        run_schedule_converted(program, steps, {"inputs_embeds": embeds.half()}, state)
    )
    want32 = run_embeds_schedule_eager(eager, config, embeds, steps, MAX_CTX)
    want16 = run_embeds_schedule_eager(fp16, config, embeds.half(), steps, MAX_CTX)
    assert_within_float16_drift(got, want32, want16)
