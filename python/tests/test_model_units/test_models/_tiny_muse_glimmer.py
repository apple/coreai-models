# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""A tiny Muse Glimmer 1.5-shaped decoder and the Swift prefill schedule, for long-context tests.

The config is the published 1.5 ``text_config`` with only the sizes and the sliding window
shrunk: it keeps the [S, S, S, F] layer pattern with RoPE on the sliding layers only (NoPE on
the full layers), the qk scale, the sandwich-norm epsilons, the output multiplier and the
logit softcap.

``swift_schedule`` mirrors how the Swift engines run a conversation through the exported
graphs: all but the last token of each prompt go through ``prefill`` in chunks that end at
sliding-ring boundaries (``prefillChunkSizes`` in ``PrefillGraph.swift``), the last prompt
token goes through ``main`` for its logits, and each decoded token is one more ``main`` step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from coreai_models._constants import MAIN_GRAPH_NAME, PREFILL_GRAPH_NAME

#: ``config.json`` and ``processor_config.json`` copied verbatim from
#: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B (Apache 2.0).
MUSE_GLIMMER_1_5_DIR = Path(__file__).parent / "data" / "muse_glimmer_1_5"

#: Swift's default prefill chunk (``defaultPrefillChunkSize``); the ring caps it at the window.
SWIFT_PREFILL_CHUNK = 2048

#: Two turns of (prompt tokens, decoded tokens): 4197 positions, the second turn starting
#: mid-ring (2093 % 64 == 45).
LONG_TURNS = [(2085, 8), (2100, 4)]


def muse_glimmer_1_5_text_config() -> dict:
    """The ``text_config`` block of the published 1.5 config.json."""
    return json.loads((MUSE_GLIMMER_1_5_DIR / "config.json").read_text())["text_config"]


def tiny_muse_glimmer_1_5_config(**overrides) -> SimpleNamespace:
    """The 1.5 ``text_config`` at tiny sizes: 8 layers ([S, S, S, F] x 2), window 64."""
    text = muse_glimmer_1_5_text_config()
    text.update(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=8,
        vocab_size=256,
        sliding_window=64,
        max_position_embeddings=4608,
    )
    text.update(overrides)
    n_layers = text["num_hidden_layers"]
    text["layer_types"] = list(text["layer_types"][:n_layers])
    text["layer_rope_theta"] = list(text["layer_rope_theta"][:n_layers])
    return SimpleNamespace(**text)


def random_tiny_muse_glimmer(config, seed: int = 0):  # type: ignore[no-untyped-def]
    """A float32 ``MuseGlimmerForCausalLM`` with seeded random weights.

    The four ``1 + w`` sandwich norms get small random ``w`` so each is exercised; ``qk_norm``
    is ones, as the loader sets it (the checkpoint has no tensor for it).
    """
    from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM

    torch.manual_seed(seed)
    model = MuseGlimmerForCausalLM(config, model_device="cpu").float().eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("layernorm.weight"):
                parameter.normal_(0.0, 0.1)
        for layer in model.model.layers:
            layer.self_attn.qk_norm.weight.fill_(1.0)
    return model


def muse_caches(model, config, max_ctx: int, dtype: torch.dtype):  # type: ignore[no-untyped-def]
    """Zeroed (global_k, global_v, sliding_k, sliding_v) caches for ``model``."""

    def zeros(n_layers: int, seq_len: int) -> torch.Tensor:
        return torch.zeros(
            n_layers, 1, config.num_key_value_heads, seq_len, config.head_dim, dtype=dtype
        )

    n_global, n_sliding = model.model.n_global_layers, model.model.n_sliding_layers
    window = config.sliding_window
    return (
        zeros(n_global, max_ctx),
        zeros(n_global, max_ctx),
        zeros(n_sliding, window),
        zeros(n_sliding, window),
    )


@dataclass(frozen=True)
class Step:
    """One call into the exported program: ``graph`` over positions ``[start, end)``."""

    graph: str
    start: int
    end: int


def ring_aligned_chunks(
    token_count: int, chunk_size: int, start: int, ring: int | None
) -> list[int]:
    """``prefillChunkSizes`` with a ring: chunks of ``chunk_size`` that end at ring boundaries.

    ``ring=None`` is the linear-cache path (no ring): plain chunks of ``chunk_size``.
    """
    sizes, position, remaining = [], start, token_count
    while remaining > 0:
        bound = remaining if ring is None else ring - position % ring
        chunk = min(chunk_size, remaining, bound)
        sizes.append(chunk)
        remaining -= chunk
        position += chunk
    return sizes


def swift_schedule(
    turns: list[tuple[int, int]], ring: int | None, chunk_size: int = SWIFT_PREFILL_CHUNK
) -> list[Step]:
    """The steps for ``turns`` of ``(prompt_tokens, decoded_tokens)``, as Swift runs them.

    ``ring=None`` gives the linear-cache schedule the VL decoder runs: prefill chunks of
    ``chunk_size`` (2048 in Swift) with no ring alignment, so one chunk spans many windows.
    """
    steps: list[Step] = []
    position = 0
    for prompt, decoded in turns:
        for size in ring_aligned_chunks(prompt - 1, chunk_size, position, ring):
            steps.append(Step(PREFILL_GRAPH_NAME, position, position + size))
            position += size
        for _ in range(1 + decoded):
            steps.append(Step(MAIN_GRAPH_NAME, position, position + 1))
            position += 1
    return steps


def run_schedule_eager(model, input_ids, steps, caches) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Run ``steps`` through ``model`` over ``caches``; the ``main`` logits, ``[n_main, vocab]``."""
    rows = []
    with torch.no_grad():
        for step in steps:
            model.set_prefill_mode(step.graph == PREFILL_GRAPH_NAME)
            position_ids = torch.arange(step.end, dtype=torch.int32).unsqueeze(0)
            out = model(input_ids[:, step.start : step.end], position_ids, *caches)
            if step.graph == MAIN_GRAPH_NAME:
                rows.append(out[:, -1])
    model.set_prefill_mode(False)
    return torch.cat(rows)
