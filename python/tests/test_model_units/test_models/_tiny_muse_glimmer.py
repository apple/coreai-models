# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tiny Muse Glimmer 1.5 decoders and a packed INT4 checkpoint, shared by the Muse tests.

The configs are the published 1.5 ``text_config`` with only the sizes and the window shrunk.
``swift_schedule`` mirrors how the Swift engines run a conversation (``prefillChunkSizes`` in
``PrefillGraph.swift``): prefill chunks end at ring boundaries, then each token is one ``main``.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    PREFILL_GRAPH_NAME,
    SLIDING_KEY_CACHE_NAME,
    SLIDING_VALUE_CACHE_NAME,
    VALUE_CACHE_NAME,
)
from coreai_models.models.macos import muse_glimmer
from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.primitives.macos.fractional_q4 import unpack_fractional_q4
from tests._runner_infra.testing_utils import uses_os_coreai

#: ``config.json`` of https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B (Apache 2.0).
MUSE_GLIMMER_1_5_DIR = Path(__file__).parent / "data" / "muse_glimmer_1_5"

#: ``config.json`` of https://huggingface.co/meta-models/Muse-Glimmer-30B (1.0, Apache 2.0).
MUSE_GLIMMER_1_0_DIR = Path(__file__).parent / "data" / "muse_glimmer_1_0"

#: The ring decoder's states, in ``muse_caches`` order.
STATE_NAMES = (KEY_CACHE_NAME, VALUE_CACHE_NAME, SLIDING_KEY_CACHE_NAME, SLIDING_VALUE_CACHE_NAME)

#: Two turns of (prompt tokens, decoded tokens): 4197 positions, the second turn starting
#: mid-ring (2093 % 64 == 45).
LONG_TURNS = [(2085, 8), (2100, 4)]

#: The packed checkpoint's weight group (``packed_quant_config.json``), and the text key prefix.
GROUP = 256
PREFIX = "model.language_model."


def published_config(release: str) -> dict:
    """The published ``config.json`` of Muse Glimmer ``release``: ``"1.0"`` or ``"1.5"``."""
    directory = {"1.0": MUSE_GLIMMER_1_0_DIR, "1.5": MUSE_GLIMMER_1_5_DIR}[release]
    return json.loads((directory / "config.json").read_text())


def muse_glimmer_1_5_text_config() -> dict:
    """The ``text_config`` block of the published 1.5 config.json."""
    return published_config("1.5")["text_config"]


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


def tiny_int4_config(**overrides) -> SimpleNamespace:
    """The 1.5 config at the smallest size the 256-weight group allows: [S, F], window 32."""
    fields = dict(
        hidden_size=256,
        intermediate_size=512,
        head_dim=64,
        num_hidden_layers=2,
        vocab_size=64,
        sliding_window=32,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0.0],
    )
    return tiny_muse_glimmer_1_5_config(**(fields | overrides))


def random_tiny_muse_glimmer(config, seed: int = 0) -> MuseGlimmerForCausalLM:
    """A float32 ``MuseGlimmerForCausalLM`` with seeded random weights, the ``1 + w`` sandwich
    norms small and ``qk_norm`` ones, as the loader sets it (the checkpoint has no tensor)."""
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
    return model.create_cache_tensors(config, dtype, max_ctx)


@dataclass(frozen=True)
class Step:
    """One call into the exported program: ``graph`` over positions ``[start, end)``."""

    graph: str
    start: int
    end: int


def swift_schedule(turns: list[tuple[int, int]], ring: int | None) -> list[Step]:
    """The steps for ``turns`` of ``(prompt_tokens, decoded_tokens)``, as Swift runs them.

    Prefill chunks are Swift's 2048 tokens, cut at ring boundaries; ``ring=None`` is the VL
    decoder's schedule, plain 2048-token chunks, so one chunk spans many windows.
    """
    steps: list[Step] = []
    position = 0
    for prompt, decoded in turns:
        remaining = prompt - 1
        while remaining > 0:
            size = min(2048, remaining, ring - position % ring if ring else remaining)
            steps.append(Step(PREFILL_GRAPH_NAME, position, position + size))
            position += size
            remaining -= size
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


def normed_embeddings(text_model, input_ids, eps: float) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """What the embed asset feeds the VL decoder: token rows through a weight-less RMSNorm."""
    with torch.no_grad():
        h = text_model.model.embed_tokens(input_ids)
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)


def run_embeds_schedule_eager(model, config, embeds, steps, max_ctx: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """``run_schedule_eager`` for the inputs_embeds decoder over zeroed linear caches. It has one
    graph, so prefill chunks run on ``main`` too."""
    shape = (config.num_hidden_layers, 1, config.num_key_value_heads, max_ctx, config.head_dim)
    k = torch.zeros(shape, dtype=embeds.dtype)
    v = torch.zeros_like(k)
    rows = []
    with torch.no_grad():
        for step in steps:
            position_ids = torch.arange(step.end, dtype=torch.int32).unsqueeze(0)
            out = model(embeds[:, step.start : step.end], position_ids, k, v)
            if step.graph == MAIN_GRAPH_NAME:
                rows.append(out[:, -1])
    return torch.cat(rows)


async def run_schedule_converted(program, steps, inputs, state) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Run ``steps`` on the converted ``program``; the ``main`` logits, ``[n_main, vocab]``.

    ``inputs`` maps each sequence input to its whole ``[1, total, ...]`` tensor and ``state``
    each state name to its initial tensor. A program without ``prefill`` runs those steps on
    ``main``. Needs ``coreai-torch``.
    """
    import coreai.runtime as rt

    def nd(t: torch.Tensor):  # type: ignore[no-untyped-def]
        return rt.NDArray(data=t.contiguous())

    with tempfile.TemporaryDirectory() as tmp:
        asset = program.save_asset(Path(tmp) / "m.aimodel", rt.AIModelAssetMetadata())
        async with asset.executable() as exe:
            functions = {name: exe.load_function(name) for name in exe.function_names}
            states = {name: nd(t) for name, t in state.items()}
            rows = []
            for step in steps:
                feed = {name: nd(t[:, step.start : step.end]) for name, t in inputs.items()}
                feed["position_ids"] = nd(torch.arange(step.end, dtype=torch.int32).unsqueeze(0))
                function = functions.get(step.graph, functions[MAIN_GRAPH_NAME])
                out = await function(feed, state=states)
                if step.graph == MAIN_GRAPH_NAME:
                    logits = torch.from_numpy(out["logits"].numpy().copy()).float()
                    rows.append(logits.reshape(-1, logits.shape[-1])[-1:])
    return torch.cat(rows)


def pack_nibbles(q: torch.Tensor) -> torch.Tensor:
    """Two codes per byte, the even column in the low nibble (``packed_quant_config.json``)."""
    q = q.to(torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4)


def spec_unpack(packed: torch.Tensor) -> torch.Tensor:
    """``packed_quant_config.json``'s ``unpack``, as written there."""
    return torch.stack([packed & 0x0F, packed >> 4], -1).reshape(packed.shape[0], -1)


def quantize_fractional_q4(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(weight_packed, weight_scale, weight_offset)`` of ``weight`` ``[N, K]`` by
    ``qat_quantization_spec.json``: ``span = where(high - low > 0, high - low, abs(high))``,
    ``scale = fp16(max(span / 15, 2^-24))``, ``offset = fp16(low / scale)``,
    ``q = rtne(w / scale - offset).clamp(0, 15)``, per 256-weight group along K."""
    rows, cols = weight.shape
    groups = weight.float().view(rows, cols // GROUP, GROUP)
    low, high = groups.amin(-1), groups.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = torch.clamp(span / 15.0, min=2.0**-24).half()
    offset = (low / scale.float()).half()
    q = torch.round(groups / scale.float()[..., None] - offset.float()[..., None]).clamp(0, 15)
    return pack_nibbles(q.view(rows, cols)), scale, offset


def save_tiny_int4_checkpoint(
    path: Path, config: SimpleNamespace, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Write a packed checkpoint of ``config`` to ``path``; return the tensors written.

    Every Linear and Embedding is packed by the spec, the norms are bfloat16, and one INT8
    tensor stands in for the vision tower, which the text loaders must skip.
    """
    torch.manual_seed(seed)
    model = MuseGlimmerForCausalLM(config, model_device="meta")
    tensors: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            key = name.replace("model.", PREFIX, 1)
            packed, scale, offset = quantize_fractional_q4(torch.randn(module.weight.shape) * 0.05)
            tensors[f"{key}.weight_packed"] = packed
            tensors[f"{key}.weight_scale"] = scale
            tensors[f"{key}.weight_offset"] = offset
    for name, parameter in model.named_parameters():
        if name.endswith("norm.weight") and "qk_norm" not in name:
            base = 1.0 if name == "model.norm.weight" else 0.0
            norm = base + torch.randn(parameter.shape) * 0.1
            tensors[name.replace("model.", PREFIX, 1)] = norm.bfloat16()
    tensors["model.vision_tower.layers.0.attn.v_proj.weight"] = torch.randint(
        -127, 128, (32, 32), dtype=torch.int8
    )
    raw = {
        "model_type": "muse_glimmer",
        "text_config": vars(config),
        "vision_config": {},
        "quantization_config": {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": GROUP,
        },
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(raw))
    save_file(tensors, str(path / "model.safetensors"))
    return tensors


class _LocalBackend:
    def snapshot(self, model_id: str, *, allow_patterns=None) -> str:
        return model_id


def use_local_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the Muse Glimmer text loaders read a local directory instead of downloading."""
    monkeypatch.setattr(muse_glimmer, "get_backend", lambda _name: _LocalBackend())


def load_int4_model(
    path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> MuseGlimmerForCausalLM:
    """The model the ``native_quantized`` export loads from the checkpoint at ``path``."""
    use_local_checkpoints(monkeypatch)
    return MuseGlimmerForCausalLM.from_hf_memory_efficient(
        str(path), target_dtype=dtype, checkpoint_quantization="fractional_q4"
    ).eval()


def dequantize_fractional_q4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """The weights ``[N, K]`` as the checkpoint defines them: ``(q + offset) * scale`` in float32,
    cast to ``dtype``. bfloat16, the default, is the trained values bit for bit."""
    rows = packed.shape[0]
    q = unpack_fractional_q4(packed).float().view(rows, -1, GROUP)
    weight = (q + offset.float()[..., None]) * scale.float()[..., None]
    return weight.view(rows, -1).to(dtype)


def dense_reference_model(
    tensors: dict[str, torch.Tensor], config: SimpleNamespace, weight_dtype: torch.dtype
) -> MuseGlimmerForCausalLM:
    """A float32 Muse Glimmer with plain weights dequantized from ``tensors``: ``torch.bfloat16``
    gives the trained weights, ``torch.float32`` the exact products before that rounding."""
    config = MuseGlimmerForCausalLM._get_reauthored_config(SimpleNamespace(**vars(config)))
    model = MuseGlimmerForCausalLM(config, model_device="cpu").float().eval()
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in tensors.items():
        name = key.replace(PREFIX, "model.", 1)
        if key.endswith(".weight_packed"):
            base = key.removesuffix("_packed")
            weight = dequantize_fractional_q4(
                tensor, tensors[f"{base}_scale"], tensors[f"{base}_offset"], weight_dtype
            )
            state_dict[name.removesuffix("_packed")] = weight.float()
        elif key.endswith(".weight") and not key.startswith("model.vision_"):
            state_dict[name] = tensor.float()
    result = nn.Module.load_state_dict(model, state_dict, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all("qk_norm" in key for key in result.missing_keys), result.missing_keys
    for layer in model.model.layers:
        nn.init.ones_(layer.self_attn.qk_norm.weight)
    return model


def xfail_on_os_coreai() -> None:
    """End the calling test as an expected failure on the macOS Core AI framework, before it loads a
    graph: there, compiling a float16 state update with a dynamic row count for the Neural Engine
    can crash or hang the process (#719). The bundled runtime still runs the test."""
    if uses_os_coreai():
        pytest.xfail("the macOS Core AI framework can crash compiling this graph (#719)")


def assert_within_float16_drift(got, want32, want16) -> None:  # type: ignore[no-untyped-def]
    """A float16 graph strays from float32 no further than a few times float16 eager does: in size
    (plus 1e-2 of the range) and in direction (mean per-row cosine miss, plus 1e-4; worst row under
    0.05). Two float16 implementations drift about that far, in different directions. The bundled
    runtime rounds further, so it gets more room. A wrong cache slot or window costs far more."""
    from tests._runner_infra.testing_utils import uses_os_coreai

    room = 2 if uses_os_coreai() else 4
    assert got.shape == want32.shape == want16.shape
    assert torch.isfinite(got).all()
    scale = want32.abs().max()
    assert scale > 0
    drift = ((want16.float() - want32).abs().max() / scale).item()
    error = ((got - want32).abs().max() / scale).item()
    assert error < room * drift + 1e-2, f"logits: {error:.4g} from float32, drift {drift:.4g}"
    cosine = torch.nn.functional.cosine_similarity
    miss16 = 1 - cosine(want16.float(), want32, dim=-1)
    miss = 1 - cosine(got, want32, dim=-1)
    # Per row the bundled runtime rounds about 5.5x further than float16 eager (median; p99 ~24x),
    # so bound the mean and guard only the worst row.
    mean_room = 2 if uses_os_coreai() else 8
    assert miss.mean().item() < mean_room * miss16.mean().item() + 1e-4, (
        f"cosine: mean 1 - {miss.mean().item():.4g}, "
        f"float16 eager mean 1 - {miss16.mean().item():.4g}"
    )
    assert miss.max().item() < 0.05, f"cosine: worst row 1 - {miss.max().item():.4g}"
