# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the macOS Qwen4-MoE model.

transformers has no Qwen4 at the pinned version, so there is no Hugging Face reference
here: these tests check the hash against its int64 definition, the weight re-cutting, that
chunked decoding carries every state, and the export contract and metadata.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig

from coreai_models._constants import (
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    NGRAM_IDS_INPUT_NAME,
    PLE_CONV_STATES_NAME,
    PREFILL_CHUNK_SIZE_METADATA_KEY,
    PREFILL_CHUNK_THRESHOLD_METADATA_KEY,
    RUNTIME_KV_CACHE_INITIAL_CAPACITY,
)
from coreai_models.export.bundle import _write_metadata
from coreai_models.models.base import FileBackedTensors, TraceSpec
from coreai_models.models.macos.qwen4 import (
    PREFILL_CHUNK_TOKENS,
    NGramEmbedding,
    Qwen4ForCausalLM,
    ngram_head_vocab_sizes,
    ngram_layer_multipliers,
    qwen4_language_metadata,
)
from coreai_models.models.registry import _register_novel_configs, get_model_entry
from coreai_models.primitives.macos.rms_norm import RMSNormGated

from .._tiny_qwen4 import random_tiny_qwen4, tiny_qwen4_config

# Values of Qwen/Qwen4-35B-A3B's text config.
_REAL = {
    "vocab_size": 248320,
    "eos_token_id": 248044,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10_000_000,
}
# `layers.1.ple.ple_embedding.layer_multipliers` as stored in the checkpoint.
_REAL_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]


def _real_text_config(**overrides):
    """The tiny config with the checkpoint's n-gram fields (the metadata reads only those)."""
    return tiny_qwen4_config(**_REAL, **overrides)


def _real_embedding(embedding_dim: int = 64) -> NGramEmbedding:
    _register_novel_configs()
    config = AutoConfig.for_model("qwen4_moe_text", **_REAL)
    with torch.device("meta"):
        return NGramEmbedding(config, embedding_dim, 0)


def test_ngram_hash_matches_int64_formula():
    emb = _real_embedding()
    eos = _REAL["eos_token_id"]
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, _REAL["vocab_size"], (4, 2048), generator=g)
    ids[:, ::37] = eos
    ids[:, 100:104] = eos  # an EOS run
    ids[0, :8] = _REAL["vocab_size"] - 1
    ids[1, :8] = 0

    captured = {}
    for i, table in enumerate(emb.ngram_tables):

        def fake(x, i=i):
            captured[i] = x
            return torch.zeros(*x.shape, 4)

        table.forward = fake
    emb(ids.to(torch.int32))
    got = torch.stack([captured[i] for i in range(16)], -1).long()

    h = ids.long()
    t0, t1 = h[:, 2:], h[:, 1:-1]
    t2 = torch.where(t1 == eos, eos, h[:, :-2])
    m = emb.multipliers
    primes = torch.tensor(emb.head_vocab_sizes)
    bigram = (t0 * m[0]) ^ (t1 * m[1])
    trigram = bigram ^ (t2 * m[2])
    ref = torch.cat([bigram[..., None] % primes[:8], trigram[..., None] % primes[8:]], -1)
    assert torch.equal(got, ref)


def test_ngram_hash_constants_match_checkpoint():
    multipliers = ngram_layer_multipliers(_REAL["vocab_size"], _REAL["ngram_size"], 0, 1234)
    assert multipliers == _REAL_MULTIPLIERS
    assert _real_embedding().multipliers == _REAL_MULTIPLIERS
    assert ngram_head_vocab_sizes(_REAL["ngram_vocab_size_base"], 16, 0)[:2] == [10000019, 10000079]


def test_split_ngram_shards():
    emb = _real_embedding(embedding_dim=16 * 2)
    emb.head_vocab_sizes = [5, 7, 6] + [4] * 13
    emb.head_offsets = [sum(emb.head_vocab_sizes[:i]) for i in range(16)]
    joined = torch.randn(sum(emb.head_vocab_sizes) + 10, 2)  # padding rows at the end
    shards = list(joined.chunk(10))
    assert len({s.shape[0] for s in shards}) == 1
    prefix = "p."
    keys = [f"{prefix}ngram_embedding.shard_{n}.weight" for n in range(10)]
    # Not in numeric order; sorted as strings, shard_10 would also precede shard_2.
    state = {keys[n]: shards[n] for n in (9, 2, 0, 5, 1, 8, 3, 7, 4, 6)}
    Qwen4ForCausalLM._split_ngram_shards(state, prefix, emb)
    assert not any("shard_" in k for k in state)
    for h, (off, rows) in enumerate(zip(emb.head_offsets, emb.head_vocab_sizes, strict=True)):
        assert torch.equal(state[f"{prefix}ngram_tables.{h}.weight"], joined[off : off + rows])

    short = {k: shards[n] for n, k in enumerate(keys[:5])}
    with pytest.raises(ValueError):
        Qwen4ForCausalLM._split_ngram_shards(short, prefix, emb)


def test_split_ngram_shards_streaming(tmp_path):
    """The spilled heads equal the in-RAM split, and each reloaded head is a file-backed view."""
    emb = _real_embedding(embedding_dim=16 * 2)
    emb.head_vocab_sizes = [5, 7, 6] + [4] * 13
    emb.head_offsets = [sum(emb.head_vocab_sizes[:i]) for i in range(16)]
    joined = torch.randn(sum(emb.head_vocab_sizes) + 10, 2)  # padding rows at the end
    shards = list(joined.chunk(10))
    prefix = "p."
    keys = [f"{prefix}ngram_embedding.shard_{n}.weight" for n in range(10)]
    # The shards come from a checkpoint file, as they do in a real load.
    save_file({key: shard for key, shard in zip(keys, shards, strict=True)}, str(tmp_path / "s.st"))
    with safe_open(str(tmp_path / "s.st"), "pt") as f:
        expected = {key: f.get_tensor(key) for key in keys}
        state = {key: f.get_tensor(key) for key in keys}
    Qwen4ForCausalLM._split_ngram_shards(expected, prefix, emb)

    file_backed = FileBackedTensors()
    spill = tmp_path / "spill"
    Qwen4ForCausalLM._split_ngram_shards(
        state, prefix, emb, spill_dir=str(spill), file_backed=file_backed, layer_index=1
    )

    assert not any("shard_" in key for key in state)
    for h in range(16):
        name = f"{prefix}ngram_tables.{h}.weight"
        assert torch.equal(state[name], expected[name]), h
        assert file_backed.covers(state[name]), h
        assert (spill / f"layer_1_ngram_head_{h}.safetensors").is_file(), h


def test_spilled_ngram_heads_do_not_overwrite_across_layers(tmp_path):
    """Two layers spill into different files: the first layer's tables stay as they were."""
    emb = _real_embedding(embedding_dim=16 * 2)
    emb.head_vocab_sizes = [5, 7, 6] + [4] * 13
    emb.head_offsets = [sum(emb.head_vocab_sizes[:i]) for i in range(16)]
    spill = tmp_path / "spill"
    file_backed = FileBackedTensors()

    def split(layer: int) -> tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        torch.manual_seed(layer)
        rows = torch.randn(sum(emb.head_vocab_sizes), 32)
        prefix = f"model.layers.{layer}.ple.ple_embedding."
        state = {
            f"{prefix}ngram_embedding.shard_{n}.weight": shard.clone()
            for n, shard in enumerate(rows.chunk(10))
        }
        # The in-RAM split is the reference the spilled tables must equal.
        reference = {key: value.clone() for key, value in state.items()}
        Qwen4ForCausalLM._split_ngram_shards(reference, prefix, emb)
        Qwen4ForCausalLM._split_ngram_shards(
            state, prefix, emb, spill_dir=str(spill), file_backed=file_backed, layer_index=layer
        )
        return prefix, state, reference

    prefix1, state1, reference1 = split(1)
    first = {h: state1[f"{prefix1}ngram_tables.{h}.weight"] for h in range(16)}
    split(2)

    assert len(list(spill.glob("*.safetensors"))) == 32
    for h in range(16):
        name = f"{prefix1}ngram_tables.{h}.weight"
        assert file_backed.covers(first[h]), h
        assert torch.equal(first[h], reference1[name]), h


def _ids_with_eos():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 200, (1, 24), generator=g, dtype=torch.int32)
    ids[0, [3, 4, 13, 20]] = 7  # EOS runs and lone EOS, one right at a chunk boundary
    return ids


def test_chunked_decode_matches_single_call():
    model = random_tiny_qwen4()
    ids = _ids_with_eos()
    chunks = [(0, 9), *[(i, i + 1) for i in range(9, 14)], (14, 24)]
    with torch.no_grad():
        full_state = model.new_eager_state(dtype=torch.float32, device="cpu", max_seq_len=32)
        full = model.eager_step(ids, full_state)
        state = model.new_eager_state(dtype=torch.float32, device="cpu", max_seq_len=32)
        inc = torch.cat([model.eager_step(ids[:, a:b], state) for a, b in chunks], 1)
    assert full.abs().max() > 0.1
    torch.testing.assert_close(inc, full, atol=3e-5, rtol=1e-5)


def test_indexed_attention_is_full_attention():
    def build(attention_type):
        config = tiny_qwen4_config(layer_types=["linear_attention"] * 3 + [attention_type])
        model = Qwen4ForCausalLM(config, model_device="meta")
        counts = (
            Qwen4ForCausalLM.kv_cache_layer_count(config),
            Qwen4ForCausalLM.delta_cache_layer_count(config),
        )
        return [b.layer_type for b in model.model.layers], counts, model

    indexed_types, indexed_counts, model = build("indexed_attention")
    full_types, full_counts, _ = build("full_attention")
    assert indexed_types == full_types
    assert indexed_counts == full_counts == (1, 3)
    assert hasattr(model.model.layers[3], "self_attn")


def test_real_config_parameters_fit_int32():
    # Dimensions of Qwen/Qwen4-35B-A3B's text config. No tensor may reach 2**31 elements
    # (GPU gather limit).
    config = tiny_qwen4_config(
        hidden_size=2048,
        num_hidden_layers=40,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_lowrank=256,
        ple_embed_dim=2048,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=128,
        indexer_n_heads=4,
        indexer_head_dim=128,
        ngram_vocab_size_base=10_000_000,
        vocab_size=248320,
        eos_token_id=248044,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        max_position_embeddings=1048576,
    )
    model = Qwen4ForCausalLM(config, model_device="meta")
    too_big = {n: p.numel() for n, p in model.named_parameters() if p.numel() >= 2**31}
    assert not too_big


def test_stack_experts_fuses_gate_up():
    config = tiny_qwen4_config(num_hidden_layers=1, layer_types=["linear_attention"])
    model = Qwen4ForCausalLM(config, model_device="meta")
    switch = model.model.layers[0].mlp.switch_mlp
    e, i, h = config.num_experts, config.moe_intermediate_size, config.hidden_size
    assert not hasattr(switch, "gate_proj") and not hasattr(switch, "up_proj")
    assert switch.gate_up_proj.weight.shape == (1, e, 2 * i, h)
    assert switch.down_proj.weight.shape == (1, e, h, i)

    gate, up, down = torch.randn(e, i, h), torch.randn(e, i, h), torch.randn(e, h, i)
    gate_up = torch.cat([gate, up], dim=1)
    src = "model.layers.0.mlp."
    dst = f"{src}switch_mlp."

    # Published layout: experts.gate_up_proj (E, 2I, H), gate rows first.
    fused = {f"{src}experts.gate_up_proj": gate_up, f"{src}experts.down_proj": down}
    model._stack_experts(fused)
    assert set(fused) == {f"{dst}gate_up_proj.weight", f"{dst}down_proj.weight"}
    assert torch.equal(fused[f"{dst}gate_up_proj.weight"], gate_up.unsqueeze(0))
    assert torch.equal(fused[f"{dst}down_proj.weight"], down.unsqueeze(0))

    # save_pretrained layout: experts.<e>.{gate,up,down}_proj.weight.
    per_expert = {}
    for n in range(e):
        per_expert[f"{src}experts.{n}.gate_proj.weight"] = gate[n]
        per_expert[f"{src}experts.{n}.up_proj.weight"] = up[n]
        per_expert[f"{src}experts.{n}.down_proj.weight"] = down[n]
    model._stack_experts(per_expert)
    assert set(per_expert) == set(fused)
    for k in fused:
        assert torch.equal(per_expert[k], fused[k])


def test_rms_norm_gated_activation():
    torch.manual_seed(0)
    x, gate = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
    plain = RMSNormGated(16)
    plain.weight.data.normal_()
    normed = plain(x)  # no gate: just the normalization
    sigmoid = RMSNormGated(16, activation="sigmoid")
    sigmoid.weight.data.copy_(plain.weight.data)
    torch.testing.assert_close(sigmoid(x, gate), normed * torch.sigmoid(gate))
    torch.testing.assert_close(plain(x, gate), normed * torch.nn.functional.silu(gate))
    with pytest.raises(ValueError):
        RMSNormGated(16, activation="relu")


def test_ngram_ids_lookup_is_the_history_embedding():
    """The ids of a token history index the same rows as the history's embedding."""
    model = Qwen4ForCausalLM(tiny_qwen4_config()).float().eval()
    emb = model.ngram_embedding()
    ids = _ids_with_eos()
    history = torch.cat([model.initial_ngram_history(), ids], dim=1)
    ngram_ids = emb.hash_ids(history)
    assert ngram_ids.shape == (1, 24, 16) and ngram_ids.dtype == torch.int32
    assert torch.equal(emb.lookup(ngram_ids), emb(history))


def test_ngram_ids_initial_history_is_eos():
    """The engine starts each sequence from EOS, EOS, the reference's initial history."""
    model = Qwen4ForCausalLM(tiny_qwen4_config(), model_device="meta")
    assert model.initial_ngram_history().tolist() == [[7, 7]]
    assert model.ngram_embedding().hash_constants()["initial_history"] == [7, 7]


def _contract(model, config):
    spec = TraceSpec(max_context_length=2048)
    refs = model.build_reference_inputs(config, torch.float32, spec)
    shapes = model.build_dynamic_shapes(config, spec)
    model.validate_export_contract(refs, shapes)
    return refs[MAIN_GRAPH_NAME], shapes[MAIN_GRAPH_NAME]


def test_export_contract_ngram_ids_input():
    config = tiny_qwen4_config()
    model = Qwen4ForCausalLM(config, model_device="meta")
    refs, shapes = _contract(model, config)
    assert model.export_input_names()[MAIN_GRAPH_NAME] == (
        "input_ids",
        "position_ids",
        NGRAM_IDS_INPUT_NAME,
    )
    states = model.export_state_names()[MAIN_GRAPH_NAME]
    assert states[-1] == PLE_CONV_STATES_NAME
    assert "ple_conv_states" in refs
    ngram_ids = refs["ngram_ids"]
    assert ngram_ids.dtype == torch.int32
    assert ngram_ids.shape == (1, refs["input_ids"].shape[1], 16)
    assert ngram_ids.min() >= 0 and ngram_ids.max() < min(model.ngram_embedding().head_vocab_sizes)
    # The same dynamic sequence Dim as input_ids, so both entrypoints take any S.
    assert shapes["ngram_ids"] == shapes["input_ids"]
    # Positional order for the quantizer; inputs before states.
    args = model.reference_inputs_as_args(refs)
    assert args[2] is ngram_ids and len(args) == 7  # the KV pairs are one tuple
    # prefill takes the same inputs.
    assert model.exports_prefill_graph
    assert model.export_prefill_input_names() == model.export_input_names()[MAIN_GRAPH_NAME]


def test_ngram_ids_input_needs_one_ple_layer():
    with pytest.raises(ValueError, match="one PLE layer"):
        Qwen4ForCausalLM(
            tiny_qwen4_config(num_hidden_layers=4, ple_layer_ids=[1, 2]), model_device="meta"
        )


def test_language_metadata_ngram_hash(tmp_path):
    _register_novel_configs()
    config = AutoConfig.for_model("qwen4_moe", text_config=_real_text_config().to_dict())
    entry = get_model_entry("qwen4_moe")
    assert entry.language_metadata is qwen4_language_metadata
    extra = entry.language_metadata("unused", config.text_config)
    assert qwen4_language_metadata("unused", config) == extra  # top-level config too
    _write_metadata(
        tmp_path, "Qwen/Qwen4-35B-A3B", config.text_config, "none", "m", extra_language=extra
    )
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["metadata_version"] == "0.4"
    ngram = meta["language"]["ngram_hash"]
    assert ngram == {
        "multipliers": _REAL_MULTIPLIERS,
        "head_primes": ngram_head_vocab_sizes(_REAL["ngram_vocab_size_base"], 16, 0),
        "heads_per_ngram": 8,
        "eos_token_id": 248044,
        "history_len": 2,
        "initial_history": [248044, 248044],
    }
    assert ngram["head_primes"][:2] == [10000019, 10000079]


def test_ngram_hash_constants_reproduce_graph_ids():
    """The metadata constants, applied with exact integers as the runtime does, give the
    graph's ids -- including token ids up to 2**28 - 1, where the products pass 2**64."""
    emb = _real_embedding()
    c = emb.hash_constants()
    eos, h, m = c["eos_token_id"], c["heads_per_ngram"], c["multipliers"]
    top = (1 << 28) - 1
    tokens = [top, top - 1, eos, top, 5, eos, eos, 248319, 0, top]
    history = c["initial_history"] + tokens
    want = []
    for p in range(c["history_len"], len(history)):
        t0, t1, t2 = history[p], history[p - 1], history[p - 2]
        t2 = eos if t1 == eos else t2
        bigram = (t0 * m[0]) ^ (t1 * m[1])
        trigram = bigram ^ (t2 * m[2])
        want.append(
            [bigram % q for q in c["head_primes"][:h]] + [trigram % q for q in c["head_primes"][h:]]
        )
    assert max(t * m[0] for t in tokens) >= 1 << 64
    got = emb.hash_ids(torch.tensor([history], dtype=torch.int32))
    assert got[0].tolist() == want


# ---------------------------------------------------------------------------
# KV states and their dynamic dims
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_context", [256, 8192])
def test_kv_state_shapes(max_context):
    """One (key, value) state pair per attention layer, each with its own sequence Dim from the
    runtime's starting capacity (256) to the context, and no other growing state."""
    config = tiny_qwen4_config(layer_types=["linear_attention", "full_attention"] * 2)
    model = Qwen4ForCausalLM(config, model_device="meta")
    trace_len = min(model.trace_kv_cache_seq_len, max_context)
    spec = TraceSpec(max_context_length=max_context, cache_seq_len=trace_len)
    refs = model.build_reference_inputs(config, torch.float32, spec)[MAIN_GRAPH_NAME]
    shapes = model.build_dynamic_shapes(config, spec)[MAIN_GRAPH_NAME]
    model.validate_export_contract({MAIN_GRAPH_NAME: refs}, {MAIN_GRAPH_NAME: shapes})
    assert model.trace_kv_cache_seq_len == RUNTIME_KV_CACHE_INITIAL_CAPACITY == 256
    assert len(refs["kv_states"]) == 4
    assert all(t.shape == (1, 1, 2, trace_len, 32) for t in refs["kv_states"])
    assert list(refs).index("kv_states") == 3  # after input_ids, position_ids, ngram_ids
    if spec.caches_are_static:
        assert shapes["kv_states"] == (None,) * 4
    else:
        dims = [kv_shape[3] for kv_shape in shapes["kv_states"]]
        assert [(d.min, d.max) for d in dims] == [(256, max_context)] * 4
        assert len({d.__name__ for d in dims}) == 4
    for name in ("conv_states", "recurrent_states", "ple_conv_states"):
        assert shapes[name] is None
    names = model.export_state_names()[MAIN_GRAPH_NAME]
    assert names[:4] == tuple(f"{kind}{i}" for i in range(2) for kind in ("keyCache", "valueCache"))
    assert names[0] == f"{KEY_CACHE_NAME}0"


def _as_list(state) -> list[torch.Tensor]:
    """A state as its tensors: the KV tuple's members, or the one tensor."""
    return list(state) if isinstance(state, tuple) else [state]


def _clone_states(states: dict) -> dict:
    """Copies of the states; the KV pairs are a tuple of tensors."""
    return {
        k: tuple(t.clone() for t in v) if isinstance(v, tuple) else v.clone()
        for k, v in states.items()
    }


def test_traces_with_dynamic_caches():
    """``torch.export`` with the export's dynamic dims, then the program at other offsets and
    lengths (decode, prefill, unaligned) and other capacities than the traced one, against
    eager, states included."""
    model = random_tiny_qwen4()
    config = model.config
    spec = TraceSpec(max_context_length=512, cache_seq_len=64)
    refs = model.build_reference_inputs(config, torch.float32, spec)[MAIN_GRAPH_NAME]
    shapes = model.build_dynamic_shapes(config, spec)[MAIN_GRAPH_NAME]
    with torch.no_grad():
        program = torch.export.export(model, args=(), kwargs=refs, dynamic_shapes=shapes)

    # Unchecked: tracing the attention's RoPE on a `narrow`ed `position_ids` guards on a
    # nonzero offset (as for every model here; the converter drops guards), and the
    # first call below is at offset 0.
    traced = program.module(check_guards=False)
    n_heads = (config.ngram_size - 1) * config.heads_per_ngram
    g = torch.Generator().manual_seed(5)
    # The KV pairs at a capacity other than the traced one; the first pair is not a multiple of 4.
    eager_states = model.build_reference_inputs(
        config, torch.float32, TraceSpec(max_context_length=512, cache_seq_len=129)
    )[MAIN_GRAPH_NAME]
    eager_states = {k: v for k, v in eager_states.items() if k.endswith("states")}
    traced_states = _clone_states(eager_states)
    offset = 0
    for length in (21, 1, 1, 9, 1, 33, 1, 7):
        inputs = {
            "input_ids": torch.randint(8, 200, (1, length), generator=g, dtype=torch.int32),
            "position_ids": torch.arange(offset + length, dtype=torch.int32)[None],
            "ngram_ids": torch.randint(
                0, 4000, (1, length, n_heads), generator=g, dtype=torch.int32
            ),
        }
        with torch.no_grad():
            want = model(**inputs, **eager_states)
            got = traced(**inputs, **traced_states)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
        for name in eager_states:
            for a, b in zip(
                _as_list(traced_states[name]), _as_list(eager_states[name]), strict=True
            ):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        offset += length
    assert offset == 74


# --- The per-call prefill limit in the metadata ------------------------------------------------


@pytest.mark.parametrize("context", [None, 1_048_576], ids=["real", "long-context"])
def test_language_metadata_sets_the_prefill_chunk(context):
    """Every Qwen4 bundle sets the default chunk size and the single-pass threshold to 512
    tokens, beside ``ngram_hash``, and nothing else. A 1M-context config gets the same values."""
    _register_novel_configs()
    overrides = {} if context is None else {"max_position_embeddings": context}
    config = AutoConfig.for_model("qwen4_moe", text_config=_real_text_config(**overrides).to_dict())
    metadata = qwen4_language_metadata("unused", config)
    assert PREFILL_CHUNK_TOKENS == 512
    assert list(metadata) == [
        PREFILL_CHUNK_SIZE_METADATA_KEY,
        PREFILL_CHUNK_THRESHOLD_METADATA_KEY,
        "ngram_hash",
    ]
    assert metadata[PREFILL_CHUNK_SIZE_METADATA_KEY] == 512
    assert metadata[PREFILL_CHUNK_THRESHOLD_METADATA_KEY] == 512


def test_default_4bit_preset_prepares_the_tiny_model():
    """The macOS default preset (a raw checkpoint's export) quantizes a Qwen4: its norms, the
    grouped norm included, are excluded, so the quantizer prepares the model."""
    from coreai_opt.quantization import Quantizer, QuantizerConfig

    from coreai_models.export.presets import get_preset

    model = random_tiny_qwen4()
    spec = TraceSpec(max_context_length=64, cache_seq_len=32)
    refs = model.build_reference_inputs(model.config, torch.float32, spec)[MAIN_GRAPH_NAME]
    args = model.reference_inputs_as_args(refs)
    config = QuantizerConfig.from_dict(
        {"quantization_config": get_preset("4bit")["torch_quantization_config"]}
    )
    prepared = Quantizer(model, config).prepare(example_inputs=args, dynamic_shapes=None)
    assert prepared is not None


_SWIFT_RESOURCES = Path(__file__).resolve().parents[5] / "swift/Tests/LanguageModelsTests/Resources"


def test_language_metadata_matches_the_swift_golden():
    """The language block a Qwen4 export adds is the golden file the Swift tests decode
    (``NgramHashMetadataTests``); change both together."""
    _register_novel_configs()
    config = AutoConfig.for_model("qwen4_moe", text_config=_real_text_config().to_dict())
    golden = json.loads((_SWIFT_RESOURCES / "qwen4_language_metadata.json").read_text())
    assert json.loads(json.dumps(qwen4_language_metadata("unused", config))) == golden


def test_ngram_ids_match_the_swift_golden():
    """``hash_ids`` gives the ids of the golden file the Swift hasher tests read
    (``NgramHasherTests``); change both together."""
    golden = json.loads((_SWIFT_RESOURCES / "qwen4_ngram_golden.json").read_text())
    emb = _real_embedding()
    assert emb.hash_constants() == golden["constants"]["real"]
    for case in golden["cases"]:
        constants = golden["constants"][case["config"]]
        emb.multipliers = constants["multipliers"]
        emb.head_vocab_sizes = constants["head_primes"]
        assert emb.hash_constants() == constants, case["config"]
        history = torch.tensor([constants["initial_history"] + case["tokens"]], dtype=torch.int32)
        assert emb.hash_ids(history)[0].tolist() == case["ids"], (case["config"], case["case"])
