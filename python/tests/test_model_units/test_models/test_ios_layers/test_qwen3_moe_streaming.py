# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the streaming Qwen3-MoE iOS model: block math, expert sidecar, routing, export."""

import asyncio
import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from transformers import Qwen3MoeConfig  # noqa: E402
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM  # noqa: E402

from coreai_models.models.ios.qwen3_moe import (  # noqa: E402
    SIDECAR_CONFIG_FILE,
    ComputeTarget,
    ExpertFormat,
    ExpertSidecar,
    Qwen3MoeStreamingForCausalLMForiOS,
    expert_input_names,
    moe_layer_indices,
    sidecar_from_model,
)
from coreai_models.primitives.ios.cache import causal_mask  # noqa: E402
from coreai_models.primitives.ios.moe import dequantize_affine_groups, unpack_nibbles  # noqa: E402
from coreai_models.primitives.ios.quantization import PalettizedConv1x1  # noqa: E402
from coreai_models.primitives.moe_routing import RouterConfig, route  # noqa: E402

CTX = 32


def tiny_config(sparse_step: int = 1, tied: bool = False, layers: int = 3) -> Qwen3MoeConfig:
    return Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=sparse_step,
        norm_topk_prob=True,
        tie_word_embeddings=tied,
        max_position_embeddings=CTX,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
    )


def hf_model(config: Qwen3MoeConfig, seed: int = 0) -> Qwen3MoeForCausalLM:
    torch.manual_seed(seed)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.normal_(0, 0.1)
    return model


def streaming_model(hf: Qwen3MoeForCausalLM, tmp_path, dtype=torch.float32):
    """The streaming model over ``hf``'s weights, its sidecar, and ``hf`` with the sidecar's
    dequantized experts (so both sides compute over the same weights)."""
    config = hf.config
    model = Qwen3MoeStreamingForCausalLMForiOS(
        config, model_device="cpu", disable_embedding_quantization=True
    )
    state_dict = {k: v.clone() for k, v in hf.state_dict().items()}
    model._mutate_state_dict(state_dict)
    state_dict["load_embeddings.embedding_table"] = state_dict[
        "load_embeddings.embedding_table"
    ].float()
    model.load_state_dict(state_dict, strict=True)
    model = model.to(dtype).eval()
    sidecar_from_model(model, tmp_path)
    sidecar = ExpertSidecar(tmp_path)
    model.attach_experts(sidecar)
    for layer in model.moe_layers:
        ex = sidecar.expert_inputs(layer, list(range(config.num_experts)), ExpertFormat.INT4_AFFINE)
        w = [dequantize_affine_groups(ex[i], ex[3 + i], ex[6 + i], torch.float32) for i in range(3)]
        mlp = hf.model.layers[layer].mlp
        with torch.no_grad():
            mlp.experts.gate_up_proj.copy_(torch.cat([w[0], w[1]], dim=1))
            mlp.experts.down_proj.copy_(w[2])
            mlp.gate.weight.copy_(sidecar.router(layer))
    return model, sidecar


def decode(model, tokens: list[int], dtype=torch.float32) -> torch.Tensor:
    """Logits of every position, one token per call."""
    config = model.config
    shape = (config.num_hidden_layers, 1, config.num_key_value_heads * config.head_dim, 1, CTX)
    key_cache, value_cache = torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)
    rows = []
    with torch.no_grad():
        for position, token in enumerate(tokens):
            logits = model(
                torch.tensor([[token]], dtype=torch.int32),
                torch.tensor([[position]]).to(torch.uint16),
                torch.tensor([position], dtype=torch.int32),
                causal_mask(CTX, 1, position, dtype=dtype),
                key_cache,
                value_cache,
            )
            rows.append(logits.reshape(-1))
    return torch.stack(rows)


TOKENS = [3, 17, 99, 5, 250, 42, 7]


class TestCodesMatmul:
    """``INT4_AFFINE_CENTERED``: centered expert codes multiplied without dequantizing them."""

    def test_sidecar_writes_centered_codes(self, tmp_path):
        _, sidecar = streaming_model(hf_model(tiny_config()), tmp_path)
        plain = sidecar.expert_inputs(0, [3, 1], ExpertFormat.INT4_AFFINE)
        centered = sidecar.expert_inputs(0, [3, 1], ExpertFormat.INT4_AFFINE_CENTERED)
        for i in range(3):
            assert centered[i].dtype == torch.int8
            assert int(centered[i].min()) >= -8 and int(centered[i].max()) <= 7
            assert torch.equal(centered[i].to(torch.int16) + 8, plain[i].to(torch.int16))
        for a, b in zip(plain[3:], centered[3:], strict=True):
            assert torch.equal(a, b)

    def test_format_keeps_the_function(self, tmp_path):
        model, _ = streaming_model(hf_model(tiny_config()), tmp_path)
        before = decode(model, TOKENS)
        model.set_expert_format(ExpertFormat.INT4_AFFINE_CENTERED)
        torch.testing.assert_close(decode(model, TOKENS), before, atol=1e-5, rtol=1e-5)

    def test_manifest_names_the_expert_format(self, tmp_path):
        from coreai_models.export.ios_streaming_moe import PROGRAMS_FILE, save_streaming_programs

        config = tiny_config(sparse_step=1, layers=2)
        model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="cpu").half().eval()
        model.set_expert_format(ExpertFormat.INT4_AFFINE_CENTERED)
        asyncio.run(save_streaming_programs(model, CTX, tmp_path))
        manifest = json.loads((tmp_path / PROGRAMS_FILE).read_text())
        assert manifest["expert_format"] == "int4_affine_centered"


class TestStreamingModel:
    @pytest.mark.parametrize("sparse_step,tied", [(1, False), (2, True)])
    def test_matches_hf(self, tmp_path, sparse_step, tied):
        config = tiny_config(sparse_step=sparse_step, tied=tied)
        hf = hf_model(config)
        model, _ = streaming_model(hf, tmp_path)
        expected = hf(torch.tensor([TOKENS])).logits[0]
        torch.testing.assert_close(decode(model, TOKENS), expected, atol=2e-4, rtol=1e-4)

    def test_refuses_a_sliding_window(self):
        config = tiny_config()
        config.sliding_window = CTX // 2
        with pytest.raises(ValueError, match="sliding_window"):
            Qwen3MoeStreamingForCausalLMForiOS(config, model_device="meta")
        config.sliding_window = CTX
        Qwen3MoeStreamingForCausalLMForiOS(config, model_device="meta")

    def test_layer_kinds(self, tmp_path):
        config = tiny_config(sparse_step=2, layers=4)
        assert moe_layer_indices(config) == [1, 3]
        model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="meta")
        kinds = [block.prev_kind for block in model.blocks]
        assert kinds == ["none", "dense", "moe", "dense", "moe"]
        assert model.blocks[-1].is_head

    def test_float16_reference_tracks_float32(self, tmp_path):
        config = tiny_config()
        hf = hf_model(config)
        model, sidecar = streaming_model(hf, tmp_path)
        ref32 = decode(model, TOKENS)
        model16 = model.half()
        model16.attach_experts(sidecar)
        ref16 = decode(model16, TOKENS, dtype=torch.float16).float()
        assert torch.equal(ref16.argmax(-1), ref32.argmax(-1))
        torch.testing.assert_close(ref16, ref32, atol=5e-2, rtol=5e-2)

    @pytest.mark.parametrize(("nbits", "max_error"), [(4, 0.15), (8, 0.01)])
    def test_palettized_forward_uses_lut_weights(self, tmp_path, nbits, max_error):
        config = tiny_config()
        hf = hf_model(config)
        model, _ = streaming_model(hf, tmp_path)
        q_proj = model.blocks[0].self_attn.q_proj.weight.detach().clone()
        model.palettize_dense(nbits)
        palettized = model.blocks[0].self_attn.q_proj
        assert isinstance(palettized, PalettizedConv1x1)
        assert palettized.lut.shape[-2] == 1 << nbits
        assert ((palettized.weight().float() - q_proj).norm() / q_proj.norm()) < max_error
        assert torch.isfinite(decode(model, TOKENS[:3])).all()


class TestSidecar:
    def test_round_trip(self, tmp_path):
        config = tiny_config(sparse_step=2, layers=4)
        hf = hf_model(config)
        model, sidecar = streaming_model(hf, tmp_path)
        meta = json.loads((tmp_path / SIDECAR_CONFIG_FILE).read_text())
        assert meta["num_layers"] == 2 and meta["moe_layers"] == [1, 3]
        assert meta["quant"] == "int4g64_affine" and meta["group"] == 64
        assert meta["hidden"] == 64 and meta["expert_intermediate"] == 64
        from safetensors import safe_open

        with safe_open(tmp_path / "experts.safetensors", framework="pt") as f:
            names = set(f.keys())
            assert f.get_slice("layers.1.gate_q").get_shape() == [8, 64, 32]
            assert f.get_slice("layers.1.down_s").get_shape() == [8, 64, 1]
        expected = {
            f"layers.{i}.{p}_{k}" for i in (0, 1) for p in ("gate", "up", "down") for k in "qsb"
        }
        assert names == expected | {"layers.0.router", "layers.1.router"}
        # Model layer 3's experts are sidecar layer 1; values dequantize close to the originals.
        source = model.routed_experts[3]
        ex = sidecar.expert_inputs(3, [6, 2], ExpertFormat.INT4_AFFINE)
        assert [t.dtype for t in ex] == [torch.int8] * 3 + [torch.float16] * 6
        gate = dequantize_affine_groups(ex[0], ex[3], ex[6], torch.float32)
        assert (gate - source["gate"][[6, 2]].float()).abs().max() < 0.05
        f16 = sidecar.expert_inputs(3, [6, 2], ExpertFormat.FLOAT16)
        assert torch.equal(f16[0], dequantize_affine_groups(ex[0], ex[3], ex[6], torch.float16))
        torch.testing.assert_close(sidecar.router(3), source["router"].float())

    def test_missing_moe_layers_maps_sidecar_layers_to_model_layers(self, tmp_path):
        """As the Swift reader: without ``moe_layers``, sidecar layer ``L`` is model layer ``L``."""
        _, sidecar = streaming_model(hf_model(tiny_config()), tmp_path)
        want = sidecar.expert_inputs(1, [4, 0], ExpertFormat.INT4_AFFINE)
        path = tmp_path / SIDECAR_CONFIG_FILE
        meta = json.loads(path.read_text())
        assert meta.pop("moe_layers") == [0, 1, 2]
        path.write_text(json.dumps(meta))
        reread = ExpertSidecar(tmp_path)
        assert reread.config.moe_layers == (0, 1, 2)
        for a, b in zip(
            reread.expert_inputs(1, [4, 0], ExpertFormat.INT4_AFFINE), want, strict=True
        ):
            assert torch.equal(a, b)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"quant": "int4g64"}, "only affine"),
            ({"int4_encoding": "offset8"}, "int4_encoding"),
            ({"int4_encoding": "twos_complement"}, "int4_encoding"),
            ({"scoring": "sigmoid"}, "scoring"),
            ({"route_scale": 2.5}, "route_scale"),
            ({"selection_bias": "bias"}, "selection_bias"),
            ({"routers": "routers.safetensors"}, "routers"),
            ({"moe_layers": [0, 2]}, "moe_layers"),
            ({"moe_layers": [2, 1, 0]}, "moe_layers"),
        ],
    )
    def test_refuses_what_it_does_not_implement(self, tmp_path, change, message):
        """Settings the Swift reader honors but this reader would ignore raise instead of
        decoding other weights or routing than the runtime."""
        streaming_model(hf_model(tiny_config()), tmp_path)
        path = tmp_path / SIDECAR_CONFIG_FILE
        meta = json.loads(path.read_text())
        meta.update(change)
        path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match=message):
            ExpertSidecar(tmp_path)

    @pytest.mark.parametrize(
        "change",
        [
            {"int4_encoding": "unsigned", "scoring": "softmax", "route_scale": 1.0},
            # null reads as absent, as in the Swift reader; no tensors: experts.safetensors.
            {"int4_encoding": None, "scoring": None, "route_scale": None, "tensors": None},
        ],
    )
    def test_accepts_the_defaults_spelled_out(self, tmp_path, change):
        _, sidecar = streaming_model(hf_model(tiny_config()), tmp_path)
        want = sidecar.expert_inputs(2, [1, 7], ExpertFormat.INT4_AFFINE)
        path = tmp_path / SIDECAR_CONFIG_FILE
        meta = json.loads(path.read_text())
        meta.update(change)
        path.write_text(json.dumps(meta))
        got = ExpertSidecar(tmp_path).expert_inputs(2, [1, 7], ExpertFormat.INT4_AFFINE)
        for a, b in zip(got, want, strict=True):
            assert torch.equal(a, b)


class TestRouting:
    def test_sidecar_routing_matches_route_and_hf(self, tmp_path):
        config = tiny_config()
        hf = hf_model(config)
        _, sidecar = streaming_model(hf, tmp_path)
        rc = RouterConfig(num_experts=8, top_k=2, scoring="softmax", normalize_top_k=True)
        torch.manual_seed(3)
        for _ in range(20):
            x = torch.randn(1, 1, 1, 64)
            ids, weights = sidecar.routing(1, x, rc)
            expected = route(x.reshape(1, -1) @ sidecar.router(1).T, rc)
            assert ids == expected.indices[0].tolist()
            torch.testing.assert_close(weights, expected.weights)
            _, hf_weights, hf_ids = hf.model.layers[1].mlp.gate(x.reshape(1, -1))
            assert sorted(ids) == sorted(hf_ids[0].tolist())
            order = [hf_ids[0].tolist().index(i) for i in ids]
            torch.testing.assert_close(
                weights[0], hf_weights[0][order].float(), atol=1e-6, rtol=1e-5
            )

    def test_record_reports_selection_gap(self, tmp_path):
        config = tiny_config()
        hf = hf_model(config)
        _, sidecar = streaming_model(hf, tmp_path)
        rc = RouterConfig(num_experts=8, top_k=2)
        sidecar.record = []
        x = torch.randn(1, 64)
        sidecar.routing(0, x, rc)
        layer, ids, gap = sidecar.record[0]
        logits = (x @ sidecar.router(0).T)[0].sort(descending=True).values
        assert layer == 0 and len(ids) == 2
        assert gap == pytest.approx(float(logits[1] - logits[2]))


class TestExport:
    @pytest.mark.parametrize("expert_format", list(ExpertFormat))
    def test_function_signatures(self, tmp_path, expert_format):
        from coreai.authoring import AIModelAsset

        from coreai_models.export.ios_streaming_moe import export_streaming_moe

        config = tiny_config(sparse_step=2, layers=4)
        model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="cpu").half().eval()
        model.set_expert_format(expert_format)
        program = asyncio.run(export_streaming_moe(model, CTX))
        program.save_asset(tmp_path / "m.aimodel")
        summary = AIModelAsset.load(tmp_path / "m.aimodel").summary(include_statistics=False)
        names = summary.function_names
        assert sorted(names) == sorted(
            ["load_embeddings", "gather_embeddings_1", "moe_head"]
            + [f"moe_block_{i}" for i in range(4)]
        )
        attention = ["position_ids", "in_step", "causal_mask"]
        experts = [*expert_input_names(expert_format), "route_weights"]
        inputs = {n: [k for k, _ in summary.function_inputs(n)] for n in names}
        assert inputs["moe_block_0"] == ["hidden", *attention]
        assert inputs["moe_block_1"] == ["hidden", "expert_in", *attention]  # after dense layer 0
        assert inputs["moe_block_2"] == ["hidden", "expert_in", *experts, *attention]
        assert inputs["moe_head"] == ["hidden", "expert_in", *experts]  # untied lm_head
        assert [k for k, _ in summary.function_states("moe_block_3")] == [
            "key_cache",
            "value_cache",
        ]
        assert [k for k, _ in summary.function_outputs("moe_block_3")] == [
            "hidden_out",
            "expert_in_out",
        ]


def test_greedy_matches_reference_on_runtime(tmp_path):
    """One short greedy decode through Core AI (GPU) against the eager reference."""
    import sys
    from pathlib import Path

    rt = pytest.importorskip("coreai.runtime")
    if not rt.SpecializationOptions.is_supported():
        pytest.skip("the Core AI runtime cannot run programs here")
    from coreai.authoring import AIModelAsset

    from coreai_models.export.ios_streaming_moe import export_streaming_moe

    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "models" / "qwen3_moe"))
    import ios_streaming_decode as decode_script

    config = tiny_config(sparse_step=1, layers=3)
    hf = hf_model(config, seed=2)
    model, sidecar = streaming_model(hf, tmp_path, dtype=torch.float16)
    program = asyncio.run(export_streaming_moe(model, CTX))
    program.save_asset(tmp_path / "m.aimodel")
    ref_tokens, ref_logits = decode_script.greedy_reference(model, TOKENS[:4], 8, CTX)
    assert np.isfinite(np.stack(ref_logits)).all()

    async def run():
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(
            rt.ComputeUnitKind.gpu()
        )
        async with AIModelAsset.load(tmp_path / "m.aimodel").executable(options) as aimodel:
            decoder = decode_script.CoreAIStreamingDecoder(
                aimodel, sidecar, config, CTX, ExpertFormat.INT4_AFFINE
            )
            tokens, _, _ = await decode_script.greedy_coreai(decoder, TOKENS[:4], 8)
            return tokens

    assert asyncio.run(run()) == ref_tokens


def test_registry_points_ios_export_at_the_script():
    from pathlib import Path

    from coreai_models.models.registry import get_model_entry

    entry = get_model_entry("qwen3_moe")
    assert entry.ios_class is Qwen3MoeStreamingForCausalLMForiOS
    assert entry.ios_export_script == "models/qwen3_moe/export_ios.py"
    assert (Path(__file__).resolve().parents[5] / entry.ios_export_script).is_file()


def test_programs_split_within_the_io_budget(tmp_path):
    from coreai_models.export.ios_streaming_moe import (
        PROGRAMS_FILE,
        plan_programs,
        save_streaming_programs,
    )

    config = tiny_config(sparse_step=1, layers=4)
    model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="cpu").half().eval()
    # block 0: 4 inputs + 2 states + 2 outputs; MoE blocks: 15 + 2 + 2; head: 12 + 1.
    assert [len(p) for p in plan_programs(model, CTX)] == [5]
    plan = plan_programs(model, CTX, io_budget=40)
    assert plan == [["moe_block_0", "moe_block_1"], ["moe_block_2", "moe_block_3"], ["moe_head"]]
    paths = asyncio.run(save_streaming_programs(model, CTX, tmp_path, io_budget=40))
    assert [p.name for p in paths] == ["model_0.aimodel", "model_1.aimodel", "model_2.aimodel"]
    listing = json.loads((tmp_path / PROGRAMS_FILE).read_text())["programs"]
    assert sorted(listing[0]["functions"]) == [
        "gather_embeddings_1",
        "load_embeddings",
        "moe_block_0",
        "moe_block_1",
    ]
    assert listing[2]["functions"] == ["moe_head"]
    functions = json.loads((tmp_path / "functions.json").read_text())
    assert "states" in functions["moe_block_3"] and "logits" in functions["moe_head"]["outputs"]


def test_indexed_sidecar_reads_strided_records(tmp_path):
    """A sidecar that points into an existing file whose records interleave an expert's parts."""
    from coreai_models.models.ios.qwen3_moe import (
        ROUTERS_FILE,
        SidecarConfig,
        TensorRef,
        write_indexed_sidecar,
    )

    torch.manual_seed(0)
    layers, experts, d, f, g = 2, 4, 128, 64, 64
    parts = {
        "gate_q": ((f, d // 2), np.uint8),
        "gate_s": ((f, d // g), np.float16),
        "gate_b": ((f, d // g), np.float16),
        "up_q": ((f, d // 2), np.uint8),
        "up_s": ((f, d // g), np.float16),
        "up_b": ((f, d // g), np.float16),
        "down_q": ((d, f // 2), np.uint8),
        "down_s": ((d, f // g), np.float16),
        "down_b": ((d, f // g), np.float16),
    }
    rng = np.random.default_rng(0)
    values = {
        (layer, e, name): (
            rng.integers(0, 256, shape, dtype=np.uint8)
            if dtype == np.uint8
            else rng.standard_normal(shape).astype(dtype)
        )
        for layer in range(layers)
        for e in range(experts)
        for name, (shape, dtype) in parts.items()
    }
    offsets, position = {}, 0
    for name, (shape, dtype) in parts.items():
        offsets[name] = position
        position += int(np.prod(shape)) * np.dtype(dtype).itemsize
    record = position
    with (tmp_path / "checkpoint.bin").open("wb") as fh:
        for layer in range(layers):
            for e in range(experts):
                for name in parts:
                    fh.write(values[(layer, e, name)].tobytes())
    refs = {
        f"layers.{layer}.{name}": TensorRef(
            file="checkpoint.bin",
            offset=(layer * experts) * record + offsets[name],
            expert_stride=record,
            nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize,
            shape=(experts, *shape),
            dtype=np.dtype(dtype).name,
        )
        for layer in range(layers)
        for name, (shape, dtype) in parts.items()
    }
    routers = [torch.randn(experts, d) for _ in range(layers)]
    config = SidecarConfig(
        num_layers=layers,
        num_experts=experts,
        top_k=2,
        norm_topk_prob=True,
        hidden=d,
        expert_intermediate=f,
        group=g,
        moe_layers=(0, 1),
    )
    write_indexed_sidecar(tmp_path, refs, routers, config)
    assert (tmp_path / ROUTERS_FILE).stat().st_size == layers * experts * d * 4
    sidecar = ExpertSidecar(tmp_path)
    torch.testing.assert_close(sidecar.router(1), routers[1])
    got = sidecar.expert_inputs(1, [3, 0], ExpertFormat.INT4_AFFINE)
    want_q = unpack_nibbles(torch.from_numpy(values[(1, 3, "down_q")]))
    assert torch.equal(got[2][0], want_q.to(torch.int8))
    assert torch.equal(got[4][1], torch.from_numpy(values[(1, 0, "up_s")]))
    assert torch.equal(got[6][0], torch.from_numpy(values[(1, 3, "gate_b")]))


def test_rescale_attention_inputs_keeps_the_function(tmp_path):
    config = tiny_config()
    hf = hf_model(config)
    with torch.no_grad():
        for layer in hf.model.layers:
            layer.input_layernorm.weight.mul_(0.003)  # tiny norm weights, as in large checkpoints
    model, _ = streaming_model(hf, tmp_path)
    before = decode(model, TOKENS)
    model.rescale_attention_inputs(target=32.0)
    scales = [block.attention_output_scale for block in model.blocks[:-1]]
    assert all(s < 1.0 for s in scales)
    assert all(float(np.log2(1 / s)).is_integer() for s in scales)
    peak = max(float(block.input_layernorm.weight.abs().max()) for block in model.blocks[:-1])
    assert peak <= 32.0
    torch.testing.assert_close(decode(model, TOKENS), before, atol=1e-5, rtol=1e-5)


class TestGPUTarget:
    """``set_compute_target(GPU)``: batched heads and one-hot RoPE rows, same function."""

    def test_packed_experts_keep_the_function(self, tmp_path):
        model, _ = streaming_model(hf_model(tiny_config()), tmp_path)
        before = decode(model, TOKENS)
        model.set_expert_format(ExpertFormat.INT4_AFFINE_PACKED)
        torch.testing.assert_close(decode(model, TOKENS), before, atol=1e-5, rtol=1e-5)

    def test_keeps_the_function(self, tmp_path):
        model, _ = streaming_model(hf_model(tiny_config()), tmp_path)
        before = decode(model, TOKENS)
        model.set_compute_target(ComputeTarget.GPU)
        assert model.compute_target is ComputeTarget.GPU
        assert all(b.rope_from_mask for b in model.blocks[:-1])
        torch.testing.assert_close(decode(model, TOKENS), before, atol=1e-5, rtol=1e-5)
        model.set_compute_target(ComputeTarget.NEURAL_ENGINE)
        assert not any(b.rope_from_mask for b in model.blocks[:-1])
        torch.testing.assert_close(decode(model, TOKENS), before, atol=0, rtol=0)

    @pytest.mark.parametrize("target", list(ComputeTarget))
    def test_keeps_the_model_dtype(self, tmp_path, target):
        # A float32 attention scale in a float16 program adds casts that move it off the
        # Neural Engine.
        model, _ = streaming_model(hf_model(tiny_config()), tmp_path, dtype=torch.float16)
        model.set_compute_target(target)
        for block in model.blocks[:-1]:
            assert block.self_attn.sdpa._scale_factor.dtype == torch.float16

    def test_rope_rows_are_the_gathered_rows(self, tmp_path):
        model, _ = streaming_model(hf_model(tiny_config()), tmp_path, dtype=torch.float16)
        block = model.blocks[1]
        for position in (0, 7, CTX - 1):
            block.kv_cache.set_write_position(causal_mask(CTX, 1, position, dtype=torch.float16))
            rows = block._rope_rows(block.kv_cache.write_onehot)
            gathered = block.rope.gather_cos_sin(torch.tensor([[position]], dtype=torch.int32))
            for row, want in zip(rows, gathered, strict=True):
                assert row.shape == want.shape
                assert torch.equal(row, want)

    def test_export_keeps_the_kv_cache_plain_in_one_program(self, tmp_path, monkeypatch):
        from coreai.authoring import AIProgram

        from coreai_models.export.ios_streaming_moe import PROGRAMS_FILE, save_streaming_programs

        constrained: dict[str, set[str]] = {}
        original = AIProgram.set_hardware_constraints

        def record(program, function, constraints):
            constrained.setdefault(function, set()).update(constraints)
            return original(program, function, constraints)

        monkeypatch.setattr(AIProgram, "set_hardware_constraints", record)
        config = tiny_config(sparse_step=1, layers=4)
        model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="cpu").half().eval()

        model.set_compute_target(ComputeTarget.GPU)
        paths = asyncio.run(save_streaming_programs(model, CTX, tmp_path / "gpu", io_budget=None))
        assert [p.name for p in paths] == ["model.aimodel"]
        listing = json.loads((tmp_path / "gpu" / PROGRAMS_FILE).read_text())["programs"]
        assert len(listing[0]["functions"]) == 7
        assert "key_cache" not in constrained.get("moe_block_1", set())
        assert "embedding_table" in constrained["load_embeddings"]

        constrained.clear()
        model.set_compute_target(ComputeTarget.NEURAL_ENGINE)
        asyncio.run(save_streaming_programs(model, CTX, tmp_path / "ne", io_budget=40))
        assert {"key_cache", "value_cache"} <= constrained["moe_block_1"]


def test_gpu_target_greedy_matches_reference_on_runtime(tmp_path):
    """The GPU build decodes the same greedy tokens as the eager reference on the GPU."""
    import sys
    from pathlib import Path

    rt = pytest.importorskip("coreai.runtime")
    if not rt.SpecializationOptions.is_supported():
        pytest.skip("the Core AI runtime cannot run programs here")
    from coreai.authoring import AIModelAsset

    from coreai_models.export.ios_streaming_moe import export_streaming_moe

    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "models" / "qwen3_moe"))
    import ios_streaming_decode as decode_script

    config = tiny_config(sparse_step=1, layers=3)
    hf = hf_model(config, seed=2)
    model, sidecar = streaming_model(hf, tmp_path, dtype=torch.float16)
    ref_tokens, _ = decode_script.greedy_reference(model, TOKENS[:4], 8, CTX)
    model.set_compute_target(ComputeTarget.GPU)
    model.set_expert_format(ExpertFormat.INT4_AFFINE_PACKED)
    program = asyncio.run(export_streaming_moe(model, CTX))
    program.save_asset(tmp_path / "m.aimodel")

    async def run():
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(
            rt.ComputeUnitKind.gpu()
        )
        async with AIModelAsset.load(tmp_path / "m.aimodel").executable(options) as aimodel:
            decoder = decode_script.CoreAIStreamingDecoder(
                aimodel, sidecar, config, CTX, ExpertFormat.INT4_AFFINE_PACKED
            )
            tokens, _, _ = await decode_script.greedy_coreai(decoder, TOKENS[:4], 8)
            return tokens

    assert asyncio.run(run()) == ref_tokens


def _script(name: str):
    """Import one of the ``models/qwen3_moe`` scripts."""
    import importlib
    import sys
    from pathlib import Path

    directory = str(Path(__file__).resolve().parents[5] / "models" / "qwen3_moe")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module(name)


class TestScripts:
    def test_decode_reads_the_expert_format_from_the_manifest(self, tmp_path):
        pytest.importorskip("coreai.runtime")
        decode_script = _script("ios_streaming_decode")
        from coreai_models.export.ios_streaming_moe import PROGRAMS_FILE

        manifest = tmp_path / PROGRAMS_FILE
        manifest.write_text(json.dumps({"programs": [], "expert_format": "int4_affine_centered"}))
        assert decode_script.export_expert_format(tmp_path) is ExpertFormat.INT4_AFFINE_CENTERED
        manifest.write_text(json.dumps({"programs": []}))
        with pytest.raises(ValueError, match="expert_format"):
            decode_script.export_expert_format(tmp_path)
        # The blocks take only the exported format, so there is no flag to override it.
        args = ["--model", "m", "--export-dir", str(tmp_path), "--prompt-ids", "1"]
        with pytest.raises(SystemExit):
            decode_script.parse_args([*args, "--expert-format", "int4_affine"])

    def test_export_without_tokenizer_files_saves_none(self, tmp_path):
        export_script = _script("export_ios")
        (tmp_path / "config.json").write_text("{}")
        assert export_script.load_tokenizer(str(tmp_path)) is None

    def test_export_raises_on_a_broken_tokenizer(self, tmp_path):
        export_script = _script("export_ios")
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "tokenizer_config.json").write_text("{ not json")
        # A ValueError, which the export used to turn into a warning and a bundle with no
        # tokenizer.
        with pytest.raises(json.JSONDecodeError):
            export_script.load_tokenizer(str(tmp_path))

    def test_export_loads_the_tokenizer_before_any_export_work(self, tmp_path, monkeypatch):
        export_script = _script("export_ios")
        calls = []

        def failing_tokenizer(model_id):
            calls.append("tokenizer")
            raise OSError("network down")

        def from_hf(*args, **kwargs):
            calls.append("from_hf")
            raise AssertionError("the export started")

        monkeypatch.setattr(export_script, "load_tokenizer", failing_tokenizer)
        monkeypatch.setattr(
            export_script.Qwen3MoeStreamingForCausalLMForiOS, "from_hf", staticmethod(from_hf)
        )
        args = export_script.parse_args(["--model", "m", "--output-dir", str(tmp_path / "out")])
        with pytest.raises(OSError, match="network down"):
            asyncio.run(export_script.export(args))
        assert calls == ["tokenizer"]
        assert not (tmp_path / "out").exists()


def test_export_uses_the_dense_ios_hardware_constraints(tmp_path, monkeypatch):
    """The embedding table and KV cache constraints come from
    ``BaseForCausalLMForiOS.export_hardware_constraints``, so a runner shares one allocation of
    each with the dense iOS export."""
    from coreai.authoring import AIProgram
    from coreai.authoring.types import AllocationType, HardwareConstraints

    from coreai_models._constants import (
        EMBEDDING_TABLE_INPUT_NAME,
        EXTEND_FUNCTION_NAME,
        GATHER_EMBEDDINGS_FUNCTION_NAME,
        KEY_CACHE_INPUT_NAME,
        KEY_CACHE_OUTPUT_NAME,
        LOAD_EMBEDDINGS_FUNCTION_NAME,
        VALUE_CACHE_INPUT_NAME,
        VALUE_CACHE_OUTPUT_NAME,
    )
    from coreai_models.export.ios_streaming_moe import export_streaming_moe
    from coreai_models.models.base import BaseForCausalLMForiOS

    # A layout no copy of the dense constants would produce.
    table = HardwareConstraints(AllocationType.IOSurface, interleave=[4, 1, 1], alignments=[1] * 4)
    cache = HardwareConstraints(
        AllocationType.IOSurface, interleave=[1, 1, 4, 1, 1], alignments=[1, 1, 1, 1, 4 * CTX, 1]
    )

    def dense(cls, max_context_length):
        assert max_context_length == CTX
        return {
            GATHER_EMBEDDINGS_FUNCTION_NAME: {EMBEDDING_TABLE_INPUT_NAME: table},
            EXTEND_FUNCTION_NAME: {KEY_CACHE_INPUT_NAME: cache},
        }

    monkeypatch.setattr(BaseForCausalLMForiOS, "export_hardware_constraints", classmethod(dense))
    constrained: dict[str, dict] = {}
    monkeypatch.setattr(
        AIProgram,
        "set_hardware_constraints",
        lambda program, function, constraints: constrained.setdefault(function, {}).update(
            constraints
        ),
    )
    config = tiny_config(sparse_step=1, layers=2)
    model = Qwen3MoeStreamingForCausalLMForiOS(config, model_device="cpu").half().eval()
    asyncio.run(export_streaming_moe(model, CTX))
    for name in (LOAD_EMBEDDINGS_FUNCTION_NAME, GATHER_EMBEDDINGS_FUNCTION_NAME, "moe_head"):
        assert constrained.get(name, {}).get(EMBEDDING_TABLE_INPUT_NAME, table) is table
    assert constrained[LOAD_EMBEDDINGS_FUNCTION_NAME][EMBEDDING_TABLE_INPUT_NAME] is table
    for state in (
        KEY_CACHE_INPUT_NAME,
        VALUE_CACHE_INPUT_NAME,
        KEY_CACHE_OUTPUT_NAME,
        VALUE_CACHE_OUTPUT_NAME,
    ):
        assert constrained["moe_block_1"][state] is cache
