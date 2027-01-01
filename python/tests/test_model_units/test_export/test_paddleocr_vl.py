# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import asyncio
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import PaddleOCRVLConfig, PaddleOCRVLForConditionalGeneration

from coreai_models._constants import EXTEND_FUNCTION_NAME
from coreai_models.export.paddleocr_vl import compression
from coreai_models.export.paddleocr_vl.export import export_bundle
from coreai_models.models.base import TraceSpec
from coreai_models.models.ios.paddleocr_vl import PaddleOCRVLForCausalLMForiOS
from coreai_models.models.ios.paddleocr_vl_vision import PaddleOCRVisionEncoderForiOS
from coreai_models.models.macos.paddleocr_vl import PaddleOCRVLDecoderForMacOS
from coreai_models.models.paddleocr_vl import (
    TEXT_PREFIXES,
    VISION_PREFIXES,
    mrope_cos_sin,
    mrope_position_ids,
    to_checkpoint_names,
)
from coreai_models.primitives.ios.cache import KVCacheHandler, causal_mask
from coreai_models.primitives.macos.cache import KVCache
from coreai_models.vlm import export

IMAGE_TOKEN = 120
MROPE = {"rope_type": "default", "rope_theta": 500000.0, "mrope_section": [2, 3, 3]}
READ_IMAGE = Path(__file__).resolve().parents[4] / "models/paddleocr_vl/read_image.py"


@pytest.fixture(scope="module")
def tiny():
    """A random PaddleOCR-VL with the checkpoint's tensor names."""
    config = PaddleOCRVLConfig(
        text_config=dict(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            rope_parameters=MROPE,
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            patch_size=14,
            spatial_merge_size=2,
            image_size=70,
        ),
        image_token_id=IMAGE_TOKEN,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = PaddleOCRVLForConditionalGeneration(config).eval()
    return model, to_checkpoint_names(model.state_dict())


def _text(tensors):
    return {k: v.clone() for k, v in tensors.items() if k.startswith(TEXT_PREFIXES)}


def _image(rows, cols, seed=1):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return torch.rand(3, rows * 14, cols * 14)


def _hf_image_features(model, image):
    _, height, width = image.shape
    rows, cols = height // 14, width // 14
    patches = (image * 2 - 1).reshape(3, rows, 14, cols, 14).permute(1, 3, 0, 2, 4)
    with torch.no_grad():
        out = model.model.get_image_features(
            pixel_values=patches.reshape(rows * cols, 3, 14, 14),
            image_grid_thw=torch.tensor([[1, rows, cols]]),
        )
    features = getattr(out, "pooler_output", out)
    return torch.cat(list(features)) if isinstance(features, list | tuple) else features


def _canvas(image, size):
    """The Swift letterbox: the image at the top left and padding keys masked."""
    _, height, width = image.shape
    grid = size // 14
    pixels = torch.zeros(1, 3, size, size)
    pixels[0, :, :height, :width] = image
    real = torch.zeros(grid, grid)
    real[: height // 14, : width // 14] = 1
    keys = torch.where(real.flatten() > 0, 0.0, -40000.0)
    return pixels, keys.reshape(1, -1, 1, 1).expand(1, grid * grid, 1, grid * grid).contiguous()


# --- CLI ---


def test_recipe_is_listed(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["coreai.vlm.export", "--list-models"])
    export.main()
    listing = capsys.readouterr().out
    for name, recipe in export.SUPPORTED_MODELS.items():
        assert listing.count(f"{name:20s} {recipe.hf_model_id}") == 1


@pytest.mark.parametrize(
    "option,expected",
    [
        ([], "int8"),
        (["--include-debug-info"], "int8"),
        (["--platform", "iOS"], "int8"),
        (["--compression", "int4"], "int4"),
        (["--compression", "int8"], "int8"),
        (["--compression", "none"], "none"),
    ],
)
@pytest.mark.parametrize("version", ["1.6", "1.8"])
def test_cli_selects_preset(monkeypatch, tmp_path, option, expected, version):
    def capture(parent, preset, platform, model_id, include_debug_info):
        assert include_debug_info == ("--include-debug-info" in option)
        assert model_id == f"PaddlePaddle/PaddleOCR-VL-{version}"
        assert platform == ("iOS" if "iOS" in option else "macOS")
        assert parent == tmp_path
        assert preset == expected
        return parent

    monkeypatch.setattr("coreai_models.export.paddleocr_vl.export.export_bundle", capture)
    monkeypatch.setattr(export, "default_export_dir", lambda: tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coreai.vlm.export",
            f"paddleocr-vl-{version}",
            *(["--output-dir", str(tmp_path)] if option else []),
            *option,
        ],
    )
    export.main()


@pytest.mark.parametrize("name", ["qwen3-vl", "muse-glimmer-vl"])
def test_standard_recipes_use_shared_pipeline(monkeypatch, tmp_path, name):
    async def capture(recipe, args):
        assert recipe is export.SUPPORTED_MODELS[name]
        assert args.skip_vision
        return tmp_path

    monkeypatch.setattr(export, "_run", capture)
    monkeypatch.setattr(sys, "argv", ["coreai.vlm.export", name, "--skip-vision"])
    export.main()


def test_unknown_compression_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown PaddleOCR compression preset"):
        export_bundle(tmp_path, "unknown")


@pytest.mark.parametrize("platform", ["macOS", "iOS"])
def test_existing_bundle_is_preserved(tmp_path, platform):
    bundle = tmp_path / platform.lower() / "paddleocr_vl_1_6"
    bundle.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        export_bundle(tmp_path, platform=platform)
    assert bundle.is_dir()


# --- Model parity with Transformers ---


def test_mrope_positions_match_transformers(tiny):
    model, _ = tiny
    rows, cols = 2, 3
    ids = [5, 6, *[IMAGE_TOKEN] * (rows * cols), 7, 8, 9]
    input_ids = torch.tensor([ids])
    expected, _ = model.model.get_rope_index(
        input_ids,
        image_grid_thw=torch.tensor([[1, 2 * rows, 2 * cols]]),
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=(input_ids == IMAGE_TOKEN).int(),
    )
    actual = mrope_position_ids(ids, IMAGE_TOKEN, (rows, cols))
    torch.testing.assert_close(actual, expected[:, 0].t())


def _decoder_reference(model, tensors, rows=2, cols=3):
    ids = [5, 6, *[IMAGE_TOKEN] * (rows * cols), 7, 8, 9]
    positions = mrope_position_ids(ids, IMAGE_TOKEN, (rows, cols))
    with torch.random.fork_rng():
        torch.manual_seed(2)
        embeds = torch.randn(1, len(ids), model.config.text_config.hidden_size)
    with torch.no_grad():
        hidden = model.model.language_model(
            inputs_embeds=embeds, position_ids=positions.t().unsqueeze(1)
        ).last_hidden_state
        logits = model.lm_head(hidden)
    cos, sin = mrope_cos_sin(
        positions, head_dim=16, rope_theta=500000.0, mrope_section=[2, 3, 3], dtype=torch.float32
    )
    return embeds, cos, sin, logits


def test_ios_decoder_matches_transformers(tiny):
    model, tensors = tiny
    embeds, cos, sin, expected = _decoder_reference(model, tensors)
    config = model.config.text_config
    config.max_position_embeddings = 32
    ios = PaddleOCRVLForCausalLMForiOS(config, "cpu", disable_embedding_quantization=True)
    ios = ios.load_checkpoint(_text(tensors)).float()
    key, value = KVCacheHandler.get_kv_cache_from_hf(config, dtype=torch.float32)
    length = embeds.shape[1]
    with torch.no_grad():
        logits = ios.extend(
            embeds.unsqueeze(2),
            cos,
            sin,
            torch.tensor([0], dtype=torch.int32),
            causal_mask(32, length, 0, dtype=torch.float32),
            key,
            value,
            ios.load_embeddings.embedding_table,
        )
    torch.testing.assert_close(logits.reshape(expected.shape), expected, atol=1e-5, rtol=1e-5)


def test_ios_decoder_uses_neural_engine_layout(tiny):
    model, tensors = tiny
    ios = PaddleOCRVLForCausalLMForiOS(model.config.text_config, "cpu").load_checkpoint(
        _text(tensors)
    )
    for layer in ios.extend.model.layers:
        attention, mlp = layer.self_attn, layer.mlp
        projections = (attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj)
        projections += (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        assert all(isinstance(p, nn.Conv2d) and p.kernel_size == (1, 1) for p in projections)
    assert ios.extend.lm_head is not None  # the checkpoint ships its own LM head


def test_macos_decoder_cached_steps_match_transformers(tiny):
    model, tensors = tiny
    embeds, cos, sin, expected = _decoder_reference(model, tensors)
    config = model.config.text_config
    decoder = PaddleOCRVLDecoderForMacOS(config).load_checkpoint(_text(tensors)).eval()
    key, value = KVCache.create_cache_tensors(config, dtype=torch.float32, seq_len=32)
    split, length = 8, embeds.shape[1]
    with torch.no_grad():
        prefill = decoder(
            embeds[:, :split],
            cos[:, :split],
            sin[:, :split],
            torch.zeros(1, split, dtype=torch.int32),
            key,
            value,
        )
        step = decoder(
            embeds[:, split:],
            cos[:, split:],
            sin[:, split:],
            torch.zeros(1, length, dtype=torch.int32),
            key,
            value,
        )
    torch.testing.assert_close(prefill[0, 0], expected[0, split - 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step[0, 0], expected[0, -1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rows,cols,canvas", [(4, 6, 112), (8, 8, 112), (2, 4, 168)])
def test_vision_matches_transformers_on_a_letterboxed_canvas(tiny, rows, cols, canvas):
    model, tensors = tiny
    image = _image(rows, cols)
    expected = _hf_image_features(model, image)
    encoder = PaddleOCRVisionEncoderForiOS(model.config.vision_config, 64, canvas)
    encoder.load_checkpoint({k: v for k, v in tensors.items() if k.startswith(VISION_PREFIXES)})
    with torch.no_grad():
        features = encoder.eval()(*_canvas(image, canvas))
    side = canvas // 28
    assert features.shape == (1, side * side, 64)
    real = features.reshape(side, side, -1)[: rows // 2, : cols // 2].reshape(-1, 64)
    torch.testing.assert_close(real, expected, atol=1e-5, rtol=1e-5)


# --- Export contract ---


def test_ios_contract_replaces_positions_with_rope(tiny):
    model, tensors = tiny
    config = model.config.text_config
    config.max_position_embeddings = 512
    ios = PaddleOCRVLForCausalLMForiOS(config, "cpu").load_checkpoint(_text(tensors)).half()
    spec = TraceSpec(max_context_length=512, cache_seq_len=512)
    reference = ios.build_reference_inputs(config, torch.float16, spec)
    shapes = ios.build_dynamic_shapes(config, spec)
    ios.validate_export_contract(reference, shapes)
    names = ios.export_input_names()[EXTEND_FUNCTION_NAME]
    assert "position_ids" not in names
    assert names[:3] == ("transformer_input", "rope_cos", "rope_sin")
    static = ios.export_static_shape_configs(config, 512)[EXTEND_FUNCTION_NAME]
    assert set(static) == {f'"{c}_{q}"' for c in (256, 512) for q in (8, 16, 64)}
    for label, entry in static.items():
        query_len = int(label.strip('"').split("_")[1])
        assert entry["rope_cos"] == entry["rope_sin"] == (1, query_len, 16)
        assert "position_ids" not in entry


def test_ios_decoder_converts_with_the_shared_ios_exporter(tiny):
    from types import SimpleNamespace

    from coreai_models.export.ios import export_ios_model

    model, tensors = tiny
    config = model.config.text_config
    config.max_position_embeddings = 256
    ios = PaddleOCRVLForCausalLMForiOS(config, "cpu").load_checkpoint(_text(tensors)).half()
    export_config = SimpleNamespace(max_context_length=256, include_debug_info=False)
    program = asyncio.run(export_ios_model(ios, config, export_config))
    assert program is not None


def test_vision_asset_has_one_function_per_canvas(tiny, tmp_path):
    from coreai_models.export.gemma4_vision import _write_vision_asset

    model, tensors = tiny
    encoder = PaddleOCRVisionEncoderForiOS(model.config.vision_config, 64, 56)
    encoder = encoder.load_checkpoint(tensors).half().eval()
    path = tmp_path / "vision.aimodel"
    _write_vision_asset(
        encoder,
        encoder,
        (56, 112),
        target_dtype=torch.float16,
        vision_path=path,
        hf_model_id="PaddlePaddle/PaddleOCR-VL-1.6",
        overwrite=False,
    )
    program = b"".join(p.read_bytes() for p in path.rglob("*") if p.is_file())
    for size in (56, 112):
        assert f"encode_image_{size}".encode() in program


@pytest.mark.parametrize("platform", ["macOS", "iOS"])
def test_metadata_follows_the_vlm_bundle_schema(monkeypatch, tiny, tmp_path, platform):
    from coreai_models.export import bundle
    from coreai_models.export.paddleocr_vl import export as paddle_export

    monkeypatch.setattr(bundle, "write_tokenizer", lambda *args, **kwargs: None)
    model, _ = tiny
    config = model.config
    config.text_config.max_position_embeddings = 2048
    paddle_export._write_metadata(
        tmp_path,
        tmp_path,
        config,
        "PaddlePaddle/PaddleOCR-VL-1.6",
        "revision",
        "int4",
        platform,
        "paddleocr_vl_1_6_int4",
        (448, 672, 896),
    )
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["kind"] == "vlm"
    assert metadata["source"]["revision"] == "revision"
    assets = {"main": "paddleocr_vl_1_6_int4.aimodel", "vision": "vision.aimodel"}
    if platform == "macOS":
        assets["embedding"] = "embed.aimodel"
    assert metadata["assets"] == assets
    assert metadata["language"]["max_context_length"] == 2048
    # The runner reads M-RoPE from `language.overrides.mrope`, as for Qwen3.5 `--host-rope`.
    assert "mrope" not in metadata["language"]
    assert metadata["language"]["overrides"] == {
        "mrope": {
            "rotary_dim": 16,
            "rope_theta": 500000.0,
            "mrope_section": [2, 3, 3],
            "mrope_interleaved": False,
        }
    }
    vision = metadata["vision"]
    assert vision["image_sizes"] == [448, 672, 896]
    assert vision["pooling_kernel_size"] == 2
    assert vision["image_token_id"] == IMAGE_TOKEN
    # The Swift letterbox hands the graph [0, 1] pixels; the graph normalizes them.
    assert (vision["rescale_factor"], vision["image_mean"]) == (1.0, [0.0, 0.0, 0.0])
    merge = "separate_embedding" if platform == "macOS" else "decoder_gather"
    assert vision["token_merge"] == merge


def test_metadata_mrope_builds_the_decoder_rows(monkeypatch, tiny, tmp_path):
    """The rows a runner builds from ``overrides.mrope`` with the shared M-RoPE helpers are
    the ones the decoder was exported against, image grid positions included."""
    from coreai_models.export import bundle
    from coreai_models.export.paddleocr_vl import export as paddle_export
    from coreai_models.primitives.ios import rope

    monkeypatch.setattr(bundle, "write_tokenizer", lambda *args, **kwargs: None)
    model, _ = tiny
    paddle_export._write_metadata(
        tmp_path,
        tmp_path,
        model.config,
        "PaddlePaddle/PaddleOCR-VL-1.6",
        "revision",
        "int8",
        "iOS",
        "paddleocr_vl_1_6",
        (448,),
    )
    spec = json.loads((tmp_path / "metadata.json").read_text())["language"]["overrides"]["mrope"]
    positions = mrope_position_ids([5, 6, *[IMAGE_TOKEN] * 6, 7, 8], IMAGE_TOKEN, (2, 3))
    rotary_dim = spec["rotary_dim"]
    axis_map = rope.mrope_axis_map(
        rotary_dim // 2, spec["mrope_section"], spec["mrope_interleaved"]
    )
    inv_freq = rope.rope_inv_freq(rotary_dim, spec["rope_theta"])
    cos, sin = rope.mrope_cos_sin(positions, inv_freq, axis_map, torch.float32)
    expected_cos, expected_sin = mrope_cos_sin(
        positions, head_dim=16, rope_theta=500000.0, mrope_section=[2, 3, 3], dtype=torch.float32
    )
    torch.testing.assert_close(cos.unsqueeze(0), expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin.unsqueeze(0), expected_sin, rtol=0, atol=0)


@pytest.mark.parametrize("bits,dtype", [(4, torch.int4), (8, torch.int8)])
def test_recipes_quantize_macos_linear_weights(bits, dtype):
    model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 32)).half().eval()
    inputs = (torch.randn(1, 8, 64, dtype=torch.float16),)
    graph = torch.export.export(compression.quantize_weights(model, inputs, bits), inputs).graph
    dequantize = torch.ops.coreai.constexpr_blockwise_shift_scale.default
    found = [node for node in graph.nodes if node.target == dequantize]
    assert len(found) == 2 and all(node.args[-1] == dtype for node in found)


def test_recipes_leave_conv2d_to_palettization():
    # Per-block quantized projections fall off the Neural Engine, so the iOS decoder's
    # Conv2d projections are palettized instead.
    model = nn.Sequential(nn.Conv2d(64, 64, 1)).half().eval()
    inputs = (torch.randn(1, 64, 1, 8, dtype=torch.float16),)
    graph = torch.export.export(compression.quantize_weights(model, inputs, 8), inputs).graph
    dequantize = torch.ops.coreai.constexpr_blockwise_shift_scale.default
    assert not [node for node in graph.nodes if node.target == dequantize]


@pytest.mark.parametrize(
    "bits,lut_shapes",
    # 8 bits: one 256-entry table per tensor. 4 bits: one 16-entry table per 8 output channels.
    [(8, [(1, 1, 1, 1, 256, 1)] * 2), (4, [(8, 1, 1, 1, 16, 1), (4, 1, 1, 1, 16, 1)])],
)
def test_neural_engine_decoder_is_palettized(bits, lut_shapes):
    model = nn.Sequential(nn.Conv2d(64, 64, 1), nn.Conv2d(64, 32, 1)).half().eval()
    inputs = (torch.randn(1, 64, 1, 8, dtype=torch.float16),)
    palettized = compression.palettize_neural_engine_decoder(model, inputs, bits)
    graph = torch.export.export(palettized, inputs).graph
    luts = [n for n in graph.nodes if n.target == torch.ops.coreai.lut_to_dense.default]
    assert [tuple(n.args[1].meta["val"].shape) for n in luts] == lut_shapes


# --- Host example ---


@pytest.mark.parametrize("size", [(2000, 2000), (20000, 8), (8, 20000), (40, 30)])
def test_example_letterbox_fits_a_canvas(size):
    from PIL import Image

    letterbox = runpy.run_path(str(READ_IMAGE))["letterbox"]
    vision = {"patch_size": 14, "pooling_kernel_size": 2, "image_sizes": [448, 672, 896]}
    pixels, mask, canvas, (rows, cols) = letterbox(Image.new("RGB", size), vision)
    grid = canvas // 14
    assert canvas in vision["image_sizes"]
    assert pixels.shape == (1, 3, canvas, canvas)
    assert mask.shape == (1, grid * grid, 1, grid * grid)
    assert 0 < rows * cols <= (canvas // 28) ** 2
    assert int((mask[0, :, 0, 0] == 0).sum()) == rows * cols * 4


@pytest.mark.parametrize(
    "language",
    [
        {
            "overrides": {
                "mrope": {
                    "rotary_dim": 16,
                    "rope_theta": 500000.0,
                    "mrope_section": [2, 3, 3],
                    "mrope_interleaved": False,
                }
            }
        },
        # Bundles exported before `overrides.mrope` carry `language.mrope` with `head_dim`.
        {"mrope": {"rope_theta": 500000.0, "mrope_section": [2, 3, 3], "head_dim": 16}},
    ],
)
def test_example_reads_mrope_from_either_metadata_shape(language):
    import numpy as np

    example = runpy.run_path(str(READ_IMAGE))
    positions = mrope_position_ids([5, 6, *[IMAGE_TOKEN] * 6, 7, 8], IMAGE_TOKEN, (2, 3))
    angles = example["mrope_angles"](positions.numpy(), example["language_mrope"](language))
    expected, _ = mrope_cos_sin(
        positions, head_dim=16, rope_theta=500000.0, mrope_section=[2, 3, 3], dtype=torch.float64
    )
    np.testing.assert_allclose(np.cos(angles), expected.numpy(), rtol=0, atol=1e-6)


def test_example_refuses_interleaved_mrope():
    example = runpy.run_path(str(READ_IMAGE))
    positions = mrope_position_ids([5, 6, *[IMAGE_TOKEN] * 6, 7, 8], IMAGE_TOKEN, (2, 3))
    mrope = {
        "rotary_dim": 16,
        "rope_theta": 500000.0,
        "mrope_section": [2, 3, 3],
        "mrope_interleaved": True,
    }
    with pytest.raises(ValueError, match="contiguous"):
        example["mrope_angles"](positions.numpy(), mrope)
