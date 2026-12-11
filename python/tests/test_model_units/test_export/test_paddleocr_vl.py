import asyncio
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from coreai_models.export.paddleocr_vl import compression
from coreai_models.export.paddleocr_vl.export import export_bundle
from coreai_models.models.siglip import SiglipVisionEncoder
from coreai_models.vlm import export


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


@pytest.mark.parametrize("patches", [4, 12])
def test_siglip_uses_checkpoint_geometry(patches):
    width, heads = 8, 2
    layer = nn.Module()
    layer.self_attn = nn.Module()
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        setattr(layer.self_attn, name, nn.Linear(width, width))
    layer.self_attn.num_heads = heads
    layer.self_attn.head_dim = width // heads
    layer.layer_norm1 = nn.LayerNorm(width)
    layer.layer_norm2 = nn.LayerNorm(width)
    layer.mlp = nn.Module()
    layer.mlp.fc1 = nn.Linear(width, width)
    layer.mlp.fc2 = nn.Linear(width, width)
    tower = SimpleNamespace(
        embeddings=SimpleNamespace(patch_embedding=nn.Conv2d(3, width, 2)),
        encoder=SimpleNamespace(layers=nn.ModuleList([layer])),
        post_layernorm=nn.LayerNorm(width),
    )
    rotary = torch.ones(1, patches, width // heads)
    hidden = SiglipVisionEncoder(tower)(
        torch.ones(1, patches, 3, 2, 2),
        torch.zeros(1, patches, width),
        rotary,
        torch.zeros_like(rotary),
        torch.zeros(1, patches, 1, 1),
    )
    assert hidden.shape == (1, patches, width)
    assert hidden.isfinite().all()


def test_decoder_uses_native_linear_projections(tiny_decoder_config):
    from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI

    decoder = PaddleOCRDecoderCoreAI(tiny_decoder_config)
    for layer in decoder.layers:
        projections = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.up_proj,
            layer.mlp.gate_proj,
            layer.mlp.down_proj,
        )
        assert all(isinstance(projection, nn.Linear) for projection in projections)


@pytest.mark.parametrize(
    "quantize,dtype",
    [
        (compression.quantize_decoder_int4, torch.int4),
        (compression.quantize_decoder_int8, torch.int8),
    ],
)
def test_block32_exports_quantized_weights(monkeypatch, quantize, dtype):
    class Decoder(nn.Sequential):
        def set_prefill_mode(self, enabled):
            assert not enabled

    model = Decoder(nn.Linear(64, 32)).half().eval()
    inputs = (torch.randn(1, 8, 1, 64, dtype=torch.float16),)
    monkeypatch.setattr(compression, "make_decoder_example", lambda config: inputs)
    quantized = quantize(model, None)
    graph = torch.export.export(quantized, inputs).graph
    dequantize = torch.ops.coreai.constexpr_blockwise_shift_scale.default
    assert any(node.target == dequantize and node.args[-1] == dtype for node in graph.nodes)


@pytest.mark.parametrize("size", [(2000, 2000), (20000, 8), (8, 20000)])
def test_large_photo_fits_decoder_cache(size):
    import runpy
    from pathlib import Path

    from PIL import Image

    script = Path(__file__).resolve().parents[4] / "models/paddleocr_vl/read_image.py"
    recognize = runpy.run_path(str(script))["recognize"]
    observed = {}

    class StopAfterPreprocessing(Exception):
        pass

    async def capture(models, base, config, image):
        shape = recognize.__globals__["patch_grid"](image, config)[1:]
        observed["tokens"] = shape[0] * shape[1] // 4
        raise StopAfterPreprocessing

    recognize.__globals__["image_embeddings"] = capture
    runtime = {
        "vision": {
            "patch_size": 14,
            "spatial_merge_size": 2,
            "min_pixels": 112896,
            "max_pixels": 1003520,
        },
        "template_ids": [0] * 14,
        "decoder": {"cache_lengths": [1024]},
    }
    with pytest.raises(StopAfterPreprocessing):
        asyncio.run(recognize({}, runtime, None, Image.new("RGB", size)))
    assert 0 < observed["tokens"] <= 1024 - 13 - 128


@pytest.fixture
def tiny_decoder_config():
    return SimpleNamespace(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=48,
        rms_norm_eps=1e-6,
        use_bias=False,
    )


def test_mac_decoder_cached_step_matches_full_prompt(tiny_decoder_config):
    from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI
    from coreai_models.models.macos.paddleocr_vl import MacDecoder

    cfg = tiny_decoder_config
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(71)
        model = MacDecoder(PaddleOCRDecoderCoreAI(cfg)).eval()
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1.0)
        x = torch.randn(1, 5, 1, 32).half()
        angles = torch.randn(1, 1, 5, 4).half().repeat(1, 1, 1, 2)
        positions = torch.arange(5, dtype=torch.int32)[None, :]
        cache = torch.zeros(2, 1, 2, 8, 8, dtype=torch.float16)
        key, value = cache.clone(), cache.clone()
        expected = model(x, angles.cos(), angles.sin(), positions, cache.clone(), cache.clone())
        model(
            x[:, :4], angles[:, :, :4].cos(), angles[:, :, :4].sin(), positions[:, :4], key, value
        )
        actual = model(
            x[:, 4:], angles[:, :, 4:].cos(), angles[:, :, 4:].sin(), positions, key, value
        )
        assert key[:, :, :, :5].abs().sum() > 0
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.005)


def test_mac_decoder_exports_persistent_kv_states(tiny_decoder_config, tmp_path):
    from coreai_models.export.paddleocr_vl.macos import export_mac_decoder
    from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI

    decoder = PaddleOCRDecoderCoreAI(tiny_decoder_config).half().eval()
    asset = export_mac_decoder(decoder, tiny_decoder_config, tmp_path / "decoder.aimodel")

    async def check():
        async with asset.executable() as model:
            desc = model.load_function("main").desc
            assert set(desc.state_names) == {"key_cache", "value_cache"}
            assert list(desc.output_names) == ["logits"]

    asyncio.run(check())
