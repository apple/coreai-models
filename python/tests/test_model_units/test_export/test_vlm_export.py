# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the VLM export: the safetensors loaders and StaticVisionEncoder's frame handling.

The loader tests read tiny synthetic checkpoints written to ``tmp_path``: no downloads.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from coreai_models.models.macos.fastvlm import FastVLMForCausalLMEmbeddings
from coreai_models.models.macos.qwen3_vl import Qwen3VLForCausalLMEmbeddings
from coreai_models.vlm import export as vlm_export
from coreai_models.vlm.export import (
    SUPPORTED_MODELS,
    StaticVisionEncoder,
    _load_embed_weight,
    load_model_from_safetensors,
)


class _FakeVisualModel(nn.Module):
    """Minimal stand-in for the HF visual backbone."""

    def __init__(self, hidden: int = 32, patch_dim: int = 768):
        super().__init__()
        self.patch_embed = nn.Linear(patch_dim, hidden, bias=False)
        self.blocks = nn.ModuleList()
        self.merger = nn.Linear(hidden, hidden, bias=False)

    def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
        t, h, w = grid_thw[0].tolist()
        return torch.zeros(t * h * w, 32)

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        t, h, w = grid_thw[0].tolist()
        return torch.zeros(t * h * w, 8)


_COMMON = dict(image_size=32, patch_size=16, spatial_merge_size=1, temporal_patch_size=2)


class TestStaticVisionEncoderGridT:
    def test_single_image_default(self):
        enc = StaticVisionEncoder(_FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON)
        assert enc.grid_t == 1
        assert enc.num_frames == 1

    def test_single_image_explicit(self):
        enc = StaticVisionEncoder(
            _FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON, num_frames=1
        )
        assert enc.grid_t == 1

    def test_multi_frame_divisible(self):
        enc = StaticVisionEncoder(
            _FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON, num_frames=4
        )
        assert enc.grid_t == 2
        assert enc.num_patches == 2 * 2 * 2  # grid_t * grid_h * grid_w

    def test_multi_frame_not_divisible_raises(self):
        with pytest.raises(ValueError, match="must be divisible"):
            StaticVisionEncoder(
                _FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON, num_frames=3
            )

    def test_patchify_single_image_shape(self):
        enc = StaticVisionEncoder(
            _FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON, num_frames=1
        )
        pixels = torch.randn(1, 3, 32, 32)
        patches = enc._patchify(pixels)
        assert patches.shape == (enc.num_patches, enc.patch_dim)

    def test_patchify_multi_frame_shape(self):
        enc = StaticVisionEncoder(
            _FakeVisualModel(patch_dim=2 * 3 * 16 * 16), **_COMMON, num_frames=4
        )
        pixels = torch.randn(1, 3 * 4, 32, 32)
        patches = enc._patchify(pixels)
        assert patches.shape == (enc.num_patches, enc.patch_dim)


_HIDDEN, _KV_DIM, _HEAD_DIM, _FFN, _VOCAB = 64, 32, 16, 128, 100
_STANDARD_PREFIX = "model.language_model."


def _text_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=_HIDDEN,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=_HEAD_DIM,
        num_hidden_layers=2,
        intermediate_size=_FFN,
        vocab_size=_VOCAB,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
    )


def _decoder_tensors(prefix: str, *, bias: bool, qk_norm: bool) -> dict[str, torch.Tensor]:
    """A 2-layer decoder in checkpoint form (bfloat16, separate Q, K and V), and its lm_head."""
    shapes: dict[str, tuple[int, ...]] = {
        "lm_head.weight": (_VOCAB, _HIDDEN),
        f"{prefix}embed_tokens.weight": (_VOCAB, _HIDDEN),
        f"{prefix}norm.weight": (_HIDDEN,),
    }
    for i in range(2):
        layer = f"{prefix}layers.{i}"
        for proj, dim in (("q_proj", _HIDDEN), ("k_proj", _KV_DIM), ("v_proj", _KV_DIM)):
            shapes[f"{layer}.self_attn.{proj}.weight"] = (dim, _HIDDEN)
            if bias:
                shapes[f"{layer}.self_attn.{proj}.bias"] = (dim,)
        if qk_norm:
            shapes[f"{layer}.self_attn.q_norm.weight"] = (_HEAD_DIM,)
            shapes[f"{layer}.self_attn.k_norm.weight"] = (_HEAD_DIM,)
        shapes[f"{layer}.self_attn.o_proj.weight"] = (_HIDDEN, _HIDDEN)
        shapes[f"{layer}.mlp.gate_proj.weight"] = (_FFN, _HIDDEN)
        shapes[f"{layer}.mlp.up_proj.weight"] = (_FFN, _HIDDEN)
        shapes[f"{layer}.mlp.down_proj.weight"] = (_HIDDEN, _FFN)
        shapes[f"{layer}.input_layernorm.weight"] = (_HIDDEN,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (_HIDDEN,)
    return {key: torch.randn(shape, dtype=torch.bfloat16) for key, shape in shapes.items()}


def _standard_checkpoint() -> dict[str, torch.Tensor]:
    """The Qwen3-VL layout: a ``model.language_model.`` decoder beside ``model.visual.``."""
    return {
        **_decoder_tensors(_STANDARD_PREFIX, bias=False, qk_norm=True),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(4, 4),
        "model.visual.merger.norm.weight": torch.randn(4),
    }


def _fastvlm_checkpoint() -> dict[str, torch.Tensor]:
    """The FastVLM layout: a bare ``model.`` decoder beside its vision tower and projector."""
    return {
        **_decoder_tensors("model.", bias=True, qk_norm=False),
        "model.vision_tower.vision_tower.model.network.0.layers.1.weight": torch.randn(4, 4),
        "model.mm_projector.0.weight": torch.randn(4, 4),
        "model.mm_projector.0.bias": torch.randn(4),
    }


def _assert_decoder_equals(
    model: nn.Module, checkpoint: dict[str, torch.Tensor], prefix: str, num_layers: int
) -> None:
    """``model`` holds the checkpoint's decoder, cast to float16, and nothing else."""
    assert not any(p.is_meta for p in model.parameters())
    assert len(model.model.layers) == num_layers
    loaded = model.state_dict()

    def assert_loaded(key: str, *sources: str) -> None:
        expected = torch.cat([checkpoint[source] for source in sources]).to(torch.float16)
        assert loaded[key].dtype == torch.float16
        assert torch.equal(loaded[key], expected), key

    assert_loaded("lm_head.weight", "lm_head.weight")
    assert_loaded("model.norm.weight", f"{prefix}norm.weight")
    for i in range(num_layers):
        ours, theirs = f"model.layers.{i}", f"{prefix}layers.{i}"
        assert_loaded(
            f"{ours}.self_attn.qkv_proj.weight",
            *(f"{theirs}.self_attn.{proj}.weight" for proj in ("q_proj", "k_proj", "v_proj")),
        )
        assert_loaded(f"{ours}.mlp.down_proj.weight", f"{theirs}.mlp.down_proj.weight")
        assert_loaded(f"{ours}.input_layernorm.weight", f"{theirs}.input_layernorm.weight")


class TestLoadModelFromSafetensors:
    @pytest.fixture
    def tensors_read(self, monkeypatch) -> list[str]:
        """The keys the loader reads tensors for, in order."""
        read: list[str] = []

        class _SpySafeOpen:
            def __init__(self, *args, **kwargs):
                self._file = safe_open(*args, **kwargs)

            def __enter__(self):
                self._file.__enter__()
                return self

            def __exit__(self, *exc):
                return self._file.__exit__(*exc)

            def keys(self):
                return self._file.keys()

            def get_tensor(self, key):
                read.append(key)
                return self._file.get_tensor(key)

        monkeypatch.setattr(vlm_export, "safe_open", _SpySafeOpen)
        return read

    @pytest.fixture
    def strict_load(self, monkeypatch) -> None:
        """Make the loader's ``load_state_dict`` strict, so leftover or missing keys raise."""
        for cls in (FastVLMForCausalLMEmbeddings, Qwen3VLForCausalLMEmbeddings):

            def load(self, state_dict, strict=True, assign=False, _original=cls.load_state_dict):
                return _original(self, state_dict, strict=True, assign=assign)

            monkeypatch.setattr(cls, "load_state_dict", load)

    @staticmethod
    def _load_standard(model_dir, num_layers=None):
        return load_model_from_safetensors(
            Qwen3VLForCausalLMEmbeddings, _text_config(), str(model_dir), 32, num_layers
        )

    @staticmethod
    def _load_fastvlm(model_dir, num_layers=None):
        return load_model_from_safetensors(
            FastVLMForCausalLMEmbeddings,
            _text_config(),
            str(model_dir),
            32,
            num_layers,
            text_prefix="model.",
        )

    def test_stored_lm_head_does_not_hide_the_standard_layout(self, tmp_path, tensors_read):
        """Keys come back sorted, so ``lm_head.weight`` is first in a single-file checkpoint. The
        loader must still skip the vision weights and the layers past ``num_layers``."""
        checkpoint = _standard_checkpoint()
        save_file(checkpoint, tmp_path / "model.safetensors")

        model = self._load_standard(tmp_path, num_layers=1)

        assert "lm_head.weight" in tensors_read
        assert [key for key in tensors_read if "layers.1." in key] == []
        assert [key for key in tensors_read if "visual" in key] == []
        _assert_decoder_equals(model, checkpoint, _STANDARD_PREFIX, num_layers=1)

    @pytest.mark.usefixtures("strict_load")
    @pytest.mark.parametrize("num_layers", [None, 1])
    def test_standard_layout(self, tmp_path, num_layers):
        checkpoint = _standard_checkpoint()
        save_file(checkpoint, tmp_path / "model.safetensors")
        model = self._load_standard(tmp_path, num_layers)
        _assert_decoder_equals(model, checkpoint, _STANDARD_PREFIX, num_layers or 2)

    @pytest.mark.usefixtures("strict_load")
    @pytest.mark.parametrize("num_layers", [None, 1])
    def test_fastvlm_layout(self, tmp_path, tensors_read, num_layers):
        checkpoint = _fastvlm_checkpoint()
        save_file(checkpoint, tmp_path / "model.safetensors")
        model = self._load_fastvlm(tmp_path, num_layers)
        _assert_decoder_equals(model, checkpoint, "model.", num_layers or 2)
        assert not any("vision_tower" in key for key in tensors_read)
        assert any("layers.1." in key for key in tensors_read) == (num_layers is None)

    @pytest.mark.usefixtures("strict_load")
    def test_sharded_checkpoint(self, tmp_path):
        """Both shards named by the index are read, and a file it does not name is not."""
        checkpoint = _standard_checkpoint()
        shards: dict[str, dict[str, torch.Tensor]] = {
            "model-00001-of-00002.safetensors": {},
            "model-00002-of-00002.safetensors": {},
        }
        for key, tensor in checkpoint.items():
            second = "layers.1." in key or key == "lm_head.weight"
            shards[f"model-0000{2 if second else 1}-of-00002.safetensors"][key] = tensor
        for name, tensors in shards.items():
            save_file(tensors, tmp_path / name)
        save_file({"model.language_model.stray": torch.zeros(1)}, tmp_path / "model.safetensors")
        weight_map = {key: name for name, tensors in shards.items() for key in tensors}
        index = {"metadata": {}, "weight_map": weight_map}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

        model = self._load_standard(tmp_path)

        _assert_decoder_equals(model, checkpoint, _STANDARD_PREFIX, num_layers=2)

    def test_no_safetensors_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No safetensors in"):
            self._load_standard(tmp_path)

    @pytest.mark.parametrize("name", ["fastvlm-0.5b", "fastvlm-1.5b", "fastvlm-7b"])
    def test_export_selects_the_fastvlm_layout(self, tmp_path, monkeypatch, name):
        class _Loaded(Exception):
            pass

        def load(**kwargs):
            assert kwargs["model_class"] is FastVLMForCausalLMEmbeddings
            assert kwargs["text_prefix"] == "model."
            raise _Loaded

        (tmp_path / "config.json").write_text(json.dumps(vars(_text_config())))
        monkeypatch.setattr(vlm_export, "snapshot_download", lambda *a, **k: str(tmp_path))
        monkeypatch.setattr(vlm_export, "load_model_from_safetensors", load)
        with pytest.raises(_Loaded):
            asyncio.run(
                vlm_export.export_text_bundle(
                    SUPPORTED_MODELS[name],
                    max_ctx=32,
                    num_layers=None,
                    output_dir=tmp_path,
                    overwrite=False,
                )
            )


class TestLoadEmbedWeight:
    @pytest.mark.parametrize(
        "key", ["model.language_model.embed_tokens.weight", "model.embed_tokens.weight"]
    )
    def test_reads_either_key_as_float16(self, tmp_path, key):
        table = torch.randn(_VOCAB, _HIDDEN, dtype=torch.bfloat16)
        save_file({key: table, "lm_head.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
        weight = _load_embed_weight(str(tmp_path))
        assert weight.dtype == torch.float16
        assert torch.equal(weight, table.to(torch.float16))

    def test_missing_table_raises(self, tmp_path):
        save_file({"lm_head.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
        with pytest.raises(RuntimeError, match="embed_tokens not found"):
            _load_embed_weight(str(tmp_path))
