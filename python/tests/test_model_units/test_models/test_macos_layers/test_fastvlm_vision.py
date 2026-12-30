# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for FastVLM's vision tower and projector.

They use a narrow, one-block-per-stage ``fastvit_mci3`` with random weights, and a checked-in list
of the real checkpoints' key names and shapes: no downloads.
"""

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import timm
import torch
import torch.nn as nn
from safetensors.torch import save_file
from timm.layers import LayerNorm2d
from timm.models.fastvit import Attention

from coreai_models.models.macos import fastvlm_vision
from coreai_models.models.macos.fastvlm_vision import (
    FastVLMVisionModel,
    NeuralEngineAttention,
    NeuralEngineLayerNorm,
    _patch_attention,
    _patch_layernorm,
    _remap_vision_keys,
)

_HIDDEN = 48
_MM_HIDDEN = 256  # twice the last stage's width
_CHECKPOINT_KEYS = Path(__file__).parents[1] / "data" / "fastvlm_vision_keys.json"
_create_model = timm.create_model  # the real one, for the test that replaces it


def _tiny_tower() -> nn.Module:
    return _create_model(
        "fastvit_mci3",
        pretrained=False,
        inference_mode=True,
        num_classes=0,
        layers=(1, 1, 1, 1, 1),
        embed_dims=(8, 16, 32, 64, 128),
    ).eval()


def _randomize(module: nn.Module) -> nn.Module:
    """Give every tensor distinct values: timm starts layer scales and norms as constants, which
    would hide a weight loaded into the wrong place."""
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(torch.randn_like(tensor) * 0.1)
                if name.endswith("running_var"):
                    tensor.abs_().add_(0.5)
    return module


def _config(**overrides) -> SimpleNamespace:
    fields = {
        "hidden_size": _HIDDEN,
        "mm_hidden_size": _MM_HIDDEN,
        "mm_projector_type": "mlp2x_gelu",
    }
    return SimpleNamespace(**{**fields, **overrides})


def _tiny_model(**overrides) -> FastVLMVisionModel:
    return FastVLMVisionModel(_config(**overrides), vision_tower=_tiny_tower()).eval()


# Where each stage's parts sit in the checkpoint's flat `network`: the downsampling convolution,
# the position encoding (attention stages only) and the blocks.
_DOWNSAMPLE = {1: 1, 2: 3, 3: 5, 4: 8}
_POSITION = {3: 6, 4: 9}
_BLOCKS = {0: 0, 1: 2, 2: 4, 3: 7, 4: 10}


def _to_checkpoint_key(key: str) -> str:
    """timm's name for a tower weight -> the name FastVLM's fused checkpoints use."""
    key = re.sub(r"^stem\.", "patch_embed.", key)
    key = re.sub(r"^final_conv\.", "conv_exp.", key)
    key = key.replace(".se.fc1.", ".se.reduce.").replace(".se.fc2.", ".se.expand.")
    key = key.replace(".mlp.", ".convffn.").removesuffix(".gamma")
    if match := re.match(r"^stages\.(\d)\.(downsample\.proj|pos_emb|blocks)\.(.*)$", key):
        stage, part, rest = int(match[1]), match[2], match[3]
        if part == "downsample.proj":
            rest = rest.replace("0.reparam_conv", "0.lkb_reparam")
            return f"network.{_DOWNSAMPLE[stage]}.proj.{rest}"
        return f"network.{(_POSITION if part == 'pos_emb' else _BLOCKS)[stage]}.{rest}"
    return key


def _tower_checkpoint(tower: nn.Module) -> dict[str, torch.Tensor]:
    """The tower's weights under the checkpoint's names, with the CLIP head it also stores."""
    weights = {_to_checkpoint_key(key): t.clone() for key, t in tower.state_dict().items()}
    return {**weights, "head.proj": torch.randn(_MM_HIDDEN, 16)}


class TestForward:
    @pytest.mark.parametrize("image_size", [64, 128])
    def test_output_shape(self, image_size):
        with torch.no_grad():
            out = _tiny_model()(torch.rand(1, 3, image_size, image_size))
        assert out.shape == (1, (image_size // 64) ** 2, _HIDDEN)
        assert torch.isfinite(out).all()

    def test_tokens_are_in_row_major_order(self):
        """Token ``row * W + column`` is the projected feature at that position. Checked at row 0,
        column 2 of a 2x3 grid, which column-major order would put at token 4, not 2."""
        model = _tiny_model()
        _randomize(model)
        pixels = torch.rand(1, 3, 128, 192)
        with torch.no_grad():
            out = model(pixels)
            features = model.vision_tower.forward_features(pixels)
            expected = model.projector(features[0, :, 0, 2])
        assert features.shape == (1, _MM_HIDDEN, 2, 3)
        torch.testing.assert_close(out[0, 0 * 3 + 2], expected, atol=1e-5, rtol=1e-5)


class TestPatches:
    def test_replace_every_module(self):
        # One norm and one attention in each of the two attention stages.
        tower = _tiny_tower()
        assert _patch_layernorm(tower, LayerNorm2d) == 2
        assert _patch_attention(tower, Attention) == 2
        assert not any(isinstance(m, LayerNorm2d | Attention) for m in tower.modules())
        assert sum(isinstance(m, NeuralEngineLayerNorm) for m in tower.modules()) == 2
        assert sum(isinstance(m, NeuralEngineAttention) for m in tower.modules()) == 2

    def test_layer_norm_matches_timm(self):
        # An eps large enough to matter, so dropping it would show.
        original = _randomize(LayerNorm2d(8, eps=1e-2))
        patched = nn.Sequential(copy.deepcopy(original))
        assert _patch_layernorm(patched, LayerNorm2d) == 1
        x = torch.randn(2, 8, 5, 3)
        with torch.no_grad():
            torch.testing.assert_close(patched(x), original(x), atol=1e-6, rtol=1e-5)

    def test_attention_matches_timm(self):
        original = _randomize(Attention(64, head_dim=16)).eval()
        patched = nn.Sequential(copy.deepcopy(original))
        assert _patch_attention(patched, Attention) == 1
        assert patched[0].num_heads == 4
        x = torch.randn(2, 64, 5, 3)
        with torch.no_grad():
            torch.testing.assert_close(patched(x), original(x), atol=1e-6, rtol=1e-5)

    def test_patched_tower_matches_timm(self):
        tower = _randomize(_tiny_tower())
        original = copy.deepcopy(tower)
        FastVLMVisionModel(_config(), vision_tower=tower)
        x = torch.rand(1, 3, 128, 128)
        with torch.no_grad():
            ours, theirs = tower.forward_features(x), original.forward_features(x)
        torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize(
        ("layer", "missing"), [(Attention, "LayerNorm2d"), (LayerNorm2d, "Attention")]
    )
    def test_constructor_raises_if_a_patch_replaces_nothing(self, layer, missing):
        tower = nn.Sequential(layer(32))
        with pytest.raises(RuntimeError, match=f"no {missing} modules were replaced"):
            FastVLMVisionModel(_config(), vision_tower=tower)


class TestProjector:
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_layers(self, depth):
        projector = _tiny_model(mm_projector_type=f"mlp{depth}x_gelu").projector
        kinds = [type(layer) for layer in projector]
        assert kinds == [nn.Linear] + [nn.GELU, nn.Linear] * (depth - 1)
        sizes = [(m.in_features, m.out_features) for m in projector if isinstance(m, nn.Linear)]
        assert sizes == [(_MM_HIDDEN, _HIDDEN)] + [(_HIDDEN, _HIDDEN)] * (depth - 1)

    @pytest.mark.parametrize("projector_type", ["linear", "mlp2x_relu"])
    def test_unknown_type_raises(self, projector_type):
        with pytest.raises(ValueError, match=projector_type):
            _tiny_model(mm_projector_type=projector_type)


class TestLoading:
    def test_checkpoint_keys_map_exactly_onto_timm(self):
        """The real checkpoints' names and shapes against the full-size ``fastvit_mci3``, on the
        meta device: nothing missing, extra, misshapen or mapped twice."""
        with torch.device("meta"):
            tower = _create_model(
                "fastvit_mci3", pretrained=False, inference_mode=True, num_classes=0
            )
            shapes = json.loads(_CHECKPOINT_KEYS.read_text())["shapes"]
            checkpoint = {key: torch.empty(shape) for key, shape in shapes.items()}

        remapped = _remap_vision_keys(checkpoint, tower)

        assert {key: tuple(t.shape) for key, t in remapped.items()} == {
            key: tuple(t.shape) for key, t in tower.state_dict().items()
        }
        # Only the CLIP head is dropped, so no two checkpoint keys share a timm key.
        assert len(remapped) == len(checkpoint) - 1

    def test_remapped_checkpoint_loads_strictly(self):
        source = _randomize(_tiny_tower())
        checkpoint = _tower_checkpoint(source)
        # The names the remap has to handle, spelled out as the checkpoints spell them.
        assert {
            "patch_embed.0.reparam_conv.weight",
            "network.1.proj.0.lkb_reparam.weight",
            "network.6.reparam_conv.weight",
            "network.7.0.layer_scale_1",
            "network.10.0.token_mixer.qkv.weight",
            "conv_exp.se.reduce.weight",
            "head.proj",
        } <= set(checkpoint)
        model = _tiny_model()

        remapped = _remap_vision_keys(checkpoint, model.vision_tower)
        assert not any(key.startswith("head.") for key in remapped)
        model.vision_tower.load_state_dict(remapped, assign=True, strict=True)

        loaded = model.vision_tower.state_dict()
        assert set(loaded) == set(source.state_dict())
        for key, tensor in source.state_dict().items():
            assert torch.equal(loaded[key], tensor), key

    def test_from_pretrained(self, tmp_path, monkeypatch):
        """The whole path on a tiny checkpoint: prefixes, remap, projector and dtype cast."""
        source = _randomize(_tiny_tower())
        projector = _randomize(_tiny_model().projector)
        tensors = {
            f"model.vision_tower.vision_tower.model.{key}": tensor
            for key, tensor in _tower_checkpoint(source).items()
        }
        tensors |= {f"model.mm_projector.{k}": t for k, t in projector.state_dict().items()}
        tensors["model.layers.0.input_layernorm.weight"] = torch.randn(4)  # the decoder's
        tensors = {
            key: t.to(torch.bfloat16) if t.is_floating_point() else t for key, t in tensors.items()
        }
        save_file(tensors, tmp_path / "model.safetensors")
        monkeypatch.setattr(fastvlm_vision.timm, "create_model", lambda *a, **k: _tiny_tower())

        model = FastVLMVisionModel.from_pretrained(str(tmp_path), _config())

        for ours, theirs in ((model.vision_tower, source), (model.projector, projector)):
            loaded = ours.state_dict()
            for key, tensor in theirs.state_dict().items():
                if tensor.is_floating_point():
                    tensor = tensor.to(torch.bfloat16).to(torch.float32)
                assert loaded[key].dtype == tensor.dtype
                assert torch.equal(loaded[key], tensor), key
