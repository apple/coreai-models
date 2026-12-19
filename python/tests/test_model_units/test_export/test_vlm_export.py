# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for StaticVisionEncoder grid_t / num_frames handling."""

import json

import pytest
import torch
import torch.nn as nn

from coreai_models.vlm.export import SUPPORTED_MODELS, StaticVisionEncoder

from ..test_models._tiny_muse_glimmer import MUSE_GLIMMER_1_5_DIR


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


class TestMuseGlimmerVLMSpecs:
    def test_both_releases_use_the_muse_glimmer_recipe(self):
        assert SUPPORTED_MODELS["muse-glimmer-vl"].family == "muse_glimmer"
        assert SUPPORTED_MODELS["muse-glimmer-1.5-vl"].family == "muse_glimmer"
        assert SUPPORTED_MODELS["qwen3-vl"].family == "qwen3_vl"

    def test_1_5_spec_matches_the_published_configs(self):
        spec = SUPPORTED_MODELS["muse-glimmer-1.5-vl"]
        config = json.loads((MUSE_GLIMMER_1_5_DIR / "config.json").read_text())
        processor = json.loads((MUSE_GLIMMER_1_5_DIR / "processor_config.json").read_text())[
            "image_processor"
        ]
        vision = config["vision_config"]
        assert spec.hf_model_id == "meta-models/Muse-Glimmer-1.5-30B"
        assert spec.image_token_id == config["image_token_id"]
        assert spec.patch_size == vision["patch_size"] == processor["patch_size"]
        assert spec.spatial_merge_size == vision["merge_size"]
        assert spec.temporal_patch_size == vision["patch_temporal"]
        # One attention window: the vision export has no window partitioning.
        assert spec.image_size == vision["pos_emb_height"] * vision["patch_size"]
        assert spec.num_visual_tokens == 256
        assert list(spec.image_mean) == processor["image_mean"]
        assert list(spec.image_std) == processor["image_std"]
        # The runner divides by 255 itself, so 1.0 here is the processor's 1/255.
        assert spec.rescale_factor / 255 == pytest.approx(processor["rescale_factor"])
