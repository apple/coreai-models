# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the VLM export specs and StaticVisionEncoder grid_t / num_frames handling."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

from coreai_models.vlm.export import SUPPORTED_MODELS, StaticVisionEncoder, VLMSpec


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


@dataclass(frozen=True)
class _PublishedPreprocessing:
    """Image preprocessing values from a checkpoint's Hugging Face config."""

    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    rescale_factor: float
    source: str


# Keyed by Hugging Face model ID. Copy each row from the published config, not from the spec.
_PUBLISHED_PREPROCESSING = {
    "Qwen/Qwen3-VL-2B-Instruct": _PublishedPreprocessing(
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=1 / 255,  # omitted from the config; Qwen2VLImageProcessorFast's default
        source="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/preprocessor_config.json",
    ),
    "meta-models/Muse-Glimmer-30B": _PublishedPreprocessing(
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=0.00392156862745098,
        source="https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1b461a261934254dc8f8a1cdce71687c72498b50/processor_config.json",
    ),
}

_VLM_SPECS = {name: spec for name, spec in SUPPORTED_MODELS.items() if isinstance(spec, VLMSpec)}


class TestVLMSpecPreprocessing:
    def test_table_covers_every_spec(self):
        assert set(_PUBLISHED_PREPROCESSING) == {spec.hf_model_id for spec in _VLM_SPECS.values()}

    @pytest.mark.parametrize("name", _VLM_SPECS)
    def test_matches_published_config(self, name):
        spec = _VLM_SPECS[name]
        published = _PUBLISHED_PREPROCESSING[spec.hf_model_id]
        assert spec.image_mean == published.image_mean, published.source
        assert spec.image_std == published.image_std, published.source
        # The Swift preprocessor already divides by 255, so the spec holds what is left over.
        assert spec.rescale_factor == pytest.approx(published.rescale_factor * 255), (
            published.source
        )
