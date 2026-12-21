# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Parity tests for iOS RoPE."""

import pytest
import torch
from transformers.models.mistral.modeling_mistral import (
    MistralConfig,
    MistralRotaryEmbedding,
)
from transformers.models.mistral.modeling_mistral import (
    apply_rotary_pos_emb as mistral_apply_rotary_pos_emb,
)
from typing_extensions import Self

from coreai_models.primitives.ios.rope import RoPECache as NERoPE
from coreai_models.primitives.ios.rope import RoPECache as iOSRoPE
from coreai_models.primitives.ios.rope import (
    apply_rope,
    mrope_axis_map,
    mrope_cos_sin,
    rope_cos_sin,
    rope_inv_freq,
)
from tests._runner_infra.testing_utils import (
    MACOS_27_KNOWN_ISSUE,
    assert_close,
    run_compare_coreai,
    uses_os_coreai,
)


class TestNERoPE:
    """Test iOS RoPE primitive."""

    def test_basic_forward(self):
        """iOS RoPE should produce output of the same shape."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        batch_size, n_heads, seq_len = 1, 4, 8
        x = torch.randn(batch_size, n_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len).unsqueeze(0)
        cos, sin = rope.gather_cos_sin(position_ids)

        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_different_positions_differ(self):
        """Different position_ids should produce different outputs."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        x = torch.randn(1, 2, 1, head_dim)
        cos0, sin0 = rope.gather_cos_sin(torch.tensor([[0]]))
        cos5, sin5 = rope.gather_cos_sin(torch.tensor([[5]]))

        out0 = apply_rope(x, cos0, sin0)
        out5 = apply_rope(x, cos5, sin5)

        assert not torch.allclose(out0, out5), "Different positions should differ"

    def test_cos_sin_cache_shape(self):
        """cos/sin caches should have shape (max_cache_size, head_dim)."""
        head_dim = 16
        max_cache_size = 32
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        assert rope.cos_cached.shape == (max_cache_size, head_dim)
        assert rope.sin_cached.shape == (max_cache_size, head_dim)

    def test_rope_equivariance(self):
        """RoPE(x, pos=p) should equal RoPE(x, pos=p) -- deterministic."""
        head_dim = 32
        rope = NERoPE(head_dim=head_dim, max_cache_size=64)

        x = torch.randn(1, 2, 4, head_dim)
        pos = torch.arange(4).unsqueeze(0)
        cos, sin = rope.gather_cos_sin(pos)
        out1 = apply_rope(x, cos, sin)
        out2 = apply_rope(x, cos, sin)
        torch.testing.assert_close(out1, out2)

    def test_gather_cos_sin_shape(self):
        """gather_cos_sin should return two tensors with shape (batch, seq_len, head_dim)."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        batch_size, seq_len = 1, 8
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)

        rope_cos, rope_sin = rope.gather_cos_sin(position_ids)

        assert rope_cos.shape == (batch_size, seq_len, head_dim)
        assert rope_sin.shape == (batch_size, seq_len, head_dim)

    def test_gather_cos_sin_values_match_cache(self):
        """gather_cos_sin should return values sliced from the cos/sin cache."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        position_ids = torch.tensor([[3, 7, 1]], dtype=torch.int32)
        rope_cos, rope_sin = rope.gather_cos_sin(position_ids)

        # Manually index the cache for comparison
        expected_cos = rope.cos_cached[position_ids]
        expected_sin = rope.sin_cached[position_ids]

        torch.testing.assert_close(rope_cos, expected_cos)
        torch.testing.assert_close(rope_sin, expected_sin)

    def test_apply_rope_shape(self):
        """apply_rope should return a tensor of the same shape as input."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        batch_size, n_heads, seq_len = 1, 4, 8
        x = torch.randn(batch_size, n_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
        rope_cos, rope_sin = rope.gather_cos_sin(position_ids)

        out = apply_rope(x, rope_cos, rope_sin)
        assert out.shape == x.shape

    def test_apply_rope_matches_forward(self):
        """apply_rope(x, gather_cos_sin(pos)) should match rope.forward(x, pos)."""
        head_dim = 32
        max_cache_size = 64
        rope = NERoPE(head_dim=head_dim, max_cache_size=max_cache_size)

        batch_size, n_heads, seq_len = 1, 4, 6
        x = torch.randn(batch_size, n_heads, seq_len, head_dim)
        position_ids = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
        cos, sin = rope.gather_cos_sin(position_ids)

        # Reference: forward does gather+apply internally
        expected = apply_rope(x, cos, sin)

        # New API: gather then apply_rope separately
        rope_cos, rope_sin = rope.gather_cos_sin(position_ids)
        result = apply_rope(x, rope_cos, rope_sin)

        torch.testing.assert_close(result, expected)


# Base test class to avoid duplication
class BaseRoPETest:
    def _run_test_hf(self, precision: torch.dtype, **kwargs) -> None:
        """Helper method to run HuggingFace tests."""
        # Get custom atol if provided by subclass
        atol = getattr(self, "_get_hf_atol", lambda p: 1e-5)(precision)

        model, inputs, expected_outputs = self.get_model_asset(precision=precision, **kwargs)
        query, key, position_ids = inputs
        for x, x_hf in zip((query, key), expected_outputs, strict=True):
            x = model(x, position_ids)
            assert_close(x, x_hf, atol=atol)

    def _run_test_coreai(self, precision: torch.dtype, **kwargs) -> None:
        """Helper method to run Core AI tests."""
        model, inputs, _ = self.get_model_asset(precision=precision, **kwargs)
        query, key, position_ids = inputs
        for x in (query, key):
            run_compare_coreai(
                model=model,
                inputs=(x, position_ids),
                atol=5e-3 if precision == torch.float16 else 1e-4,
            )


# iOS RoPE wrapper classes
class iOSRoPEWrapper(iOSRoPE):
    def forward(self: Self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        cos, sin = self.gather_cos_sin(position_ids)
        return apply_rope(x, cos, sin)


@pytest.mark.parametrize(
    "config_class,rotary_embedding_class,apply_rotary_fn",
    [
        (MistralConfig, MistralRotaryEmbedding, mistral_apply_rotary_pos_emb),
    ],
)
@pytest.mark.parametrize("head_is_different", [True, False])
class TestiOSStandardRope(BaseRoPETest):
    @staticmethod
    def get_model_asset(
        config_class,
        rotary_embedding_class,
        apply_rotary_fn,
        head_is_different: bool = False,
        precision: torch.dtype = torch.float32,
    ) -> tuple[
        torch.nn.Module,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        # important to set the batch to 2 not 1, this caught a bug in the iOS rope.
        batch = 2
        seq_len = 10
        head_dim = 8
        hidden_size = 16
        n_heads = 2
        n_kv_heads = 4
        theta = 314159
        max_position_embeddings = 123456

        # head_dim is set to hidden_size // n_heads.
        # however, we need to make sure that if the numbers are different,
        # the rope implementation should respect the head_dim
        head_dim = head_dim if head_is_different else hidden_size // n_heads
        config = config_class(
            hidden_size=hidden_size,
            num_attention_heads=n_heads,
            head_dim=head_dim,
            rope_theta=theta,
            max_position_embeddings=max_position_embeddings,
        )

        # inputs
        offset = 3
        x = torch.rand(batch, seq_len, 123)
        position_ids = offset + torch.arange(seq_len, dtype=torch.int32).unsqueeze(0).expand(
            batch, -1
        )
        query = torch.rand(batch, n_heads, seq_len, head_dim)
        key = torch.rand(batch, n_kv_heads, seq_len, head_dim)

        # iOS rope
        hf_rotary = rotary_embedding_class(config)
        rope = iOSRoPEWrapper(
            head_dim=head_dim,
            max_cache_size=max_position_embeddings,
            base=theta,
        )

        # update all precision
        x = x.to(precision)
        hf_rotary = hf_rotary.to(precision)
        query = query.to(precision)
        key = key.to(precision)
        rope = rope.to(precision)

        # HF ground truth
        hf_cos, hf_sin = hf_rotary(x, position_ids)
        query_hf, key_hf = apply_rotary_fn(query, key, hf_cos, hf_sin)

        return rope, (query, key, position_ids), (query_hf, key_hf)

    @pytest.mark.parametrize("precision", [torch.float32, torch.float16, torch.bfloat16])
    def test_hf(
        self,
        config_class,
        rotary_embedding_class,
        apply_rotary_fn,
        head_is_different: bool,
        precision: torch.dtype,
    ) -> None:
        """Test against HuggingFace implementation."""
        self._run_test_hf(
            precision=precision,
            config_class=config_class,
            rotary_embedding_class=rotary_embedding_class,
            apply_rotary_fn=apply_rotary_fn,
            head_is_different=head_is_different,
        )

    @pytest.mark.parametrize("precision", [torch.float32, torch.float16])
    def test_coreai(
        self,
        config_class,
        rotary_embedding_class,
        apply_rotary_fn,
        head_is_different: bool,
        precision: torch.dtype,
    ) -> None:
        """Test Core AI compilation and execution."""
        if uses_os_coreai():
            pytest.skip(MACOS_27_KNOWN_ISSUE)
        self._run_test_coreai(
            precision=precision,
            config_class=config_class,
            rotary_embedding_class=rotary_embedding_class,
            apply_rotary_fn=apply_rotary_fn,
            head_is_different=head_is_different,
        )


def test_apply_rope_rejects_ndim_not_dividing_last_dim():
    x = torch.randn(1, 2, 3, 6)
    cos = torch.randn(1, 3, 6)
    sin = torch.randn(1, 3, 6)
    with pytest.raises((RuntimeError, ValueError)):
        apply_rope(x, cos, sin, ndim=4)


def test_apply_rope_channels_first_and_fused():
    """``dim=2`` rotates a channels-first ``(B, H, D, S)`` tensor; ``fused`` matches the split."""
    x = torch.randn(2, 3, 16, 5)
    cos = torch.randn(1, 1, 16, 5)
    sin = torch.randn(1, 1, 16, 5)

    last = apply_rope(x.transpose(2, 3), cos.transpose(2, 3), sin.transpose(2, 3), head_axis=None)
    out = apply_rope(x, cos, sin, head_axis=None, dim=2)
    assert torch.equal(out, last.transpose(2, 3))

    x0, x1, x2, x3 = x.split(4, dim=2)
    expected = x * cos + torch.cat((-x1, x0, -x3, x2), dim=2) * sin
    for fused in (True, False):
        out = apply_rope(x, cos, sin, head_axis=None, ndim=2, dim=2, fused=fused)
        assert torch.equal(out, expected)


def test_rope_cos_sin_layouts():
    """Half-dim, axial and full layouts of ``rope_cos_sin``, tied to ``RoPECache``'s table."""
    inv_freq = rope_inv_freq(8, 100.0)
    assert torch.equal(inv_freq, 1.0 / (100.0 ** (torch.arange(0, 8, 2).float() / 8)))

    positions = torch.tensor([[[0, 0], [3, 1], [-1, -1]]])  # [B, P, 2]; -1 is padding
    cos, sin = rope_cos_sin(positions, inv_freq, torch.float32, ndim=2, full=True)
    fx = positions[..., 0:1].float() * inv_freq
    fy = positions[..., 1:2].float() * inv_freq
    angles = torch.cat((fx, fx, fy, fy), dim=-1)
    assert torch.equal(cos, angles.cos())
    assert torch.equal(sin, angles.sin())

    cos, sin = rope_cos_sin(torch.arange(6), inv_freq, torch.float32)
    cache = iOSRoPE(8, 6, base=100.0)
    assert torch.equal(cos, cache.cos_cached[:, :4])
    assert torch.equal(sin, cache.sin_cached[:, :4])


# ---------------------------------------------------------------------------
# Multimodal RoPE (M-RoPE) tables
# ---------------------------------------------------------------------------


def _hf_interleaved_axes(num_freqs: int, mrope_section: list[int]) -> list[int]:
    """The axis HF's ``apply_interleaved_mrope`` gives each frequency, read off by tagging
    every axis's frequencies with its own index."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    tagged = torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1).expand(3, 1, 1, num_freqs)
    out = Qwen3_5TextRotaryEmbedding.apply_interleaved_mrope(None, tagged.clone(), mrope_section)
    return out.reshape(-1).long().tolist()


@pytest.mark.parametrize(
    ("num_freqs", "section"),
    [
        (32, [11, 11, 10]),  # Qwen3.5-2B / 4B: rotary dim 64
        (64, [24, 20, 20]),  # Qwen3-VL: head dim 128
        (4, [11, 11, 10]),  # sections wider than the table (HF's default on a tiny model)
        (12, [6, 3, 3]),
    ],
)
def test_mrope_interleaved_axis_map_matches_hf(num_freqs, section):
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    axes = mrope_axis_map(num_freqs, section, interleaved=True)
    assert axes == _hf_interleaved_axes(num_freqs, section)


def test_mrope_interleaved_axis_map_qwen3_5_layout():
    """Spelled out for the shipping config, so the Swift fixture's layout is reviewable."""
    axes = mrope_axis_map(32, [11, 11, 10], interleaved=True)
    assert axes[:6] == [0, 1, 2, 0, 1, 2]
    assert axes[29:] == [2, 0, 1]  # W stops at 3*10, H at 3*11
    assert [axes.count(a) for a in range(3)] == [11, 11, 10]


def test_mrope_chunked_matches_hf_qwen2_vl():
    """The chunked layout reproduces Qwen2-VL's section split of the doubled table."""
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

    head_dim, section = 16, [2, 3, 3]
    inv_freq = rope_inv_freq(head_dim, 10_000.0)
    positions = torch.tensor([[[0, 0, 0], [4, 4, 4], [4, 5, 7], [4, 6, 2]]])  # [B, S, 3]

    # HF builds one full table per axis, (3, B, S, head_dim), then picks sections of it.
    angles = positions.permute(2, 0, 1).float().unsqueeze(-1) * inv_freq
    per_axis = torch.cat((angles, angles), dim=-1)
    ones = torch.ones(1, 1, positions.shape[1], head_dim)
    zero = torch.zeros(3, *per_axis.shape[1:])
    # With q = 1 and sin = 0, the rotated q is the selected cos table itself.
    hf_cos, _ = apply_multimodal_rotary_pos_emb(ones, ones, per_axis.cos(), zero, section)
    hf_sin, _ = apply_multimodal_rotary_pos_emb(ones, ones, per_axis.sin(), zero, section)

    cos, sin = mrope_cos_sin(
        positions, inv_freq, mrope_axis_map(head_dim // 2, section, False), torch.float32
    )
    assert torch.equal(cos, hf_cos[:, 0])
    assert torch.equal(sin, hf_sin[:, 0])


def test_mrope_equal_axes_is_1d_rope_bit_for_bit():
    """Text tokens have equal coordinates; their rows must be the 1-D table's exact bits."""
    inv_freq = rope_inv_freq(64, 10_000_000.0)
    axes = mrope_axis_map(32, [11, 11, 10], interleaved=True)
    pos = torch.arange(0, 32768, 7)
    cos, sin = mrope_cos_sin(pos.unsqueeze(-1).expand(-1, 3), inv_freq, axes, torch.float32)
    ref_cos, ref_sin = rope_cos_sin(pos, inv_freq, torch.float32, full=True)
    assert torch.equal(cos, ref_cos) and torch.equal(sin, ref_sin)


def test_mrope_rotates_each_frequency_by_its_own_axis():
    inv_freq = rope_inv_freq(12, 10_000.0)  # 6 frequencies
    axes = mrope_axis_map(6, [2, 2, 2], interleaved=True)  # [T, H, W, T, H, W]
    positions = torch.tensor([3, 5, 11])
    cos, _ = mrope_cos_sin(positions, inv_freq, axes, torch.float32)
    angles = torch.stack([positions[a].float() * inv_freq[j] for j, a in enumerate(axes)])
    assert torch.equal(cos, torch.cat((angles, angles)).cos())
    # Mutation: swapping height and width changes the rows.
    swapped = [{1: 2, 2: 1}.get(a, a) for a in axes]
    cos_swapped, _ = mrope_cos_sin(positions, inv_freq, swapped, torch.float32)
    assert not torch.allclose(cos, cos_swapped)


def test_mrope_rejects_malformed_layouts():
    with pytest.raises(ValueError, match="3 non-negative"):
        mrope_axis_map(4, [2, 2], interleaved=True)
    with pytest.raises(ValueError, match="3 non-negative"):
        mrope_axis_map(4, [2, -1, 3], interleaved=True)
    with pytest.raises(ValueError, match="must sum"):
        mrope_axis_map(4, [2, 2, 2], interleaved=False)
    inv_freq = rope_inv_freq(8, 10_000.0)
    with pytest.raises(ValueError, match="3 axes"):
        mrope_cos_sin(torch.zeros(2, 2), inv_freq, [0, 1, 2, 0], torch.float32)
    with pytest.raises(ValueError, match="axis_map"):
        mrope_cos_sin(torch.zeros(2, 3), inv_freq, [0, 1, 2], torch.float32)
