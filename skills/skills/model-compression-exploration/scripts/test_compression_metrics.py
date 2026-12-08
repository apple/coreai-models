# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Unit tests for the pure-math compression helpers.

Run from this directory: ``python3 -m pytest test_compression_metrics.py -q``.
These cover the coreai-opt-independent helpers only, so they need torch but
no prepared model and no checkpoint downloads.
"""

from __future__ import annotations

import pytest
from torch import nn

from compression_metrics import (
    LayerSpec,
    check_divisibility,
    compression_ratio,
    compute_average_bitwidth,
    compute_compressed_size_mb,
    fp16_baseline_mb,
)


def _toy_model() -> nn.Module:
    # LayerNorm's weight is 1-D and used to crash check_divisibility with
    # IndexError on axis=1; it is not a type coreai-opt compresses, so it
    # must never be flagged at all.
    return nn.Sequential(nn.Linear(64, 48), nn.LayerNorm(48), nn.Linear(48, 10))


class TestCheckDivisibility:
    def test_skips_one_dimensional_weights(self):
        # axis=1 on a model containing LayerNorm must not raise.
        result = check_divisibility(_toy_model(), axis=1, block_size=32)
        # Linear(64->48): shape[1] == 64, divisible by 32.
        # Linear(48->10): shape[1] == 48, not divisible by 32.
        assert list(result.values()) == [(48, 32)]

    def test_reports_offending_dims_along_axis_0(self):
        result = check_divisibility(_toy_model(), axis=0, block_size=16)
        # Out-features: 48 % 16 == 0, 10 % 16 != 0; the norm is not a
        # compressible type and is not checked.
        assert list(result.values()) == [(10, 16)]

    def test_norms_are_never_flagged(self):
        # coreai-opt never palettizes or block-quantizes norms, so an
        # indivisible norm weight cannot cause a silently skipped layer
        # and must not appear in the report.
        model = nn.Sequential(nn.LayerNorm(60))
        assert check_divisibility(model, axis=0, block_size=8) == {}

    def test_conv_transpose_explicit_axis_is_a_raw_tensor_dim(self):
        # coreai-opt uses an explicit axis as-is, even for ConvTranspose
        # (weight stored as (in, out, *kernel)). With the palettizer
        # presets' axis=0 and group 8, ConvTranspose2d(12, 64, 3) is
        # skipped on dim 0 (12) and ConvTranspose2d(64, 12, 3) is not.
        skipped = nn.Sequential(nn.ConvTranspose2d(12, 64, 3))
        assert list(check_divisibility(skipped, axis=0, block_size=8).values()) == [
            (12, 8)
        ]
        cleared = nn.Sequential(nn.ConvTranspose2d(64, 12, 3))
        assert check_divisibility(cleared, axis=0, block_size=8) == {}

    def test_axis_none_uses_each_ops_output_channel_dim(self):
        # axis=None is the only case coreai-opt resolves per op: dim 1
        # (out_channels) for ConvTranspose, dim 0 for everything else.
        conv_t = nn.Sequential(nn.ConvTranspose2d(64, 12, 3))
        assert list(check_divisibility(conv_t, axis=None, block_size=8).values()) == [
            (12, 8)
        ]
        linear = nn.Sequential(nn.Linear(64, 12))
        assert list(check_divisibility(linear, axis=None, block_size=8).values()) == [
            (12, 8)
        ]

    def test_embedding_is_checked(self):
        model = nn.Sequential(nn.Embedding(100, 32))
        result = check_divisibility(model, axis=0, block_size=8)
        assert list(result.values()) == [(100, 8)]

    def test_all_divisible_returns_empty(self):
        model = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64))
        assert check_divisibility(model, axis=1, block_size=32) == {}

    def test_negative_axis_in_range_is_honored(self):
        model = nn.Sequential(nn.Linear(48, 10))
        result = check_divisibility(model, axis=-1, block_size=32)
        assert list(result.values()) == [(48, 32)]


class TestPureMathHelpers:
    def test_fp16_baseline_counts_all_parameters(self):
        model = nn.Linear(64, 48)  # 64*48 weights + 48 biases
        expected_mb = (64 * 48 + 48) * 2 / (1024 * 1024)
        assert abs(fp16_baseline_mb(model) - expected_mb) < 1e-9

    def test_uncompressed_spec_has_no_overhead(self):
        spec = LayerSpec(name="fc", weight_shape=(64, 48), n_bits=16)
        expected_mb = 64 * 48 * 2 / (1024 * 1024)
        assert abs(compute_compressed_size_mb([spec]) - expected_mb) < 1e-9

    def test_average_bitwidth_is_weighted_by_numel(self):
        specs = [
            LayerSpec(name="a", weight_shape=(10, 10), n_bits=4),
            LayerSpec(name="b", weight_shape=(30, 10), n_bits=16),
        ]
        # (100*4 + 300*16) / 400 = 13.0
        assert abs(compute_average_bitwidth(specs) - 13.0) < 1e-9

    def test_per_block_linear_has_one_scale_per_block(self):
        # (96, 64), blocks of 32 along axis 1: 96 * 2 fp16 scales.
        spec = LayerSpec(
            name="fc",
            weight_shape=(96, 64),
            n_bits=4,
            granularity="per_block",
            axis=1,
            block_size=32,
        )
        expected_bits = 96 * 64 * 4 + 96 * 2 * 16
        expected_mb = expected_bits / 8 / (1024 * 1024)
        assert abs(compute_compressed_size_mb([spec]) - expected_mb) < 1e-12

    def test_per_block_conv_blocks_span_the_kernel(self):
        # coreai-opt's single-axis per-block weight mode collapses only the
        # two channel axes; the kernel dims stay whole, so each block covers
        # the full kernel. Conv2d(64, 128, 3) with w4_per_block(32) resolves
        # to axis 1 and stores a (128, 2, 1, 1) scale: 256 scales, not
        # 256 * 3 * 3.
        spec = LayerSpec(
            name="conv",
            weight_shape=(128, 64, 3, 3),
            n_bits=4,
            granularity="per_block",
            axis=1,
            block_size=32,
        )
        expected_bits = 128 * 64 * 3 * 3 * 4 + 128 * 2 * 16
        expected_mb = expected_bits / 8 / (1024 * 1024)
        assert abs(compute_compressed_size_mb([spec]) - expected_mb) < 1e-12

    def test_per_block_conv_axis_0_and_negative_axis(self):
        # axis=0: (128 / 32) * 64 scales. axis=-3 is the same dim as axis=1.
        axis_0 = LayerSpec(
            name="conv",
            weight_shape=(128, 64, 3, 3),
            n_bits=4,
            granularity="per_block",
            axis=0,
            block_size=32,
        )
        axis_neg = LayerSpec(
            name="conv",
            weight_shape=(128, 64, 3, 3),
            n_bits=4,
            granularity="per_block",
            axis=-3,
            block_size=32,
        )
        weight_bits = 128 * 64 * 3 * 3 * 4
        axis_0_mb = (weight_bits + 4 * 64 * 16) / 8 / (1024 * 1024)
        axis_neg_mb = (weight_bits + 128 * 2 * 16) / 8 / (1024 * 1024)
        assert abs(compute_compressed_size_mb([axis_0]) - axis_0_mb) < 1e-12
        assert abs(compute_compressed_size_mb([axis_neg]) - axis_neg_mb) < 1e-12

    @pytest.mark.parametrize("axis", [4, -5])
    def test_per_block_out_of_range_axis_raises(self, axis):
        # A 4-D weight only has axes -4..3; anything else must raise rather
        # than wrap around onto a valid axis.
        spec = LayerSpec(
            name="conv",
            weight_shape=(128, 64, 3, 3),
            n_bits=4,
            granularity="per_block",
            axis=axis,
            block_size=32,
        )
        with pytest.raises(IndexError):
            compute_compressed_size_mb([spec])

    def test_compression_ratio(self):
        assert abs(compression_ratio(100.0, 25.0) - 4.0) < 1e-9

    def test_torch_tensor_guard_ignores_non_tensor_weight(self):
        # A compressible type whose weight is not a tensor (e.g. swapped
        # out by an export wrapper) must be skipped, not crash the check.
        model = nn.Sequential(nn.Linear(32, 30))
        del model[0].weight
        model[0].weight = "not-a-tensor"
        assert check_divisibility(model, axis=1, block_size=32) == {}
