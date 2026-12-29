# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for per-row palettization (one look-up table per weight row)."""

import torch

from coreai_models.primitives.ios.quantization import (
    BlockedPalettizedLinear,
    PalettizedConv1x1,
    PalettizedLinear,
    kmeans_palettize_rows,
)


class TestRowPalettization:
    """kmeans_palettize_rows and the palettized layers against their dense weights."""

    def test_palettized_rows(self):
        torch.manual_seed(0)
        w = torch.randn(32, 128)
        indices, lut = kmeans_palettize_rows(w, nbits=4)
        assert int(indices.max()) <= 15
        assert torch.all(lut[:, 1:] >= lut[:, :-1])
        approx = lut.float().gather(1, indices.long())
        assert ((approx - w).norm() / w.norm()) < 0.15
        conv = PalettizedConv1x1.from_weight(w[:, :, None, None])
        linear = PalettizedLinear.from_weight(w)
        x = torch.randn(1, 128, 1, 3).half()
        assert torch.equal(conv.weight()[:, :, 0, 0], approx.half())
        torch.testing.assert_close(
            conv(x), torch.nn.functional.conv2d(x, approx.half()[:, :, None, None])
        )
        torch.testing.assert_close(linear(x[0, :, 0].T), x[0, :, 0].T @ approx.half().T)

    def test_blocked_linear_concatenates_its_blocks(self):
        torch.manual_seed(1)
        w = torch.randn(40, 64)
        blocked = BlockedPalettizedLinear.from_weight(w, nbits=4, block_rows=16)
        assert [b.indices.shape[0] for b in blocked.blocks] == [16, 16, 8]
        parts = [PalettizedLinear.from_weight(w[i : i + 16]).weight() for i in (0, 16, 32)]
        whole = torch.cat(parts)
        assert torch.equal(blocked.weight(), whole)
        x = torch.randn(3, 64).half()
        torch.testing.assert_close(blocked(x), x @ whole.T)

    def test_constant_rows_keep_their_value(self):
        w = torch.full((4, 32), 0.25)
        indices, lut = kmeans_palettize_rows(w, nbits=2)
        assert torch.equal(lut.float().gather(1, indices.long()), w)
