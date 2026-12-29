# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for per-row palettization (one look-up table per weight row)."""

import pytest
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

    def test_chunked_clustering_matches_one_chunk(self):
        """Rows are clustered ``chunk_rows`` at a time; 20 rows in chunks of 8 leave a partial
        last chunk, and every chunk lands at its own rows."""
        torch.manual_seed(2)
        w = torch.randn(20, 48) * torch.linspace(0.1, 2.0, 20).unsqueeze(1)
        indices, lut = kmeans_palettize_rows(w, nbits=4, chunk_rows=8)
        whole_indices, whole_lut = kmeans_palettize_rows(w, nbits=4, chunk_rows=w.shape[0])
        assert torch.equal(indices, whole_indices)
        assert torch.equal(lut, whole_lut)

    @pytest.mark.parametrize("layer", [PalettizedLinear, PalettizedConv1x1])
    def test_eager_weight_follows_in_place_buffer_writes(self, layer):
        """The eager dense-weight cache is recomputed after ``load_state_dict`` or ``copy_``
        write new values into the same buffers."""
        torch.manual_seed(3)
        w1, w2 = torch.randn(16, 32), torch.randn(16, 32)
        shape = (16, 32) if layer is PalettizedLinear else (16, 32, 1, 1)
        module = layer.from_weight(w1.reshape(shape))
        other = layer.from_weight(w2.reshape(shape))
        x = (torch.randn(1, 32, 1, 2) if layer is PalettizedConv1x1 else torch.randn(2, 32)).half()
        before = module(x)
        assert torch.equal(module.weight(), layer.from_weight(w1.reshape(shape)).weight())
        lut_ptr = module.lut.data_ptr()
        module.load_state_dict(other.state_dict())
        assert module.lut.data_ptr() == lut_ptr  # the same storage, new values
        assert torch.equal(module.weight(), other.weight())
        torch.testing.assert_close(module(x), other(x), rtol=0, atol=0)
        assert not torch.equal(module(x), before)
        with torch.no_grad():
            module.lut.mul_(2)
        assert torch.equal(module.weight(), other.weight() * 2)
