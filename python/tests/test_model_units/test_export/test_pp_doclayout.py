# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import torch
from torch.nn import functional as F
from transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3 import mask_to_box_coordinate

from coreai_models.export.pp_doclayout.query import MaskToBoxPureFP16
from coreai_models.export.pp_doclayout.transformer import (
    grid_sampler_bilinear_zeros_align_false_height_tiled,
)


def test_mask_boxes_match_checkpoint_for_empty_and_edge_regions():
    logits = torch.zeros(1, 3, 200, 200, dtype=torch.float16)
    logits[0, 1, 0, -1] = 2**-24
    logits[0, 2, 15:200, :32] = 1
    expected = mask_to_box_coordinate(logits > 0, torch.float16)
    torch.testing.assert_close(MaskToBoxPureFP16()(logits), expected, rtol=0, atol=0)


def test_deformable_sampling_matches_grid_sample_across_tiles():
    features = torch.arange(27 * 8, dtype=torch.float32).reshape(1, 1, 27, 8)
    # Includes out-of-bounds coordinates and a point between rows 24 and 25.
    grid = torch.tensor([[[[-1.2, -1.0], [0.1, 23 / 27], [1, 1], [0.25, 0]]]])
    expected = F.grid_sample(features, grid, align_corners=False)
    actual = grid_sampler_bilinear_zeros_align_false_height_tiled(features, grid)
    torch.testing.assert_close(actual, expected)


def test_v4_preserves_both_order_heads_and_page_geometry():
    from types import SimpleNamespace

    from coreai_models.export.pp_doclayout.v4 import OUTPUT_NAMES, LayoutDetector

    class StubDetector(torch.nn.Module):
        def forward(self, pixel_values):
            return SimpleNamespace(
                **{name: pixel_values + i for i, name in enumerate(OUTPUT_NAMES)}
            )

    outputs = LayoutDetector(StubDetector())(torch.tensor(0))
    assert [value.item() for value in outputs] == list(range(5))


def test_v4_cpu_rewrites_only_cross_attention():
    from coreai_models.export.pp_doclayout.v4 import _rewrite_cpu_attention_weights

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Module()
            self.layer.encoder_attn = torch.nn.Softmax(dim=-1)
            self.self_attn = torch.nn.Softmax(dim=-1)

        def forward(self, x):
            return self.layer.encoder_attn(x), self.self_attn(x)

    x = torch.randn(1, 4, 8, 12)
    program = torch.export.export(Decoder(), (x,), strict=False)
    _rewrite_cpu_attention_weights(program, expected_layers=1)
    assert sum(node.target == torch.ops.aten.softmax.int for node in program.graph.nodes) == 1
    for out in program.module()(x):
        torch.testing.assert_close(out, x.softmax(-1))
