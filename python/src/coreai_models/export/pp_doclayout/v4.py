# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export PP-DocLayoutV4 at its native 800 × 800 processor resolution."""

import coreai_torch
import torch
from transformers import AutoModelForObjectDetection

from coreai_models.export.metadata import build_aimodel_metadata

from .transformer import grid_sampler_bilinear_zeros_align_false_height_tiled

MODEL_ID = "PaddlePaddle/PP-DocLayoutV4_safetensors"
REVISION = "129c3f7aa406953441d56d443ac6883733d69f24"
OUTPUT_NAMES = [
    "logits",
    "pred_boxes",
    "relative_order_logits",
    "successor_order_logits",
    "warp_params",
]


class LayoutDetector(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values)
        return (
            out.logits,
            out.pred_boxes,
            out.relative_order_logits,
            out.successor_order_logits,
            out.warp_params,
        )


def bilinear_sample(image, grid, interpolation_mode, padding_mode, align_corners):
    if (interpolation_mode, padding_mode, align_corners) != (0, 0, False):
        raise ValueError("Expected bilinear sampling with zero padding and align_corners=False")
    return grid_sampler_bilinear_zeros_align_false_height_tiled(image, grid)


def _rewrite_cpu_attention_weights(program, expected_layers):
    # In CPU specialization the two parallel projections can share packed rows.
    # Express normalization with reductions to preserve the attention row stride.
    graph = program.graph
    rewritten = 0
    for node in list(graph.nodes):
        if node.target != torch.ops.aten.softmax.int or node.args[1] != -1:
            continue
        modules = node.meta.get("nn_module_stack", {}).values()
        if not any(path.endswith(".encoder_attn") for path, _ in modules):
            continue
        logits = node.args[0]
        with graph.inserting_before(node):
            maximum = graph.call_function(torch.ops.aten.amax.default, (logits, [-1], True))
            shifted = graph.call_function(torch.ops.aten.sub.Tensor, (logits, maximum))
            weights = graph.call_function(torch.ops.aten.exp.default, (shifted,))
            total = graph.call_function(torch.ops.aten.sum.dim_IntList, (weights, [-1], True))
            normalized = graph.call_function(torch.ops.aten.div.Tensor, (weights, total))
        node.replace_all_uses_with(normalized)
        graph.erase_node(node)
        rewritten += 1
    if rewritten != expected_layers:
        raise ValueError(
            f"Expected {expected_layers} cross-attention softmax ops, found {rewritten}"
        )
    graph.lint()
    program.graph_module.recompile()


def export_v4_cpu(output, *, mode):
    export_v4(output, mode=mode, cpu_only=True)


def export_v4(output, *, mode, cpu_only=False):
    detector = (
        AutoModelForObjectDetection.from_pretrained(
            MODEL_ID, revision=REVISION, attn_implementation="eager", use_kernels=False
        )
        .eval()
        .half()
    )
    # Input resolution is fixed. Keeping anchor generation outside the graph
    # also avoids boolean multiplication during Core AI specialization.
    core = detector.model
    core.config.anchor_image_size = [800, 800]
    anchors, valid = core.generate_anchors(dtype=torch.float16)
    core.register_buffer("anchors", anchors)
    core.register_buffer("valid_mask", valid)
    example = torch.zeros(1, 3, 800, 800, dtype=torch.float16)
    program = torch.export.export(LayoutDetector(detector).eval(), (example,), strict=False)
    if cpu_only:
        _rewrite_cpu_attention_weights(program, len(core.decoder.layers))
    table = dict(coreai_torch.get_decomp_table())
    table[torch.ops.aten.grid_sampler_2d.default] = bilinear_sample
    table[torch.ops.aten.remainder.Scalar] = lambda x, divisor: (
        x - torch.floor(x / divisor) * divisor
    )
    converter = coreai_torch.TorchConverter(mode=mode)
    converter.add_exported_program(
        program.run_decompositions(table), input_names=["pixel_values"], output_names=OUTPUT_NAMES
    )
    converter.to_coreai().save_asset(
        output / ("layout_cpu_fp16.aimodel" if cpu_only else "layout_fp16.aimodel"),
        build_aimodel_metadata(MODEL_ID),
    )
