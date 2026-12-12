# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export the detector as three FP16 Core AI assets."""

from __future__ import annotations

import copy
from pathlib import Path

import coreai_torch
import torch
import torch.nn as nn

from coreai_models.export.metadata import build_aimodel_metadata

from . import query, stages, transformer

DTYPE = stages.DTYPE
NUM_QUERIES = stages.NUM_QUERIES
D_MODEL = stages.D_MODEL
ENCODER_SEQUENCE_LENGTH = stages.ENCODER_SEQUENCE_LENGTH
MASK_HEIGHT = stages.MASK_HEIGHT
MASK_WIDTH = stages.MASK_WIDTH
FRONTEND_NAME = "layout_frontend_fp16.aimodel"
QUERY_NAME = "layout_query_lookup_raw_reference_fp16.aimodel"
DECODER_NAME = "layout_decoder_fp16.aimodel"


class ReferenceOddsCoreAI(nn.Module):
    def forward(self, reference_points: torch.Tensor):
        x = torch.clamp(reference_points, min=0.0, max=1.0)
        x1 = torch.clamp(x, min=1e-05)
        x2 = torch.clamp(1.0 - x, min=1e-05)
        return x1 / x2


class ReferenceLogOnlyCoreAI(nn.Module):
    def forward(self, odds: torch.Tensor):
        return torch.log(odds)


class ReferenceAddSigmoidCoreAI(nn.Module):
    def forward(self, predicted_corners: torch.Tensor, reference_logits: torch.Tensor):
        return torch.sigmoid(predicted_corners + reference_logits)


class DecoderFFNCoreAI(nn.Module):
    def __init__(self, layout_model, layer_index: int):
        super().__init__()
        layer = layout_model.decoder.layers[layer_index]
        self.mlp = copy.deepcopy(layer.mlp)
        self.norm = copy.deepcopy(layer.final_layer_norm)
        self.bbox_embed = copy.deepcopy(layout_model.decoder.bbox_embed)

    def forward(self, hidden_bc1s: torch.Tensor):
        residual = hidden_bc1s
        hidden_bc1s = self.mlp(hidden_bc1s)
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.norm(hidden_bc1s)
        hidden_states = transformer.bc1s_to_bsc(hidden_bc1s)
        predicted_corners = self.bbox_embed(hidden_states)
        return (hidden_states, predicted_corners)


def export_program(model, args):
    program = torch.export.export(model, args, strict=False)

    # The static feature pyramid upsamples its two lateral maps by exactly 2.
    # Express this as repeats to preserve nearest-neighbor pixels on device.
    def nearest_2x(input, output_size=None, scale_factors=None):
        if output_size is not None or tuple(scale_factors or ()) != (2.0, 2.0):
            raise ValueError("Expected a static 2x feature pyramid upsample")
        return input.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)

    table = dict(coreai_torch.get_decomp_table())
    table[torch.ops.aten.upsample_nearest2d.vec] = nearest_2x
    program = program.run_decompositions(table)
    return transformer.remove_post_decomposition_any(program).run_decompositions(table)


def add_clean_function(converter, *, name, model, args, input_names, output_names):
    converter.add_exported_program(
        export_program(model, args),
        entrypoint_name=name,
        input_names=input_names,
        output_names=output_names,
    )


def export_frontend(output_dir: Path, *, mode: coreai_torch.TorchConverter.Mode) -> Path:
    output = output_dir / FRONTEND_NAME
    layout_model = query.prepare_model()
    backbone = stages.LayoutBackboneCoreAI(layout_model).half().eval()
    neck = stages.LayoutNeckCoreAI(layout_model).half().eval()
    query_scores = query.LayoutQueryScoresCoreAI(layout_model).half().eval()
    heads = stages.LayoutFinalHeadsCoreAI(layout_model).half().eval()
    reference_odds = ReferenceOddsCoreAI().half().eval()
    reference_log = ReferenceLogOnlyCoreAI().half().eval()
    reference_add = ReferenceAddSigmoidCoreAI().half().eval()
    pixel_values = torch.zeros(1, 3, 800, 800, dtype=DTYPE)
    with torch.no_grad():
        features = tuple(tensor.detach().contiguous() for tensor in backbone(pixel_values))
        encoder_hidden_states, _mask_feat = neck(*features)
        encoder_hidden_states = encoder_hidden_states.detach().contiguous()
    reference_points = torch.full((1, NUM_QUERIES, 4), 0.5, dtype=DTYPE)
    predicted_corners = torch.zeros(1, NUM_QUERIES, 4, dtype=DTYPE)
    reference_logits = torch.zeros(1, NUM_QUERIES, 4, dtype=DTYPE)
    hidden_states = torch.zeros(1, NUM_QUERIES, D_MODEL, dtype=DTYPE)
    converter = coreai_torch.TorchConverter(mode=mode)
    add_clean_function(
        converter,
        name="backbone",
        model=backbone,
        args=(pixel_values,),
        input_names=["pixel_values"],
        output_names=["feature0", "feature1", "feature2", "feature3"],
    )
    add_clean_function(
        converter,
        name="neck",
        model=neck,
        args=features,
        input_names=["feature0", "feature1", "feature2", "feature3"],
        output_names=["encoder_hidden_states", "mask_feat"],
    )
    add_clean_function(
        converter,
        name="query_scores",
        model=query_scores,
        args=(encoder_hidden_states,),
        input_names=["encoder_hidden_states"],
        output_names=["scores"],
    )
    add_clean_function(
        converter,
        name="reference_odds",
        model=reference_odds,
        args=(reference_points,),
        input_names=["reference_points"],
        output_names=["odds"],
    )
    add_clean_function(
        converter,
        name="reference_log_only",
        model=reference_log,
        args=(reference_points,),
        input_names=["odds"],
        output_names=["reference_logits"],
    )
    add_clean_function(
        converter,
        name="reference_add_sigmoid",
        model=reference_add,
        args=(predicted_corners, reference_logits),
        input_names=["predicted_corners", "reference_logits"],
        output_names=["next_reference_points"],
    )
    add_clean_function(
        converter,
        name="heads",
        model=heads,
        args=(hidden_states, reference_points),
        input_names=["hidden_states", "reference_points"],
        output_names=["layout_logits", "layout_boxes", "layout_order_logits"],
    )
    program = converter.to_coreai()
    program.save_asset(output, build_aimodel_metadata(transformer.MODEL_ID))
    return output


def export_query(output_dir: Path, *, mode: coreai_torch.TorchConverter.Mode) -> Path:
    output = output_dir / QUERY_NAME
    layout_model = query.prepare_model()
    query_lookup = query.LayoutQueryLookupReferenceCoreAI(layout_model).half().eval()
    dummy_hidden = torch.zeros(1, NUM_QUERIES, D_MODEL, dtype=DTYPE)
    with torch.no_grad():
        mask_dim = int(
            layout_model.mask_query_head(layout_model.decoder_norm(dummy_hidden)).shape[-1]
        )
    encoder_hidden_states = torch.zeros(1, ENCODER_SEQUENCE_LENGTH, D_MODEL, dtype=DTYPE)
    topk_indices = torch.zeros(1, NUM_QUERIES, dtype=torch.int32)
    mask_feat = torch.zeros(1, mask_dim, MASK_HEIGHT, MASK_WIDTH, dtype=DTYPE)
    exported_program = export_program(
        query_lookup, (encoder_hidden_states, topk_indices, mask_feat)
    )
    converter = coreai_torch.TorchConverter(mode=mode)
    converter.add_exported_program(
        exported_program,
        input_names=["encoder_hidden_states", "topk_indices", "mask_feat"],
        output_names=["hidden_states", "raw_reference_points"],
    )
    program = converter.to_coreai()
    program.save_asset(output, build_aimodel_metadata(transformer.MODEL_ID))
    return output


def export_decoder(output_dir: Path, *, mode: coreai_torch.TorchConverter.Mode) -> Path:
    output = output_dir / DECODER_NAME
    layout_model = query.prepare_model()
    hidden_states = torch.zeros(1, NUM_QUERIES, D_MODEL, dtype=DTYPE)
    hidden_bc1s = torch.zeros(1, D_MODEL, 1, NUM_QUERIES, dtype=DTYPE)
    position_bc1s = torch.zeros_like(hidden_bc1s)
    reference_points = torch.full((1, NUM_QUERIES, 4), 0.5, dtype=DTYPE)
    encoder_hidden_states = torch.zeros(1, ENCODER_SEQUENCE_LENGTH, D_MODEL, dtype=DTYPE)
    converter = coreai_torch.TorchConverter(mode=mode)
    for index in range(6):
        stage = stages.DecoderSelfStageCoreAI(layout_model, index).half().eval()
        add_clean_function(
            converter,
            name=f"self{index}",
            model=stage,
            args=(hidden_states, reference_points),
            input_names=["hidden_states", "reference_points"],
            output_names=["hidden_bc1s", "position_bc1s"],
        )
    for index in range(6):
        stage = stages.DecoderCrossStageCoreAI(layout_model, index).half().eval()
        add_clean_function(
            converter,
            name=f"cross{index}",
            model=stage,
            args=(encoder_hidden_states, hidden_bc1s, position_bc1s, reference_points),
            input_names=[
                "encoder_hidden_states",
                "hidden_bc1s",
                "position_bc1s",
                "reference_points",
            ],
            output_names=["hidden_bc1s"],
        )
    for index in range(6):
        stage = DecoderFFNCoreAI(layout_model, index).half().eval()
        add_clean_function(
            converter,
            name=f"ffn{index}",
            model=stage,
            args=(hidden_bc1s,),
            input_names=["hidden_bc1s"],
            output_names=["hidden_states", "predicted_corners"],
        )
    program = converter.to_coreai()
    program.save_asset(output, build_aimodel_metadata(transformer.MODEL_ID))
    return output
