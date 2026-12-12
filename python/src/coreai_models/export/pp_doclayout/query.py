# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Encoder proposal scores, query lookup, and mask-derived reference boxes."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from transformers import AutoModelForObjectDetection

from . import stages, transformer

MODEL_ID = stages.MODEL_ID
DTYPE = stages.DTYPE
NUM_QUERIES = stages.NUM_QUERIES
MASK_HEIGHT = stages.MASK_HEIGHT
MASK_WIDTH = stages.MASK_WIDTH


def fp16_positive_indicator(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=0.0, max=1.0)
    x = torch.clamp(x * 256.0, min=0.0, max=1.0)
    x = torch.clamp(x * 256.0, min=0.0, max=1.0)
    x = torch.clamp(x * 256.0, min=0.0, max=1.0)
    return x


class MaskToBoxPureFP16(nn.Module):
    def __init__(self):
        super().__init__()
        x = torch.arange(MASK_WIDTH, dtype=DTYPE)
        y = torch.arange(MASK_HEIGHT, dtype=DTYPE)
        self.register_buffer("x_plus_one", (x + 1.0).reshape(1, 1, MASK_WIDTH), persistent=False)
        self.register_buffer("y_plus_one", (y + 1.0).reshape(1, 1, MASK_HEIGHT), persistent=False)
        self.register_buffer(
            "x_reverse", (float(MASK_WIDTH) - x).reshape(1, 1, MASK_WIDTH), persistent=False
        )
        self.register_buffer(
            "y_reverse", (float(MASK_HEIGHT) - y).reshape(1, 1, MASK_HEIGHT), persistent=False
        )
        self.register_buffer(
            "width_scalar", torch.tensor(float(MASK_WIDTH), dtype=DTYPE), persistent=False
        )
        self.register_buffer(
            "height_scalar", torch.tensor(float(MASK_HEIGHT), dtype=DTYPE), persistent=False
        )
        self.register_buffer("half_scalar", torch.tensor(0.5, dtype=DTYPE), persistent=False)
        self.register_buffer(
            "normalizer",
            torch.tensor([MASK_WIDTH, MASK_HEIGHT, MASK_WIDTH, MASK_HEIGHT], dtype=DTYPE),
            persistent=False,
        )

    def forward(self, enc_masks: torch.Tensor):
        mask = fp16_positive_indicator(enc_masks)
        x_present = mask.amax(dim=-2)
        y_present = mask.amax(dim=-1)
        non_empty = x_present.amax(dim=-1)
        x_max = (x_present * self.x_plus_one).amax(dim=-1)
        y_max = (y_present * self.y_plus_one).amax(dim=-1)
        x_min = self.width_scalar - (x_present * self.x_reverse).amax(dim=-1)
        y_min = self.height_scalar - (y_present * self.y_reverse).amax(dim=-1)
        x_min = x_min * non_empty
        y_min = y_min * non_empty
        bbox = torch.stack((x_min, y_min, x_max, y_max), dim=-1)
        bbox = bbox / self.normalizer
        x0, y0, x1, y1 = bbox.unbind(dim=-1)
        cx = (x0 + x1) * self.half_scalar
        cy = (y0 + y1) * self.half_scalar
        w = x1 - x0
        h = y1 - y0
        return torch.stack((cx, cy, w, h), dim=-1)


class LayoutQueryScoresCoreAI(nn.Module):
    def __init__(self, layout_model):
        super().__init__()
        self.enc_output = copy.deepcopy(layout_model.enc_output)
        self.enc_score_head = copy.deepcopy(layout_model.enc_score_head)
        self.register_buffer(
            "valid_mask", layout_model.valid_mask.detach().clone().to(DTYPE), persistent=False
        )

    def forward(self, encoder_hidden_states: torch.Tensor):
        memory = self.valid_mask * encoder_hidden_states
        output_memory = self.enc_output(memory)
        enc_class = self.enc_score_head(output_memory)
        scores = enc_class.max(dim=-1).values
        return scores


class LayoutQueryLookupReferenceCoreAI(nn.Module):
    def __init__(self, layout_model):
        super().__init__()
        self.enc_output = copy.deepcopy(layout_model.enc_output)
        self.decoder_norm = copy.deepcopy(layout_model.decoder_norm)
        self.mask_query_head = copy.deepcopy(layout_model.mask_query_head)
        self.mask_to_box = MaskToBoxPureFP16()
        self.register_buffer(
            "valid_mask", layout_model.valid_mask.detach().clone().to(DTYPE), persistent=False
        )

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        mask_feat: torch.Tensor,
    ):
        memory = self.valid_mask * encoder_hidden_states
        output_memory = self.enc_output(memory)
        target = output_memory[0][topk_indices[0]].unsqueeze(0)
        out_query = self.decoder_norm(target)
        mask_query_embed = self.mask_query_head(out_query)
        enc_masks = torch.bmm(mask_query_embed, mask_feat.flatten(start_dim=2)).reshape(
            1, NUM_QUERIES, MASK_HEIGHT, MASK_WIDTH
        )
        reference = self.mask_to_box(enc_masks)
        x = torch.clamp(reference, min=0.0, max=1.0)
        x1 = torch.clamp(x, min=1e-05)
        x2 = torch.clamp(1.0 - x, min=1e-05)
        reference_points = x1 / (x1 + x2)
        return (target.detach(), reference_points)


def prepare_model():
    model = AutoModelForObjectDetection.from_pretrained(MODEL_ID).eval().to(dtype=DTYPE)
    transformer.install_static_ane_constants(model)
    transformer.rewrite_pp_doclayout_for_ane(model)
    stages.replace_silu_for_ane(model)
    return transformer.find_layout_model(model)
