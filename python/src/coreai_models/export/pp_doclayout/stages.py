# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Backbone, feature pyramid, decoder stages, and detection heads."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from . import transformer

MODEL_ID = transformer.MODEL_ID
DTYPE = transformer.DTYPE
SPATIAL_SHAPES_LIST = ((100, 100), (50, 50), (25, 25))
NUM_QUERIES = 300
D_MODEL = 256
ENCODER_SEQUENCE_LENGTH = 13125
MASK_HEIGHT = 200
MASK_WIDTH = 200


class ANESiLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


def is_silu_module(module: nn.Module) -> bool:
    if isinstance(module, nn.SiLU):
        return True
    class_name = module.__class__.__name__.lower()
    return (
        class_name == "silu"
        or class_name == "siluactivation"
        or class_name.endswith("siluactivation")
    )


def replace_silu_for_ane(module: nn.Module) -> int:
    replacement_count = 0
    for name, child in list(module.named_children()):
        if is_silu_module(child):
            setattr(module, name, ANESiLU())
            replacement_count += 1
        else:
            replacement_count += replace_silu_for_ane(child)
    return replacement_count


class LayoutBackboneCoreAI(nn.Module):
    def __init__(self, layout_model):
        super().__init__()
        self.backbone = layout_model.backbone.model

    def forward(self, pixel_values: torch.Tensor):
        outputs = self.backbone(pixel_values)
        features = outputs.feature_maps
        if len(features) != 4:
            raise RuntimeError(f"Expected four backbone features, got {len(features)}")
        return (
            features[0].contiguous(),
            features[1].contiguous(),
            features[2].contiguous(),
            features[3].contiguous(),
        )


class LayoutNeckCoreAI(nn.Module):
    def __init__(self, layout_model):
        super().__init__()
        self.encoder_input_proj = layout_model.encoder_input_proj
        self.encoder = layout_model.encoder
        self.decoder_input_proj = layout_model.decoder_input_proj

    def forward(
        self,
        feature0: torch.Tensor,
        feature1: torch.Tensor,
        feature2: torch.Tensor,
        feature3: torch.Tensor,
    ):
        feature_maps = (feature0, feature1, feature2, feature3)
        projected = []
        for index in range(len(self.encoder_input_proj)):
            projected.append(self.encoder_input_proj[index](feature_maps[index + 1]))
        encoder_outputs = self.encoder(projected, (feature0,))
        pan_features = encoder_outputs.last_hidden_state
        mask_feat = encoder_outputs.mask_feat
        sources = []
        for level in range(len(self.decoder_input_proj)):
            sources.append(self.decoder_input_proj[level](pan_features[level]))
        source_flatten = torch.cat([source.flatten(2).transpose(1, 2) for source in sources], dim=1)
        return (source_flatten.contiguous(), mask_feat.contiguous())


class DecoderSelfStageCoreAI(nn.Module):
    def __init__(self, layout_model, layer_index: int):
        super().__init__()
        layer = layout_model.decoder.layers[layer_index]
        self.query_pos_head = copy.deepcopy(layout_model.decoder.query_pos_head)
        self.self_attn = copy.deepcopy(layer.self_attn)
        self.norm = copy.deepcopy(layer.self_attn_layer_norm)

    def forward(self, hidden_states: torch.Tensor, reference_points: torch.Tensor):
        hidden_bc1s = transformer.bsc_to_bc1s(hidden_states)
        position_bsc = self.query_pos_head(reference_points)
        position_bc1s = transformer.bsc_to_bc1s(position_bsc)
        residual = hidden_bc1s
        hidden_bc1s = self.self_attn(hidden_bc1s, position_bc1s, None)
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.norm(hidden_bc1s)
        return (hidden_bc1s, position_bc1s)


class DecoderCrossStageCoreAI(nn.Module):
    def __init__(self, layout_model, layer_index: int):
        super().__init__()
        layer = layout_model.decoder.layers[layer_index]
        self.cross_attn = copy.deepcopy(layer.encoder_attn)
        self.norm = copy.deepcopy(layer.encoder_attn_layer_norm)

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        hidden_bc1s: torch.Tensor,
        position_bc1s: torch.Tensor,
        reference_points: torch.Tensor,
    ):
        residual = hidden_bc1s
        hidden_bc1s = self.cross_attn(
            hidden_states=hidden_bc1s,
            encoder_hidden_states=encoder_hidden_states,
            position_embeddings=position_bc1s,
            reference_points=reference_points.unsqueeze(2),
            spatial_shapes_list=SPATIAL_SHAPES_LIST,
        )
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.norm(hidden_bc1s)
        return hidden_bc1s


class LayoutFinalHeadsCoreAI(nn.Module):
    def __init__(self, layout_model):
        super().__init__()
        self.norm = copy.deepcopy(layout_model.decoder_norm)
        self.class_embed = copy.deepcopy(layout_model.decoder.class_embed)
        self.order_head = copy.deepcopy(layout_model.decoder_order_head[-1])
        global_pointer = layout_model.decoder_global_pointer
        self.global_pointer_dense = copy.deepcopy(global_pointer.dense)
        self.head_size = int(global_pointer.head_size)
        self.register_buffer(
            "gp_scale", torch.tensor(self.head_size ** (-0.5), dtype=DTYPE), persistent=False
        )
        self.register_buffer(
            "gp_mask",
            global_pointer._coreai_lower_tri_mask.detach().clone().contiguous(),
            persistent=False,
        )
        self.register_buffer("one_scalar", torch.tensor(1.0, dtype=DTYPE), persistent=False)
        self.register_buffer(
            "negative_large", torch.tensor(-10000.0, dtype=DTYPE), persistent=False
        )

    def forward(self, hidden_states: torch.Tensor, reference_points: torch.Tensor):
        out_query = self.norm(hidden_states)
        logits = self.class_embed(out_query)
        order_hidden = self.order_head(out_query)
        batch_size = order_hidden.shape[0]
        sequence_length = order_hidden.shape[1]
        query_key_projection = self.global_pointer_dense(order_hidden).reshape(
            batch_size, sequence_length, 2, self.head_size
        )
        queries, keys = torch.unbind(query_key_projection, dim=2)
        order_logits = queries @ keys.transpose(-2, -1) * self.gp_scale
        mask = self.gp_mask.unsqueeze(0)
        inverse_mask = self.one_scalar - mask
        order_logits = order_logits * inverse_mask + mask * self.negative_large
        return (logits, reference_points, order_logits)
