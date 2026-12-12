# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Fixed-shape transformer layers for the 800 × 800 PP-DocLayoutV3 detector."""

from __future__ import annotations

import copy
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3 as pp_doclayout_v3_modeling

MODEL_ID = "PaddlePaddle/PP-DocLayoutV3_safetensors"
DTYPE = torch.float16
GRID_SAMPLE_HEIGHT_TILE = 25


def grid_sampler_bilinear_zeros_align_false_height_tiled(
    value: torch.Tensor, grid: torch.Tensor
) -> torch.Tensor:
    batch_heads = value.shape[0]
    channels = value.shape[1]
    height = value.shape[2]
    width = value.shape[3]
    num_queries = grid.shape[1]
    num_points = grid.shape[2]
    x_coordinates = torch.arange(width, device=value.device, dtype=value.dtype).reshape(
        1, 1, 1, width
    )
    y_coordinates = torch.arange(height, device=value.device, dtype=value.dtype).reshape(
        1, 1, 1, height
    )
    source_x = ((grid[..., 0] + 1.0) * float(width) - 1.0) * 0.5
    source_y = ((grid[..., 1] + 1.0) * float(height) - 1.0) * 0.5
    x_weights = F.relu(1.0 - torch.abs(source_x.unsqueeze(-1) - x_coordinates))
    y_weights = F.relu(1.0 - torch.abs(source_y.unsqueeze(-1) - y_coordinates))
    x_weight_matrix = x_weights.reshape(batch_heads, num_queries * num_points, width).transpose(
        1, 2
    )
    sampled_output = None
    for row_start in range(0, height, GRID_SAMPLE_HEIGHT_TILE):
        row_end = min(row_start + GRID_SAMPLE_HEIGHT_TILE, height)
        tile_height = row_end - row_start
        value_tile = (
            value[:, :, row_start:row_end, :]
            .permute(0, 2, 1, 3)
            .reshape(batch_heads, tile_height * channels, width)
        )
        horizontal = torch.bmm(value_tile, x_weight_matrix)
        horizontal = horizontal.reshape(
            batch_heads, tile_height, channels, num_queries, num_points
        ).permute(0, 2, 1, 3, 4)
        y_weight_tile = y_weights[..., row_start:row_end].permute(0, 3, 1, 2).unsqueeze(1)
        sampled_partial = (horizontal * y_weight_tile).sum(dim=2)
        if sampled_output is None:
            sampled_output = sampled_partial
        else:
            sampled_output = sampled_output + sampled_partial
    if sampled_output is None:
        raise RuntimeError("grid sampler received empty height")
    return sampled_output


def find_layout_model(model: nn.Module):
    for module in model.modules():
        if isinstance(module, pp_doclayout_v3_modeling.PPDocLayoutV3Model):
            return module
    raise RuntimeError("PPDocLayoutV3Model not found.")


def coreai_static_position_forward(self, width: int, height: int, device, dtype):
    return self._coreai_static_position_embedding


def coreai_global_pointer_forward(self, inputs: torch.Tensor):
    batch_size, sequence_length, _ = inputs.shape
    if sequence_length != self._coreai_sequence_length:
        raise RuntimeError(
            f"Unexpected GlobalPointer sequence length: {sequence_length}, "
            f"expected {self._coreai_sequence_length}"
        )
    query_key_projection = self.dense(inputs).reshape(
        batch_size, sequence_length, 2, self.head_size
    )
    query_key_projection = self.dropout(query_key_projection)
    queries, keys = torch.unbind(query_key_projection, dim=2)
    logits = queries @ keys.transpose(-2, -1) / self.head_size**0.5
    mask = self._coreai_lower_tri_mask.unsqueeze(0)
    inverse_mask = 1.0 - mask
    return logits * inverse_mask + mask * -10000.0


@torch.no_grad()
def install_static_ane_constants(model: nn.Module):
    layout_model = find_layout_model(model)
    input_height = 800
    input_width = 800
    feature_strides = tuple(int(v) for v in layout_model.config.feat_strides)
    spatial_shapes = tuple(
        (input_height // stride, input_width // stride) for stride in feature_strides
    )
    anchors, valid_mask = layout_model.generate_anchors(
        spatial_shapes=spatial_shapes, device="cpu", dtype=DTYPE
    )
    anchors = anchors.detach().contiguous()
    valid_mask_fp16 = valid_mask.to(dtype=DTYPE).detach().contiguous()
    expected_anchor_count = sum((h * w for h, w in spatial_shapes))
    if tuple(anchors.shape) != (1, expected_anchor_count, 4):
        raise RuntimeError(f"Unexpected anchor shape: {tuple(anchors.shape)}")
    if tuple(valid_mask_fp16.shape) != (1, expected_anchor_count, 1):
        raise RuntimeError(f"Unexpected anchor valid-mask shape: {tuple(valid_mask_fp16.shape)}")
    layout_model.anchors = anchors
    layout_model.valid_mask = valid_mask_fp16
    static_anchor_image_size = [int(input_height), int(input_width)]
    object.__setattr__(layout_model.config, "anchor_image_size", static_anchor_image_size)
    if model.config is not layout_model.config:
        object.__setattr__(model.config, "anchor_image_size", list(static_anchor_image_size))
    if list(layout_model.config.anchor_image_size) != [input_height, input_width]:
        raise RuntimeError("Failed to install static anchor_image_size.")
    position_count = 0
    encode_proj_layers = tuple(int(i) for i in layout_model.config.encode_proj_layers)
    for aifi_index, aifi in enumerate(layout_model.encoder.aifi):
        if aifi_index >= len(encode_proj_layers):
            raise RuntimeError("AIFI / encode_proj_layers mismatch.")
        feature_index = encode_proj_layers[aifi_index]
        stride = feature_strides[feature_index]
        feature_height = input_height // stride
        feature_width = input_width // stride
        position_module = aifi.position_embedding
        position_embedding = (
            position_module(width=feature_width, height=feature_height, device="cpu", dtype=DTYPE)
            .detach()
            .contiguous()
        )
        expected_shape = (1, feature_height * feature_width, layout_model.config.encoder_hidden_dim)
        if tuple(position_embedding.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected positional embedding shape: {tuple(position_embedding.shape)}, "
                f"expected {expected_shape}"
            )
        position_module.register_buffer(
            "_coreai_static_position_embedding", position_embedding, persistent=False
        )
        position_module._coreai_expected_width = feature_width
        position_module._coreai_expected_height = feature_height
        position_module.forward = types.MethodType(coreai_static_position_forward, position_module)
        position_count += 1
    if position_count == 0:
        raise RuntimeError("No PP-DocLayoutV3 position embedding module was patched.")
    global_pointer = layout_model.decoder_global_pointer
    sequence_length = int(layout_model.config.num_queries)
    lower_tri_mask = torch.tril(
        torch.ones((sequence_length, sequence_length), dtype=DTYPE)
    ).contiguous()
    global_pointer.register_buffer("_coreai_lower_tri_mask", lower_tri_mask, persistent=False)
    global_pointer._coreai_sequence_length = sequence_length
    global_pointer.forward = types.MethodType(coreai_global_pointer_forward, global_pointer)


def bsc_to_bc1s(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).unsqueeze(2)


def bc1s_to_bsc(x: torch.Tensor) -> torch.Tensor:
    return x.squeeze(2).transpose(1, 2)


class LinearAsConv2d(nn.Module):
    def __init__(self, source_linear: nn.Linear):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=source_linear.in_features,
            out_channels=source_linear.out_features,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=source_linear.bias is not None,
            device=source_linear.weight.device,
            dtype=source_linear.weight.dtype,
        )
        with torch.no_grad():
            self.conv.weight.copy_(source_linear.weight.detach().unsqueeze(-1).unsqueeze(-1))
            if source_linear.bias is not None:
                self.conv.bias.copy_(source_linear.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class BC1SLayerNorm(nn.Module):
    def __init__(self, source_norm: nn.LayerNorm):
        super().__init__()
        self.norm = copy.deepcopy(source_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 2, 1)
        x = self.norm(x)
        return x.permute(0, 3, 2, 1)


class BSCLinearAsConv2d(nn.Module):
    def __init__(self, source_linear: nn.Linear):
        super().__init__()
        self.linear = LinearAsConv2d(source_linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = bsc_to_bc1s(x)
        x = self.linear(x)
        return bc1s_to_bsc(x)


class BSCLayerNormANE(nn.Module):
    def __init__(self, source_norm: nn.LayerNorm):
        super().__init__()
        self.norm = BC1SLayerNorm(source_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = bsc_to_bc1s(x)
        x = self.norm(x)
        return bc1s_to_bsc(x)


class BSCMLPPredictionHeadANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.layers = nn.ModuleList([LinearAsConv2d(layer) for layer in source.layers])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = bsc_to_bc1s(x)
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = F.relu(x)
        return bc1s_to_bsc(x)


class BSCLinearNormANE(nn.Module):
    def __init__(self, source: nn.Sequential):
        super().__init__()
        if len(source) != 2:
            raise RuntimeError("enc_output must contain Linear + LayerNorm")
        if not isinstance(source[0], nn.Linear):
            raise RuntimeError("enc_output[0] must be Linear")
        if not isinstance(source[1], nn.LayerNorm):
            raise RuntimeError("enc_output[1] must be LayerNorm")
        self.linear = LinearAsConv2d(source[0])
        self.norm = BC1SLayerNorm(source[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = bsc_to_bc1s(x)
        x = self.linear(x)
        x = self.norm(x)
        return bc1s_to_bsc(x)


class PPDocLayoutSelfAttentionANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.head_dim = int(source.head_dim)
        hidden_size = int(source.q_proj.out_features)
        if hidden_size % self.head_dim != 0:
            raise RuntimeError("Self-attention hidden size is not divisible by head_dim")
        self.num_heads = hidden_size // self.head_dim
        self.q_proj = LinearAsConv2d(source.q_proj)
        self.k_proj = LinearAsConv2d(source.k_proj)
        self.v_proj = LinearAsConv2d(source.v_proj)
        self.out_proj = LinearAsConv2d(source.o_proj)
        self.register_buffer(
            "scale",
            torch.tensor(float(source.scaling), dtype=source.q_proj.weight.dtype),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise RuntimeError("Inference ANE rewrite expects attention_mask=None")
        if position_embeddings is None:
            query_key_input = hidden_states
        else:
            query_key_input = hidden_states + position_embeddings
        query = self.q_proj(query_key_input)
        key = self.k_proj(query_key_input)
        value = self.v_proj(hidden_states)
        query_heads = torch.split(query, self.head_dim, dim=1)
        key_heads = torch.split(key, self.head_dim, dim=1)
        value_heads = torch.split(value, self.head_dim, dim=1)
        outputs = []
        for head_index in range(self.num_heads):
            query_head = query_heads[head_index]
            key_head = key_heads[head_index]
            value_head = value_heads[head_index]
            key_transposed = key_head.transpose(1, 3)
            scores = torch.einsum("bchq,bkhc->bkhq", query_head, key_transposed)
            scores = scores * self.scale
            probabilities = torch.softmax(scores, dim=1)
            output_head = torch.einsum("bkhq,bchk->bchq", probabilities, value_head)
            outputs.append(output_head)
        output = torch.cat(outputs, dim=1)
        return self.out_proj(output)


class PPDocLayoutMLPANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.fc1 = LinearAsConv2d(source.fc1)
        self.fc2 = LinearAsConv2d(source.fc2)
        self.activation_fn = source.activation_fn

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class PPDocLayoutMSDAANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.d_model = int(source.d_model)
        self.n_levels = int(source.n_levels)
        self.n_heads = int(source.n_heads)
        self.n_points = int(source.n_points)
        self.head_dim = self.d_model // self.n_heads
        if self.n_levels != 3:
            raise RuntimeError(f"Expected 3 MSDA levels, got {self.n_levels}")
        self.value_proj = LinearAsConv2d(source.value_proj)
        self.sampling_offsets = LinearAsConv2d(source.sampling_offsets)
        self.attention_weights = LinearAsConv2d(source.attention_weights)
        self.output_proj = LinearAsConv2d(source.output_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor | None,
        reference_points: torch.Tensor,
        spatial_shapes_list,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        num_queries = hidden_states.shape[3]
        sequence_length = encoder_hidden_states.shape[1]
        if position_embeddings is None:
            query_input = hidden_states
        else:
            query_input = hidden_states + position_embeddings
        encoder_bc1s = bsc_to_bc1s(encoder_hidden_states)
        value_bc1s = self.value_proj(encoder_bc1s)
        value = (
            value_bc1s.squeeze(2)
            .transpose(1, 2)
            .reshape(batch_size, sequence_length, self.n_heads, self.head_dim)
        )
        total_sampling_points = self.n_levels * self.n_points
        offsets_bc1s = self.sampling_offsets(query_input)
        sampling_offsets = (
            offsets_bc1s.squeeze(2)
            .transpose(1, 2)
            .reshape(batch_size, num_queries, self.n_heads, total_sampling_points, 2)
        )
        attention_bc1s = self.attention_weights(query_input)
        attention_weights = (
            attention_bc1s.squeeze(2)
            .transpose(1, 2)
            .reshape(batch_size, num_queries, self.n_heads, total_sampling_points)
        )
        attention_weights = F.softmax(attention_weights, dim=-1)
        output_accumulator = torch.zeros(
            (batch_size * self.n_heads, self.head_dim, num_queries),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        source_start = 0
        for level_index in range(self.n_levels):
            level_height = int(spatial_shapes_list[level_index][0])
            level_width = int(spatial_shapes_list[level_index][1])
            source_count = level_height * level_width
            source_end = source_start + source_count
            value_level = value[:, source_start:source_end, :, :]
            value_level = (
                value_level.flatten(2)
                .transpose(1, 2)
                .reshape(batch_size * self.n_heads, self.head_dim, level_height, level_width)
            )
            point_start = level_index * self.n_points
            point_end = point_start + self.n_points
            offsets_level = sampling_offsets[:, :, :, point_start:point_end, :]
            reference_level_count = reference_points.shape[2]
            reference_level_index = 0 if reference_level_count == 1 else level_index
            reference_level = reference_points[:, :, reference_level_index, :]
            coordinate_count = reference_level.shape[-1]
            if coordinate_count == 2:
                normalizer = torch.tensor(
                    [level_width, level_height],
                    device=offsets_level.device,
                    dtype=offsets_level.dtype,
                ).reshape(1, 1, 1, 1, 2)
                reference_xy = reference_level[:, :, :2].unsqueeze(2).unsqueeze(3)
                sampling_level = reference_xy + offsets_level / normalizer
            elif coordinate_count == 4:
                reference_xy = reference_level[:, :, :2].unsqueeze(2).unsqueeze(3)
                reference_wh = reference_level[:, :, 2:].unsqueeze(2).unsqueeze(3)
                sampling_level = (
                    reference_xy + offsets_level / float(self.n_points) * reference_wh * 0.5
                )
            else:
                raise RuntimeError(
                    f"reference_points last dimension must be 2 or 4, got {coordinate_count}"
                )
            sampling_grid = sampling_level.permute(0, 2, 1, 3, 4).reshape(
                batch_size * self.n_heads, num_queries, self.n_points, 2
            )
            sampling_grid = sampling_grid * 2.0 - 1.0
            sampled_value = grid_sampler_bilinear_zeros_align_false_height_tiled(
                value_level, sampling_grid
            )
            attention_level = (
                attention_weights[:, :, :, point_start:point_end]
                .permute(0, 2, 1, 3)
                .reshape(batch_size * self.n_heads, 1, num_queries, self.n_points)
            )
            level_output = (sampled_value * attention_level).sum(dim=-1)
            output_accumulator = output_accumulator + level_output
            source_start = source_end
        output_bc1s = output_accumulator.reshape(batch_size, self.d_model, num_queries).unsqueeze(2)
        return self.output_proj(output_bc1s)


class PPDocLayoutEncoderLayerANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.normalize_before = bool(source.normalize_before)
        self.self_attn = PPDocLayoutSelfAttentionANE(source.self_attn)
        self.self_attn_layer_norm = BC1SLayerNorm(source.self_attn_layer_norm)
        self.mlp = PPDocLayoutMLPANE(source.mlp)
        self.final_layer_norm = BC1SLayerNorm(source.final_layer_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        spatial_position_embeddings: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise RuntimeError("AIFI ANE inference expects attention_mask=None")
        hidden_states = bsc_to_bc1s(hidden_states)
        if spatial_position_embeddings is None:
            position_bc1s = None
        else:
            position_bc1s = bsc_to_bc1s(spatial_position_embeddings)
        residual = hidden_states
        if self.normalize_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_bc1s, None)
        hidden_states = residual + hidden_states
        if not self.normalize_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
        if self.normalize_before:
            hidden_states = self.final_layer_norm(hidden_states)
        residual = hidden_states
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        if not self.normalize_before:
            hidden_states = self.final_layer_norm(hidden_states)
        return bc1s_to_bsc(hidden_states)


class PPDocLayoutDecoderLayerANE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.self_attn = PPDocLayoutSelfAttentionANE(source.self_attn)
        self.self_attn_layer_norm = BC1SLayerNorm(source.self_attn_layer_norm)
        self.encoder_attn = PPDocLayoutMSDAANE(source.encoder_attn)
        self.encoder_attn_layer_norm = BC1SLayerNorm(source.encoder_attn_layer_norm)
        self.mlp = PPDocLayoutMLPANE(source.mlp)
        self.final_layer_norm = BC1SLayerNorm(source.final_layer_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        object_queries_position_embeddings: torch.Tensor | None = None,
        reference_points=None,
        spatial_shapes=None,
        spatial_shapes_list=None,
        level_start_index=None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_attention_mask is not None:
            raise RuntimeError("Decoder ANE inference expects encoder_attention_mask=None")
        if encoder_hidden_states is None:
            raise RuntimeError("encoder_hidden_states is required")
        if reference_points is None:
            raise RuntimeError("reference_points is required")
        hidden_bc1s = bsc_to_bc1s(hidden_states)
        if object_queries_position_embeddings is None:
            position_bc1s = None
        else:
            position_bc1s = bsc_to_bc1s(object_queries_position_embeddings)
        residual = hidden_bc1s
        hidden_bc1s = self.self_attn(hidden_bc1s, position_bc1s, None)
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.self_attn_layer_norm(hidden_bc1s)
        residual = hidden_bc1s
        hidden_bc1s = self.encoder_attn(
            hidden_states=hidden_bc1s,
            encoder_hidden_states=encoder_hidden_states,
            position_embeddings=position_bc1s,
            reference_points=reference_points,
            spatial_shapes_list=spatial_shapes_list,
        )
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.encoder_attn_layer_norm(hidden_bc1s)
        residual = hidden_bc1s
        hidden_bc1s = self.mlp(hidden_bc1s)
        hidden_bc1s = residual + hidden_bc1s
        hidden_bc1s = self.final_layer_norm(hidden_bc1s)
        return bc1s_to_bsc(hidden_bc1s)


@torch.no_grad()
def rewrite_pp_doclayout_for_ane(model: nn.Module):
    layout_model = find_layout_model(model)
    for aifi in layout_model.encoder.aifi:
        new_layers = []
        for layer in aifi.layers:
            if not isinstance(layer, pp_doclayout_v3_modeling.PPDocLayoutV3EncoderLayer):
                raise RuntimeError(f"Unexpected AIFI layer type: {type(layer)}")
            new_layers.append(PPDocLayoutEncoderLayerANE(layer))
        aifi.layers = nn.ModuleList(new_layers)
    new_decoder_layers = []
    for layer in layout_model.decoder.layers:
        if not isinstance(layer, pp_doclayout_v3_modeling.PPDocLayoutV3DecoderLayer):
            raise RuntimeError(f"Unexpected decoder layer type: {type(layer)}")
        new_decoder_layers.append(PPDocLayoutDecoderLayerANE(layer))
    layout_model.decoder.layers = nn.ModuleList(new_decoder_layers)
    layout_model.enc_output = BSCLinearNormANE(layout_model.enc_output)
    layout_model.enc_score_head = BSCLinearAsConv2d(layout_model.enc_score_head)
    layout_model.enc_bbox_head = BSCMLPPredictionHeadANE(layout_model.enc_bbox_head)
    layout_model.decoder.query_pos_head = BSCMLPPredictionHeadANE(
        layout_model.decoder.query_pos_head
    )
    layout_model.decoder.class_embed = BSCLinearAsConv2d(layout_model.decoder.class_embed)
    layout_model.decoder.bbox_embed = BSCMLPPredictionHeadANE(layout_model.decoder.bbox_embed)
    layout_model.decoder_order_head = nn.ModuleList(
        [BSCLinearAsConv2d(layer) for layer in layout_model.decoder_order_head]
    )
    layout_model.decoder_norm = BSCLayerNormANE(layout_model.decoder_norm)
    layout_model.mask_query_head = BSCMLPPredictionHeadANE(layout_model.mask_query_head)
    layout_model.decoder_global_pointer.dense = BSCLinearAsConv2d(
        layout_model.decoder_global_pointer.dense
    )


def any_dim_coreai(self: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    if self.dtype != torch.bool:
        raise RuntimeError(f"any_dim_coreai expected bool input, got {self.dtype}")
    numeric = torch.where(
        self,
        torch.ones((), device=self.device, dtype=torch.float16),
        torch.zeros((), device=self.device, dtype=torch.float16),
    )
    return torch.amax(numeric, dim=(dim,), keepdim=keepdim) > 0.0


def any_dims_coreai(self: torch.Tensor, dim=None, keepdim: bool = False) -> torch.Tensor:
    if self.dtype != torch.bool:
        raise RuntimeError(f"any_dims_coreai expected bool input, got {self.dtype}")
    numeric = torch.where(
        self,
        torch.ones((), device=self.device, dtype=torch.float16),
        torch.zeros((), device=self.device, dtype=torch.float16),
    )
    if dim is None:
        reduced = torch.amax(numeric)
    else:
        reduced = torch.amax(numeric, dim=tuple(dim), keepdim=keepdim)
    return reduced > 0.0


def any_default_coreai(self: torch.Tensor) -> torch.Tensor:
    if self.dtype != torch.bool:
        raise RuntimeError(f"any_default_coreai expected bool input, got {self.dtype}")
    numeric = torch.where(
        self,
        torch.ones((), device=self.device, dtype=torch.float16),
        torch.zeros((), device=self.device, dtype=torch.float16),
    )
    return torch.amax(numeric) > 0.0


def remove_post_decomposition_any(exported_program):
    table = {}
    if hasattr(torch.ops.aten.any, "dim"):
        table[torch.ops.aten.any.dim] = any_dim_coreai
    if hasattr(torch.ops.aten.any, "dims"):
        table[torch.ops.aten.any.dims] = any_dims_coreai
    if hasattr(torch.ops.aten.any, "default"):
        table[torch.ops.aten.any.default] = any_default_coreai
    exported_program = exported_program.run_decompositions(table)
    return exported_program
