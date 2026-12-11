from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SiglipVisionEncoder(nn.Module):
    """Encode one sequence of image patches with supplied positions, RoPE and key bias."""

    def __init__(self, vision):
        super().__init__()
        self.patch = vision.embeddings.patch_embedding
        self.layers = vision.encoder.layers
        attention = self.layers[0].self_attn
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.hidden_size = self.num_heads * self.head_dim
        self.final = vision.post_layernorm

    def heads(self, x):
        return x.reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def rotate(x, cos, sin):
        first, second = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-second, first), dim=-1) * sin

    def forward(self, pixel_values, pos_embed, rope_cos, rope_sin, vision_key_bias):
        x = self.patch(pixel_values.flatten(0, 1)).flatten(1).unsqueeze(0) + pos_embed
        cos, sin = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
        bias = vision_key_bias.reshape(1, 1, 1, -1)
        for layer in self.layers:
            hidden = layer.layer_norm1(x)
            attn = layer.self_attn
            query = self.rotate(self.heads(attn.q_proj(hidden)), cos, sin)
            key = self.rotate(self.heads(attn.k_proj(hidden)), cos, sin)
            value = self.heads(attn.v_proj(hidden))
            hidden = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
            x = x + attn.out_proj(hidden.transpose(1, 2).reshape(1, -1, self.hidden_size))
            hidden = F.gelu(layer.mlp.fc1(layer.layer_norm2(x)), approximate="tanh")
            x = x + layer.mlp.fc2(hidden)
        return self.final(x)


def build_vision_geometry(
    vision,
    grid_h: int,
    grid_w: int,
):
    embeddings = vision.embeddings

    encoder = vision.encoder

    n = grid_h * grid_w

    hidden_size = int(vision.config.hidden_size)

    dummy = torch.empty(
        (
            1,
            n,
            hidden_size,
        ),
        dtype=torch.float32,
    )

    pos_embed = embeddings.interpolate_pos_encoding(
        dummy,
        grid_h,
        grid_w,
        True,
    )

    image_pids = torch.arange(
        n,
        dtype=torch.long,
    )

    height_ids = image_pids // grid_w

    width_ids = image_pids % grid_w

    pids = torch.stack(
        (
            height_ids,
            width_ids,
        ),
        dim=-1,
    )

    max_grid_size = max(
        grid_h,
        grid_w,
    )

    rope_emb_max_grid = encoder.rotary_pos_emb(max_grid_size)

    rope_emb = (
        rope_emb_max_grid[pids]
        .flatten(1)
        .repeat(
            1,
            2,
        )
    )

    rope_cos = rope_emb.cos().unsqueeze(0)

    rope_sin = rope_emb.sin().unsqueeze(0)

    return (
        pos_embed.float(),
        rope_cos.float(),
        rope_sin.float(),
    )
