"""FastVLM vision encoder + projector for Core AI export.

Standalone re-implementation of the FastVLM vision pipeline that loads
directly from the HF safetensors checkpoint.

Architecture::

  pixel_values [1, 3, 1024, 1024]  (fp32; the export runs the encoder in fp32)
    -> FastViTHD (timm ``fastvit_mci3``, patched — see note below)
       - stem: convolutional stem
       - stages: RepMixer and attention stages
       - final_conv: expansion conv  [B, 3072, 16, 16]
    -> reshape + transpose        [B, 256, 3072]
    -> mlp2x_gelu projector
       - Linear(3072, hidden) + GELU + Linear(hidden, hidden)
  -> image_features [1, 256, hidden_size]  (fp32; CastF16VisionEncoder casts it to fp16)

The encoder stays in fp32 to match the other VLM exporters (Qwen3-VL, Muse Glimmer), and
because in the 7B the squares inside the final stage's layer norms exceed the fp16 range,
so fp16 would rely on the converter computing the norm statistics in fp32.

Variant specs (from HF config.json):

  Variant   hidden  mm_hidden  layers        max_ctx
  -------   ------  ---------  ------        -------
  0.5B      896     3072       24            32768
  1.5B      1536    3072       28            32768
  7B        3584    3072       28            32768

Image constants (all variants, from MobileCLIPVisionTower):

  IMAGE_SIZE   = 1024  (from config.mm_vision_tower = "mobileclip_l_1024")
  PATCH_SIZE   = 64    (final_conv output stride: 1024 / 64 = 16 patches per side)
  NUM_TOKENS   = 256   = (1024 // 64)^2  -- final_conv 16x16 output, reshaped
  image_mean   = [0.0, 0.0, 0.0]        (CLIP normalization, no-op center)
  image_std    = [1.0, 1.0, 1.0]        (identity)
  image_strategy = "pad"                (trained on black-padded squares; cropping drops content)

VISION TOWER
------------
FastViTHD ("mobileclip_l_1024") is the same architecture as timm's ``fastvit_mci3``,
so the tower is built from timm and no code from the checkpoint is run. The
checkpoint's blocks are already reparameterized (each one is a plain Conv2d), which
matches timm's ``inference_mode=True``.

Two kinds of timm layers are replaced so that the Neural Engine compiler recognizes them:
  1. LayerNorm2d → NeuralEngineLayerNorm: F.layer_norm over a [B,C,H,W]→[B,H,W,C]
     permute, recognized as the layer_norm composite op.
  2. Attention → NeuralEngineAttention: coreai_torch.composite_ops.SDPA.

WEIGHT KEY MAPPING
------------------
Vision tower (doubly nested; ``_remap_vision_keys`` renames to timm's layout)::

  model.vision_tower.vision_tower.model.* -> vision_tower.*

Projector::

  model.mm_projector.N.* -> projector.N.*

``from_pretrained`` handles these key mappings internally.

HF model IDs::

  fastvlm-0.5b: apple/FastVLM-0.5B
  fastvlm-1.5b: apple/FastVLM-1.5B
  fastvlm-7b:   apple/FastVLM-7B
"""

import glob
import os
import re

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch.composite_ops import SDPA
from safetensors import safe_open
from timm.layers import LayerNorm2d
from timm.models.fastvit import Attention, checkpoint_filter_fn

# ---------------------------------------------------------------------------
# Layer replacements for the Neural Engine
# ---------------------------------------------------------------------------


class NeuralEngineLayerNorm(nn.Module):
    """Drop-in for timm's LayerNorm2d using F.layer_norm.

    Normalizes over the channels of a [B,C,H,W] tensor: permutes to [B,H,W,C],
    applies F.layer_norm (recognized as the layer_norm composite op), then
    permutes back. Holds weight/bias as direct parameters matching the original
    key names so checkpoint loading requires no key renaming.
    """

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, [x.shape[-1]], self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class NeuralEngineAttention(nn.Module):
    """Drop-in for timm's FastViT Attention using coreai_torch.composite_ops.SDPA.

    The SDPA composite op is the form the Neural Engine compiler recognizes.
    Input/output: [B, C, H, W] — flattened to [B, N, C] for attention.
    """

    def __init__(self, dim: int, head_dim: int = 32) -> None:
        super().__init__()
        assert dim % head_dim == 0
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.sdpa = SDPA(is_causal=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        x_flat = x.flatten(2).transpose(1, 2)  # [B, N, C]
        qkv = (
            self.qkv(x_flat).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)  # each [B, num_heads, N, head_dim]
        out = self.sdpa(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return out.transpose(1, 2).reshape(B, C, H, W)


# ---------------------------------------------------------------------------
# Patch helpers
# ---------------------------------------------------------------------------


def _patch_layernorm(model: nn.Module, layer_norm_cls: type[nn.Module]) -> int:
    """Replace all ``layer_norm_cls`` instances in-place; return how many were replaced."""
    replaced = 0
    for name, module in model.named_modules():
        if isinstance(module, layer_norm_cls):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            replacement = NeuralEngineLayerNorm(num_features=module.weight.shape[0], eps=module.eps)
            replacement.weight = nn.Parameter(module.weight.clone())
            replacement.bias = nn.Parameter(module.bias.clone())
            setattr(parent, parts[-1], replacement)
            replaced += 1
    return replaced


def _patch_attention(model: nn.Module, attention_cls: type[nn.Module]) -> int:
    """Replace all ``attention_cls`` instances in-place; return how many were replaced."""
    replaced = 0
    for name, module in model.named_modules():
        if isinstance(module, attention_cls):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            dim = module.qkv.in_features
            replacement = NeuralEngineAttention(dim=dim, head_dim=module.head_dim)
            replacement.qkv.weight = nn.Parameter(module.qkv.weight.clone())
            replacement.proj.weight = nn.Parameter(module.proj.weight.clone())
            replacement.proj.bias = nn.Parameter(module.proj.bias.clone())
            setattr(parent, parts[-1], replacement)
            replaced += 1
    return replaced


# ---------------------------------------------------------------------------
# FastVLM vision model (FastViTHD + mlp2x_gelu projector)
# ---------------------------------------------------------------------------

# Doubly-nested prefix confirmed from FastVLM checkpoint inspection.
_VISION_PREFIX = "model.vision_tower.vision_tower.model."
_PROJECTOR_PREFIX = "model.mm_projector."


def _remap_vision_keys(
    weights: dict[str, torch.Tensor], tower: nn.Module
) -> dict[str, torch.Tensor]:
    """Rename FastViTHD checkpoint keys (vision prefix already stripped) to timm's.

    timm's own filter covers the unfused layout. FastVLM's checkpoints are fused, which
    adds two names the filter does not know. The CLIP projection head is dropped: FastVLM
    uses the feature map before it.
    """
    remapped: dict[str, torch.Tensor] = {}
    for key, tensor in checkpoint_filter_fn(dict(weights), tower).items():
        if key.startswith("head."):
            continue
        key = key.replace("lkb_reparam", "reparam_conv")
        key = re.sub(
            r"^stages\.(\d+)\.blocks\.reparam_conv", r"stages.\1.pos_emb.reparam_conv", key
        )
        remapped[key] = tensor
    return remapped


class FastVLMVisionModel(nn.Module):
    """FastVLM vision encoder + projector for Core AI export.

    Combines FastViTHD (patched for the Neural Engine) with the mlp2x_gelu projector
    into a single module:

      Input:  pixel_values float32 [1, 3, 1024, 1024]
      Output: image_features [1, 256, hidden_size], in the parameters' dtype

    The input is fp32 per the Swift runner contract. The export loads the weights in
    fp32, so the encoder and projector run in fp32 and the converted graph stores fp32
    weights. Only the output becomes fp16, cast by the CastF16VisionEncoder wrapper in
    ``vlm/export.py``.

    The tower is timm's ``fastvit_mci3`` unless ``vision_tower`` is given. A tower passed
    in must be a timm FastVit in inference mode with ``config.mm_hidden_size`` output
    channels, for example a narrow one for tests. It is patched in place.
    """

    NUM_IMAGE_TOKENS = 256  # (1024 // 64)^2 — final_conv 16x16 output

    def __init__(self, config, vision_tower: nn.Module | None = None) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        mm_hidden = getattr(config, "mm_hidden_size", 3072)
        proj_type = getattr(config, "mm_projector_type", "mlp2x_gelu")

        # ---- Vision tower (FastViTHD) ----
        if vision_tower is None:
            vision_tower = timm.create_model(
                "fastvit_mci3", pretrained=False, inference_mode=True, num_classes=0
            )
        self.vision_tower = vision_tower
        # The patches match by class, so a class change in timm would skip them silently.
        if _patch_layernorm(self.vision_tower, LayerNorm2d) == 0:
            raise RuntimeError("FastVLM vision tower: no LayerNorm2d modules were replaced")
        if _patch_attention(self.vision_tower, Attention) == 0:
            raise RuntimeError("FastVLM vision tower: no Attention modules were replaced")

        # ---- Projector (mlp2x_gelu) ----
        match = re.match(r"^mlp(\d+)x_gelu$", proj_type)
        if match is None:
            raise ValueError(f"FastVLM projector: unsupported mm_projector_type {proj_type!r}")
        depth = int(match.group(1))
        layers: list[nn.Module] = [nn.Linear(mm_hidden, hidden_size)]
        for _ in range(1, depth):
            layers += [nn.GELU(), nn.Linear(hidden_size, hidden_size)]
        self.projector = nn.Sequential(*layers)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: float32 [1, 3, 1024, 1024]  (Swift runner contract)

        Returns:
            image_features: [1, 256, hidden_size] in the parameters' dtype (float32 in the
                export, where CastF16VisionEncoder then casts it to float16)
        """
        # Match the parameters' dtype (fp32 in the export, so this changes nothing there).
        x = pixel_values.to(dtype=next(self.parameters()).dtype)

        # FastViTHD forward — matches MobileCLIPVisionTower.feature_select()
        x = self.vision_tower.forward_features(x)  # [B, 3072, 16, 16]

        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).transpose(1, 2)  # [B, 256, 3072]

        # Project to LM embedding space
        x = self.projector(x)  # [B, 256, hidden_size]
        return x

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        config,
        dtype: torch.dtype = torch.float32,
    ) -> "FastVLMVisionModel":
        """Load FastVLMVisionModel weights from the HF safetensors checkpoint.

        Loads the FastViTHD vision tower and mlp2x_gelu projector weights
        from the model's safetensors files, applying the key mapping:

          Vision:    model.vision_tower.vision_tower.model.* -> vision_tower.* (renamed)
          Projector: model.mm_projector.N.*                  -> projector.N.*
        """
        model = cls(config).to(dtype=dtype)

        st_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        vision_weights: dict[str, torch.Tensor] = {}
        proj_weights: dict[str, torch.Tensor] = {}

        for path in st_files:
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():  # noqa: SIM118
                    t = f.get_tensor(key)
                    if t.is_floating_point() and t.dtype != dtype:
                        t = t.to(dtype)
                    if key.startswith(_VISION_PREFIX):
                        vision_weights[key.removeprefix(_VISION_PREFIX)] = t
                    elif key.startswith(_PROJECTOR_PREFIX):
                        # "model.mm_projector.0.weight" → "0.weight"
                        proj_weights[key.removeprefix(_PROJECTOR_PREFIX)] = t

        # Load vision tower (strict — all keys must match after renaming)
        model.vision_tower.load_state_dict(
            _remap_vision_keys(vision_weights, model.vision_tower), assign=True, strict=True
        )

        # Load projector (strict — all keys must match)
        model.projector.load_state_dict(proj_weights, assign=True, strict=True)

        return model
