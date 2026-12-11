from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

DTYPE = torch.float16


def copy_tensor_(
    target: torch.Tensor,
    source: torch.Tensor,
):
    with torch.no_grad():
        target.copy_(
            source.to(
                device=target.device,
                dtype=target.dtype,
            )
        )


def rotate_half(
    x: torch.Tensor,
) -> torch.Tensor:
    half = x.shape[-1] // 2

    return torch.cat(
        (
            -x[..., half:],
            x[..., :half],
        ),
        dim=-1,
    )


def apply_selected_mrope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    q = q * rope_cos + rotate_half(q) * rope_sin

    k = k * rope_cos + rotate_half(k) * rope_sin

    return (
        q,
        k,
    )


class ProjectorNormCoreAI(nn.Module):
    def __init__(self):
        super().__init__()

        self.pre_norm = nn.LayerNorm(
            1152,
            eps=1e-5,
            dtype=DTYPE,
        )

    def forward(
        self,
        vision_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.pre_norm(vision_hidden_states)


class ProjectorMLPCoreAI(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear_1 = nn.Conv2d(
            in_channels=4608,
            out_channels=4608,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
            dtype=DTYPE,
        )

        self.linear_2 = nn.Conv2d(
            in_channels=4608,
            out_channels=1024,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
            dtype=DTYPE,
        )

    def forward(
        self,
        projector_mlp_input: torch.Tensor,
    ) -> torch.Tensor:
        x = self.linear_1(projector_mlp_input)

        # Keep the same GELU semantics that passed
        # the standalone h17p AOT probe.
        x = F.gelu(x)

        x = self.linear_2(x)

        return x


def load_projector_norm_weights(
    model: ProjectorNormCoreAI,
    weights_path: Path,
):
    print("LOAD PROJECTOR NORM WEIGHTS")

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as f:
        keys = set(f.keys())

        required = [
            "mlp_AR.pre_norm.weight",
            "mlp_AR.pre_norm.bias",
        ]

        for key in required:
            if key not in keys:
                raise RuntimeError(f"Missing projector tensor: {key}")

        copy_tensor_(
            model.pre_norm.weight,
            f.get_tensor("mlp_AR.pre_norm.weight"),
        )

        copy_tensor_(
            model.pre_norm.bias,
            f.get_tensor("mlp_AR.pre_norm.bias"),
        )

    print(
        "pre_norm.weight:",
        tuple(model.pre_norm.weight.shape),
    )

    print(
        "pre_norm.bias:",
        tuple(model.pre_norm.bias.shape),
    )


def load_projector_mlp_weights(
    model: ProjectorMLPCoreAI,
    weights_path: Path,
):
    print("LOAD PROJECTOR MLP WEIGHTS")

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as f:
        keys = set(f.keys())

        required = [
            "mlp_AR.linear_1.weight",
            "mlp_AR.linear_1.bias",
            "mlp_AR.linear_2.weight",
            "mlp_AR.linear_2.bias",
        ]

        for key in required:
            if key not in keys:
                raise RuntimeError(f"Missing projector tensor: {key}")

        copy_tensor_(
            model.linear_1.weight,
            f.get_tensor("mlp_AR.linear_1.weight").unsqueeze(-1).unsqueeze(-1),
        )

        copy_tensor_(
            model.linear_1.bias,
            f.get_tensor("mlp_AR.linear_1.bias"),
        )

        copy_tensor_(
            model.linear_2.weight,
            f.get_tensor("mlp_AR.linear_2.weight").unsqueeze(-1).unsqueeze(-1),
        )

        copy_tensor_(
            model.linear_2.bias,
            f.get_tensor("mlp_AR.linear_2.bias"),
        )

    print(
        "linear_1 Conv2d:",
        tuple(model.linear_1.weight.shape),
    )

    print(
        "linear_2 Conv2d:",
        tuple(model.linear_2.weight.shape),
    )


class TextEmbeddingCoreAI(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        padding_idx: int | None,
    ):
        super().__init__()

        self.embed_tokens = nn.Embedding(
            vocab_size,
            hidden_size,
            padding_idx=padding_idx,
            dtype=DTYPE,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.embed_tokens(token_ids)


def load_embedding_weights(
    model: TextEmbeddingCoreAI,
    weights_path: Path,
):
    print("LOAD EMBEDDING WEIGHTS")

    key = "model.embed_tokens.weight"

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as f:
        if key not in set(f.keys()):
            raise RuntimeError(f"Missing tensor: {key}")

        copy_tensor_(
            model.embed_tokens.weight,
            f.get_tensor(key),
        )

    print(
        key,
        tuple(model.embed_tokens.weight.shape),
    )
