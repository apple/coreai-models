from pathlib import Path

import torch
from coreai_torch import TorchConverter
from safetensors import safe_open
from transformers import AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from coreai_models.export.paddleocr_vl.config import BUCKET_GRIDS, BUCKETS
from coreai_models.models.paddleocr_vl import DTYPE
from coreai_models.models.siglip import SiglipVisionEncoder, build_vision_geometry

from .config import require_model_config
from .conversion import add_named_exported_program, decompose_exported_program


def load_config_and_weights(checkpoint):
    print("LOAD CONFIG")

    config = AutoConfig.from_pretrained(
        checkpoint,
        trust_remote_code=True,
    )

    require_model_config(config)

    weights_path = checkpoint / "model.safetensors"

    print(
        "weights:",
        weights_path,
    )

    return (
        config,
        weights_path,
    )


def load_source_visual(
    config,
    weights_path: Path,
):
    print("LOAD VISION SOURCE")

    VisionModelClass = get_class_from_dynamic_module(
        ("modeling_paddleocr_vl.PaddleOCRVisionModel"),
        weights_path.parent,
    )

    visual = VisionModelClass(config.vision_config)

    visual_state = {}

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as f:
        visual_keys = [
            key
            for key in f.keys()  # noqa: SIM118 (safe_open)
            if key.startswith("visual.")
        ]

        print(
            "visual tensor count:",
            len(visual_keys),
        )

        if not visual_keys:
            raise RuntimeError("No visual.* tensors found")

        for key in visual_keys:
            visual_state[key[len("visual.") :]] = f.get_tensor(key)

    incompatible = visual.load_state_dict(
        visual_state,
        strict=False,
    )

    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "missing:",
            incompatible.missing_keys,
        )

        print(
            "unexpected:",
            incompatible.unexpected_keys,
        )

        raise RuntimeError("Vision state_dict mismatch")

    visual.eval()

    return visual


def make_vision_bucket_inputs(
    visual,
    buckets=None,
) -> dict[
    int,
    tuple[torch.Tensor, ...],
]:
    print("MAKE VISION BUCKET INPUTS")

    result = {}

    torch.manual_seed(1234)

    for n in BUCKETS if buckets is None else buckets:
        grid_h, grid_w = BUCKET_GRIDS[n]

        if grid_h * grid_w != n:
            raise RuntimeError(f"Bad grid for N={n}: {grid_h}x{grid_w}")

        pixel_values = torch.empty(
            (
                1,
                n,
                3,
                14,
                14,
            ),
            dtype=DTYPE,
        ).uniform_(
            -1.0,
            1.0,
        )

        (
            pos_embed,
            rope_cos,
            rope_sin,
        ) = build_vision_geometry(
            visual.vision_model,
            grid_h,
            grid_w,
        )

        vision_key_bias = torch.zeros(
            1,
            n,
            1,
            1,
            dtype=DTYPE,
        )

        result[n] = (
            pixel_values,
            pos_embed.to(DTYPE),
            rope_cos.to(DTYPE),
            rope_sin.to(DTYPE),
            vision_key_bias,
        )

        print(f"N={n:<4} grid={grid_h}x{grid_w}")

    return result


def export_vision(config, weights, output, *, mode):
    visual = load_source_visual(config, weights).half().eval()
    model = SiglipVisionEncoder(visual.vision_model).eval()
    inputs = make_vision_bucket_inputs(visual, [640])[640]
    patches = torch.export.Dim("patches", min=4, max=5120)
    program = torch.export.export(
        model, inputs, dynamic_shapes=tuple({1: patches} for _ in inputs), strict=False
    )
    converter = TorchConverter(mode=mode)
    add_named_exported_program(
        converter,
        decompose_exported_program(program),
        entrypoint_name="vision",
        input_names=["pixel_values", "pos_embed", "rope_cos", "rope_sin", "vision_key_bias"],
        output_names=["vision_hidden_states"],
    )
    asset = converter.to_coreai()
    asset.save_asset(output)
