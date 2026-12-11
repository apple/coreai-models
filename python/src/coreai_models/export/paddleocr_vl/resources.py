from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
from transformers import AutoProcessor

from coreai_models.export.paddleocr_vl.config import (
    BUCKET_GRIDS,
    BUCKETS,
    DECODER_CACHE_LENGTHS,
    DECODER_QUERY_LENGTHS,
    MAX_CONTEXT,
    MAX_PIXELS,
    MIN_PIXELS,
    PATCH_SIZE,
    SPATIAL_MERGE_SIZE,
)


def make_prompt_template(processor):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": "OCR:",
                },
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    tokenizer = processor.tokenizer

    ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    return prompt, ids


def dump_vision_position_embedding(output_dir: Path, model_path: Path):
    candidates = []

    with safe_open(
        model_path,
        framework="pt",
        device="cpu",
    ) as f:
        for key in f.keys():  # noqa: SIM118 (safe_open)
            if not key.endswith("position_embedding.weight"):
                continue

            if "packing_position_embedding" in key:
                continue

            tensor = f.get_tensor(key)

            if tuple(tensor.shape) == (
                729,
                1152,
            ):
                candidates.append(
                    (
                        key,
                        tensor,
                    )
                )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected one [729,1152] "
            "vision position embedding.\n"
            + "\n".join(f"{key}: {tuple(t.shape)}" for key, t in candidates)
        )

    key, tensor = candidates[0]

    print(
        "vision position embedding:",
        key,
        tuple(tensor.shape),
    )

    array = tensor.float().cpu().numpy().astype("<f4")

    array.tofile(output_dir / "vision_pos_base.f32")


def dump_runtime_json(output_dir: Path, checkpoint: Path, config, revision: str):
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)

    tokenizer = processor.tokenizer

    prompt, template_ids = make_prompt_template(processor)

    image_token_id = int(config.image_token_id)

    vision_start_token_id = int(config.vision_start_token_id)

    vision_end_token_id = int(config.vision_end_token_id)

    eos_token_id = int(tokenizer.eos_token_id)

    vocab_size = int(config.vocab_size)

    image_count = template_ids.count(image_token_id)

    if image_count != 1:
        raise RuntimeError(f"Template must contain exactly one image token, got {image_count}")

    pieces = []

    for token_id in range(vocab_size):
        piece = tokenizer.convert_ids_to_tokens(token_id)

        if piece is None:
            piece = ""

        pieces.append(str(piece))

    runtime = {
        "revision": revision,
        "vocab_size": vocab_size,
        "image_token_id": image_token_id,
        "vision_start_token_id": vision_start_token_id,
        "vision_end_token_id": vision_end_token_id,
        "eos_token_id": eos_token_id,
        "template_ids": [int(x) for x in template_ids],
        "special_token_ids": sorted(int(x) for x in tokenizer.all_special_ids),
        "token_pieces": pieces,
        "vision": {
            "buckets": BUCKETS,
            "bucket_grids": BUCKET_GRIDS,
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
            "patch_size": PATCH_SIZE,
            "spatial_merge_size": SPATIAL_MERGE_SIZE,
        },
        "decoder": {
            "head_dim": 128,
            "rope_theta": 500000.0,
            "mrope_section": [
                16,
                24,
                24,
            ],
            "cache_lengths": list(DECODER_CACHE_LENGTHS),
            "query_lengths": list(DECODER_QUERY_LENGTHS),
            "max_context": MAX_CONTEXT,
        },
        "prompt": prompt,
    }

    with open(
        output_dir / "paddleocr_runtime.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            runtime,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    print()
    print("prompt:")
    print(repr(prompt))

    print(
        "template ids:",
        template_ids,
    )

    print(
        "image token:",
        image_token_id,
    )

    print(
        "eos:",
        eos_token_id,
    )
