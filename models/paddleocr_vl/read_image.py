# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "coreai-core==1.0.0b3",
#     "torch==2.9.0",
#     "torchvision==0.24.0",
#     "transformers==5.27.0",
#     "scipy",
#     "pillow",
#     "numpy>=2.2,<3",
# ]
# ///

"""Recognize text in one image with a macOS PaddleOCR-VL Core AI export.

The bundle follows the Core AI VLM layout: ``vision.aimodel`` has one
``encode_image_<size>`` function per square canvas in ``vision.image_sizes``, ``embed.aimodel``
looks up tokens, and the decoder takes M-RoPE cos/sin (``language.overrides.mrope``).
"""

import argparse
import asyncio
import json
import math
from contextlib import AsyncExitStack
from pathlib import Path

import numpy as np
import torch
from coreai import runtime as rt
from coreai.authoring import AIModelAsset
from PIL import Image, ImageOps
from transformers import AutoTokenizer

# PaddleOCR-VL image processor defaults: the pixel budget of the resized image.
MIN_PIXELS = 112896
MAX_PIXELS = 1003520
# Swift's causalMaskSentinel, the value of a masked attention key.
MASKED = -40000.0
PROMPT = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]


def array(value):
    return rt.NDArray(data=np.ascontiguousarray(value))


async def call(model, name, **inputs):
    return await model.load_function(name)(inputs)


def ocr_size(width, height, block, largest):
    """The processor's resize: sides in whole ``block``s within the pixel budget, then scaled
    down, if needed, to fit the largest canvas."""
    if height < block:
        width, height = round(width * block / height), block
    if width < block:
        height, width = round(height * block / width), block
    w, h = round(width / block) * block, round(height / block) * block
    if h * w < MIN_PIXELS or h * w > MAX_PIXELS:
        budget, rounding = (
            (MIN_PIXELS, math.ceil) if h * w < MIN_PIXELS else (MAX_PIXELS, math.floor)
        )
        scale = math.sqrt(budget / (height * width))
        w, h = (max(block, rounding(x * scale / block) * block) for x in (width, height))
    if max(w, h) > largest:
        scale = largest / max(w, h)
        w, h = (max(block, math.floor(x * scale / block) * block) for x in (w, h))
    return w, h


def letterbox(image, vision):
    """``pixel_values [1, 3, S, S]`` in [0, 1] with the image at the top left, the matching
    ``attn_mask [1, N, 1, N]``, the canvas size and the merged-token grid ``(rows, cols)``."""
    patch, merge = vision["patch_size"], vision["pooling_kernel_size"]
    block = patch * merge
    sizes = vision["image_sizes"]
    w, h = ocr_size(image.width, image.height, block, sizes[-1])
    canvas = next(size for size in sizes if size >= max(w, h))
    pixels = np.zeros((1, 3, canvas, canvas), np.float16)
    resized = image.resize((w, h), Image.Resampling.BICUBIC)
    pixels[0, :, :h, :w] = (np.asarray(resized, np.float32) / 255).transpose(2, 0, 1)
    grid = canvas // patch
    real = np.zeros((grid, grid), bool)
    real[: h // patch, : w // patch] = True
    keys = np.where(real.reshape(-1), 0.0, MASKED).astype(np.float16)
    mask = np.broadcast_to(keys.reshape(1, -1, 1, 1), (1, grid * grid, 1, grid * grid))
    return pixels, mask, canvas, (h // block, w // block)


async def image_embeddings(models, vision, image):
    pixels, mask, canvas, (rows, cols) = letterbox(image, vision)
    out = await call(
        models["vision"],
        f"encode_image_{canvas}",
        pixel_values=array(pixels),
        attn_mask=array(mask),
    )
    features = next(iter(out.values())).numpy()[0]  # [T, hidden] over the canvas
    side = canvas // (vision["patch_size"] * vision["pooling_kernel_size"])
    real = features.reshape(side, side, -1)[:rows, :cols]
    return real.reshape(rows * cols, -1), rows, cols


def language_mrope(language):
    """The bundle's M-RoPE block. Older exports wrote ``language.mrope`` with ``head_dim``."""
    if "mrope" in language.get("overrides", {}):
        return language["overrides"]["mrope"]
    legacy = language["mrope"]
    return {**legacy, "rotary_dim": legacy["head_dim"], "mrope_interleaved": False}


def mrope_angles(positions, mrope):
    """``[L, 3]`` (time, row, column) positions -> ``[1, L, rotary_dim]`` angles."""
    if mrope["mrope_interleaved"]:
        raise ValueError("PaddleOCR-VL M-RoPE takes contiguous mrope_section chunks")
    rotary_dim = mrope["rotary_dim"]
    freq = mrope["rope_theta"] ** (-np.arange(0, rotary_dim, 2) / rotary_dim)
    axes = np.repeat(np.arange(3), mrope["mrope_section"])
    angles = positions[:, axes] * freq
    return np.concatenate([angles, angles], axis=-1)[None]


async def recognize(models, metadata, image, tokenizer):
    vision, language = metadata["vision"], metadata["language"]
    image_token = vision["image_token_id"]
    template = tokenizer.apply_chat_template(PROMPT, add_generation_prompt=True, tokenize=False)
    template = tokenizer(template, add_special_tokens=False)["input_ids"]
    visual, rows, cols = await image_embeddings(models, vision, image)
    start = template.index(image_token)
    ids = template[:start] + [image_token] * len(visual) + template[start + 1 :]
    capacity = language["max_context_length"]
    if len(ids) >= capacity:
        raise ValueError(f"OCR prompt has {len(ids)} tokens, exceeding the context of {capacity}")

    async def embed(ids):
        out = await call(models["embed"], "main", input_ids=array(np.array([ids], np.int32)))
        return out["embeddings"].numpy().copy()

    inputs = await embed(ids)
    inputs[0, start : start + len(visual)] = visual
    y, x = np.indices((rows, cols)).reshape(2, -1)
    after = len(template) - start - 1
    positions = np.vstack(
        [
            np.repeat(np.arange(start)[:, None], 3, axis=1),
            start + np.stack([np.zeros_like(x), y, x], axis=1),
            start + max(rows, cols) + np.repeat(np.arange(after)[:, None], 3, axis=1),
        ]
    )
    mrope = language_mrope(language)
    decoder = models["decoder"].load_function("main")
    # The KV cache shapes come from the decoder's state descriptors.
    state = {
        name: array(np.zeros(tuple(decoder.desc.state_descriptor(name).shape), np.float16))
        for name in decoder.desc.state_names
    }
    generated, length = [], len(ids)
    while length < capacity:
        angles = mrope_angles(positions, mrope)
        result = await decoder(
            dict(
                inputs_embeds=array(inputs),
                rope_cos=array(np.cos(angles).astype(np.float16)),
                rope_sin=array(np.sin(angles).astype(np.float16)),
                position_ids=array(np.arange(length, dtype=np.int32)[None]),
            ),
            state=state,
        )
        token = int(result["logits"].numpy().argmax())
        if token == tokenizer.eos_token_id:
            return tokenizer.decode(generated, skip_special_tokens=True)
        generated.append(token)
        inputs = await embed([token])
        positions = np.full((1, 3), positions.max() + 1)
        length += 1
    raise ValueError("OCR decoder reached its context limit before EOS")


async def detect_regions(image, layout_path):
    from types import SimpleNamespace

    from transformers import PPDocLayoutV4ImageProcessor

    processor = PPDocLayoutV4ImageProcessor()
    pixels = processor(images=image, return_tensors="pt").pixel_values.half().numpy()
    if layout_path.name == "layout_cpu_fp16.aimodel":
        options = rt.SpecializationOptions.cpu_only()
    else:
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(
            rt.ComputeUnitKind.gpu()
        )
    async with AIModelAsset.load(layout_path).executable(options) as detector:
        outputs = await call(detector, "main", pixel_values=array(pixels))
        raw = SimpleNamespace(
            **{k: torch.from_numpy(v.numpy().astype(np.float32)) for k, v in outputs.items()}
        )
    regions = processor.post_process_object_detection(
        raw, threshold=0.3, target_sizes=[(image.height, image.width)]
    )[0]
    for points in regions["polygon_points"]:
        # The processor returns TL, TR, BR, BL. Pillow QUAD takes TL, BL, BR, TR.
        quad = points.numpy()
        edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        size = (max(1, round(max(edges[0], edges[2]))), max(1, round(max(edges[1], edges[3]))))
        yield image.transform(
            size,
            Image.Transform.QUAD,
            quad[[0, 3, 2, 1]].flatten().tolist(),
            Image.Resampling.BICUBIC,
        )


async def read_image(image_path, ocr_dir, layout=None):
    metadata = json.loads((ocr_dir / "metadata.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(ocr_dir / "tokenizer", local_files_only=True)
    # The decoder's input length grows by one each token. Python's SpecializationOptions has no
    # `expectFrequentReshapes` (Swift sets it), so on the GPU each new length respecializes the
    # graph, Neural Engine compile included, and leaves files in the MPSGraph temp folder.
    options = rt.SpecializationOptions.cpu_only()

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    async with AsyncExitStack() as stack:
        models = {
            role: await stack.enter_async_context(
                AIModelAsset.load(ocr_dir / metadata["assets"][key]).executable(options)
            )
            for role, key in (("vision", "vision"), ("embed", "embedding"), ("decoder", "main"))
        }
        if layout is None:
            return await recognize(models, metadata, image, tokenizer)
        texts = [
            await recognize(models, metadata, region, tokenizer)
            async for region in detect_regions(image, layout)
        ]
        return "\n".join(texts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--layout", type=Path, help="Optional PP-DocLayoutV4 GPU or CPU export")
    args = parser.parse_args()
    print(asyncio.run(read_image(args.image, args.ocr, args.layout)))
