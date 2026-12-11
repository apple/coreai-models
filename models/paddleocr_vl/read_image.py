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

"""Recognize text in one image with a macOS PaddleOCR-VL Core AI export."""

import argparse
import asyncio
import json
import math
import re
from contextlib import AsyncExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from coreai import runtime as rt
from coreai.authoring import AIModelAsset
from PIL import Image, ImageOps


def array(value):
    return rt.NDArray(data=np.ascontiguousarray(value))


async def call(model, name, **inputs):
    return await model.load_function(name)(inputs)


def patch_grid(image, config):
    patch = config["patch_size"]
    factor = patch * config["spatial_merge_size"]
    w, h = image.size
    if h < factor:
        w, h = round(w * factor / h), factor
    if w < factor:
        h, w = round(h * factor / w), factor
    rw, rh = round(w / factor) * factor, round(h / factor) * factor
    for key, rounding, outside in [
        ("min_pixels", math.ceil, rh * rw < config["min_pixels"]),
        ("max_pixels", math.floor, rh * rw > config["max_pixels"]),
    ]:
        if outside:
            scale = math.sqrt(config[key] / (h * w))
            rw, rh = [max(factor, rounding(x * scale / factor) * factor) for x in (w, h)]
    # A very narrow crop can hit the one-cell minimum on its short side.
    if rw * rh > config["max_pixels"]:
        if rw >= rh:
            rw = config["max_pixels"] // (rh * factor) * factor
        else:
            rh = config["max_pixels"] // (rw * factor) * factor
    gw, gh = rw // patch, rh // patch
    rgb = np.asarray(image.resize((rw, rh), Image.Resampling.BICUBIC), dtype=np.float32) / 127.5 - 1
    patches = rgb.reshape(gh, patch, gw, patch, 3).transpose(0, 2, 4, 1, 3)
    return patches.reshape(1, gh * gw, 3, patch, patch).astype(np.float16), gh, gw


async def image_embeddings(models, base, config, image):
    pixels, h, w = patch_grid(image, config)
    n = h * w
    capacity = next((b for b in config["buckets"] if b >= n), None)
    if capacity is None:
        raise ValueError(f"Image grid {h} x {w} exceeds the exported projector capacity")
    pos = F.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
    y, x = np.indices((h, w)).reshape(2, n)
    freq = 10000.0 ** (-np.arange(18) / 18)
    phase = np.tile(np.concatenate([y[:, None] * freq, x[:, None] * freq], axis=1), (1, 2))[None]
    vision = await call(
        models["vision"],
        "vision",
        pixel_values=array(pixels),
        pos_embed=array(pos.permute(0, 2, 3, 1).reshape(1, n, 1152).half().numpy()),
        rope_cos=array(np.cos(phase).astype(np.float16)),
        rope_sin=array(np.sin(phase).astype(np.float16)),
        vision_key_bias=array(np.zeros((1, n, 1, 1), np.float16)),
    )
    padded = np.zeros((1, capacity, 1152), np.float16)
    padded[:, :n] = vision["vision_hidden_states"].numpy().reshape(1, n, 1152)
    norm = await call(models["norm"], f"n{capacity}", vision_hidden_states=array(padded))
    patches = norm["normalized_vision_hidden_states"].numpy()[0, :n]
    groups = (
        patches.reshape(h // 2, 2, w // 2, 2, 1152).transpose(0, 2, 1, 3, 4).reshape(n // 4, 4608)
    )
    packed = np.zeros((1, 4608, 1, capacity // 4), np.float16)
    packed[0, :, 0, : n // 4] = groups.T
    projected = await call(models["mlp"], f"n{capacity}", projector_mlp_input=array(packed))
    return (
        projected["image_embeddings_bc1s"].numpy()[0, :, 0, : n // 4].T.copy(),
        h // 2,
        w // 2,
    )


def decode(ids, runtime):
    data = bytearray()
    for token in ids:
        if token in runtime["special_token_ids"]:
            continue
        piece = runtime["token_pieces"][token]
        if re.fullmatch(r"<0x[\da-fA-F]{2}>", piece):
            data.append(int(piece[3:5], 16))
        else:
            data.extend(piece.replace("▁", " ").encode())
    return data.decode(errors="replace").removeprefix(" ")


async def recognize(models, runtime, base, image):
    template = runtime["template_ids"]
    cfg = runtime["decoder"]
    capacity = max(cfg["cache_lengths"])
    vision = runtime["vision"]
    # Each merged patch occupies one KV slot. Leave room for generated text.
    cell_size = vision["patch_size"] * vision["spatial_merge_size"]
    max_pixels = (capacity - (len(template) - 1) - 128) * cell_size**2
    vision = dict(vision, max_pixels=min(vision["max_pixels"], max_pixels))
    visual, h, w = await image_embeddings(models, base, vision, image)
    start = template.index(runtime["image_token_id"])
    ids = template[:start] + [runtime["image_token_id"]] * len(visual) + template[start + 1 :]

    async def embed(ids):
        result = await call(models["embed"], "main", token_ids=array(np.array([ids], np.int32)))
        return result["token_embeddings"].numpy().copy().reshape(1, len(ids), 1, 1024)

    inputs = await embed(ids)
    inputs[0, start : start + len(visual), 0] = visual
    y, x = np.indices((h, w)).reshape(2, -1)
    positions = np.vstack(
        [
            np.repeat(np.arange(start)[:, None], 3, axis=1),
            start + np.stack([np.zeros_like(x), y, x], axis=1),
            start + max(h, w) + np.repeat(np.arange(len(template) - start - 1)[:, None], 3, axis=1),
        ]
    )
    freq = cfg["rope_theta"] ** (-np.arange(64) / 64)
    axes = np.repeat(np.arange(3), cfg["mrope_section"])
    state = {
        k: array(np.zeros((18, 1, 2, capacity, 128), np.float16))
        for k in ("key_cache", "value_cache")
    }
    fn = models["decoder"].load_function("main")
    generated = []
    length = len(ids)
    if length > capacity:
        raise ValueError(f"OCR prompt has {length} tokens, exceeding cache length {capacity}")
    while length <= capacity:
        angles = np.tile(positions[:, axes] * freq, (1, 2))[None, None]
        result = await fn(
            dict(
                transformer_input=array(inputs),
                rope_cos=array(np.cos(angles).astype(np.float16)),
                rope_sin=array(np.sin(angles).astype(np.float16)),
                position_ids=array(np.arange(length, dtype=np.int32)[None]),
            ),
            state=state,
        )
        token = int(result["logits"].numpy().argmax())
        if token == runtime["eos_token_id"]:
            return decode(generated, runtime)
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
    runtime = json.loads((ocr_dir / "paddleocr_runtime.json").read_text())
    table = np.fromfile(ocr_dir / "vision_pos_base.f32", dtype="<f4").reshape(27, 27, 1152)
    base = torch.from_numpy(table).permute(2, 0, 1)[None]
    options = rt.SpecializationOptions.cpu_only()

    async def load(stack, folder, pattern, options):
        matches = list(folder.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one {pattern} in {folder}, found {len(matches)}")
        return await stack.enter_async_context(AIModelAsset.load(matches[0]).executable(options))

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    async with AsyncExitStack() as stack:
        models = {
            key: await load(stack, ocr_dir, pattern, options)
            for key, pattern in [
                ("vision", "vision.aimodel"),
                ("norm", "projector_norm_fp16.aimodel"),
                ("mlp", "projector_mlp_*.aimodel"),
                ("embed", "embed_*.aimodel"),
                ("decoder", "decoder_macos_*.aimodel"),
            ]
        }
        if layout is None:
            return await recognize(models, runtime, base, image)
        texts = [
            await recognize(models, runtime, base, region)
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
