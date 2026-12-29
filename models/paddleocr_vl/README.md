# PaddleOCR-VL

PaddleOCR-VL recognizes text in cropped document images using Core AI.

## Supported Models

| Model | Parameters (checkpoint) | macOS | iOS |
| --- | ---: | --- | --- |
| [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.96B | Yes | Yes |
| [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | 0.96B | Yes | Yes |

## Export models

Follow the [repository requirements](../../README.md#requirements) and run from the repository root.

```bash
# macOS
uv run coreai.vlm.export paddleocr-vl-1.8 --output-dir ./my-models/

# iOS
uv run coreai.vlm.export paddleocr-vl-1.6 --platform iOS --compression int4
```

## Bundle layout

The export writes a `kind: vlm` bundle to `<output-dir>/macos/<name>/` or `<output-dir>/ios/<name>/`, where `<name>` is `paddleocr_vl_1_6` or `paddleocr_vl_1_8`, with an `_int4` or `_fp16` suffix for those presets. The default preset is `int8`.

| Asset | File | macOS | iOS |
| --- | --- | --- | --- |
| `main` | `<name>.aimodel` | GPU decoder over `inputs_embeds`, stateful `k_cache`/`v_cache` | Neural Engine decoder in the iOS LLM layout (`load_embeddings`, `gather_embeddings`, `extend`, `prompt_opt`) |
| `embedding` | `embed.aimodel` | Token lookup (`input_ids` → `embeddings`) | — (the decoder embeds its own tokens) |
| `vision` | `vision.aimodel` | Vision encoder and projector | Same |

The vision asset has one `encode_image_<size>` function per square canvas in `vision.image_sizes` (448, 672 and 896 px), the layout of the [Gemma 4 vision encoder](../gemma4/README.md). The caller draws the image at the top left of the smallest canvas that holds it, in whole 28 px blocks, and passes `attn_mask` to mask the padding patches. The function returns one token per 2×2 patch block of the canvas; the caller keeps the top-left blocks covered by the image. Normalization, the position table resized to the image's patch grid, 2D RoPE, the 2×2 merge and the projector run in the graph, in the channels-first layout with 1×1 convolutions that the Neural Engine runs.

The decoders take PaddleOCR's multimodal RoPE as `rope_cos`/`rope_sin` inputs, from the (time, row, column) position of each token; `language.overrides.mrope` in `metadata.json` holds the frequencies (`rotary_dim` is the head dim, and `mrope_interleaved` is false: each axis takes a contiguous chunk of `mrope_section`). The Swift runner does not compute these positions yet, so it cannot drive this decoder; [`read_image.py`](read_image.py) shows the host side.

## Recognize text in an image on macOS

Export [PP-DocLayoutV4](../pp_doclayout_v4/README.md) to detect text regions in a photo and read them in order. For an already cropped region, omit `--layout`.

```bash
USE_OS_COREAI=1 uv run models/paddleocr_vl/read_image.py photo.jpg \
    --layout exports/pp_doclayout_v4/layout_fp16.aimodel --ocr ./my-models/macos/paddleocr_vl_1_8
```

## Evaluation

Greedy OCR output on 18 crops (10 document regions and eight synthetic samples), compared with the original BF16 checkpoint and with the text each crop was made from. BF16 itself matches the source text on 13 (1.6) and 14 (1.8) of the 18 crops. Its misses on 1.6 are three spacing differences, `\(\pm\)` for `±`, and one crop that shows more text than its source string.

The [`int8`](paddleocr_vl_int8.yaml) and [`int4`](paddleocr_vl_int4.yaml) recipes compress the decoder per platform:

- **macOS (GPU):** per-block linear quantization, block 32, of the decoder and the token table.
- **iOS (Neural Engine):** k-means palettization of the decoder: 8-bit per tensor (`int8`), or 4-bit with one table per 8 output channels (`int4`). The Neural Engine does not run per-block quantized weights.

In both, the vision projector MLP is palettized to 8 or 4 bits, and the vision encoder stays float16.

| Model | Compression | Platform | Export size (MB)¹ | Bundle BPW² | Matches BF16 | Matches source text |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PaddleOCR-VL-1.6 | none (`float16`) | macOS | 1,814.8 | 15.15 | 18/18 | 13/18 |
| PaddleOCR-VL-1.6 | `int8` | macOS | 1,351.4 | 11.28 | 18/18 | 13/18 |
| PaddleOCR-VL-1.6 | `int4` | macOS | 1,158.1 | 9.66 | 17/18 | 13/18 |
| PaddleOCR-VL-1.6 | none (`float16`) | iOS | 1,820.8 | 15.20 | 18/18 | 13/18 |
| PaddleOCR-VL-1.6 | `int8` | iOS | 1,328.6 | 11.09 | 18/18 | 13/18 |
| PaddleOCR-VL-1.6 | `int4` | iOS | 1,136.4 | 9.48 | 18/18 | 13/18 |
| PaddleOCR-VL-1.8 | `int8` | macOS | 1,351.4 | 11.28 | 18/18 | 14/18 |
| PaddleOCR-VL-1.8 | `int4` | macOS | 1,158.1 | 9.66 | 17/18 | 15/18 |
| PaddleOCR-VL-1.8 | `int8` | iOS | 1,328.6 | 11.09 | 17/18 | 14/18 |
| PaddleOCR-VL-1.8 | `int4` | iOS | 1,136.4 | 9.48 | 17/18 | 15/18 |

¹ All assets except the tokenizer, in 10⁶ bytes.
² Bundle BPW = 8 × export size in bytes / 958,588,736 checkpoint parameters.

The macOS rows ran on the Python runtime's CPU, as [`read_image.py`](read_image.py) does. The iOS rows ran the iOS bundles on a Mac's Neural Engine, with each decoder call's `in_step` on a multiple of its query length, as the Swift static-shape engine sends it. For every iOS decoder, `xcrun coreai-build compile --platform iOS --preferred-compute neural-engine --architecture h17p` places all 24 functions on the Neural Engine.
