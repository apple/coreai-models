# Vision-Language Models (VLMs)

Export recipes for vision-language models, exposed through the
`coreai.vlm.export` CLI. The export recipes are registered in
[`python/src/coreai_models/vlm/export.py`](../../python/src/coreai_models/vlm/export.py) in its `SUPPORTED_MODELS` table.

## Supported models

| Short-name | HuggingFace ID            | Notes                                    |
|------------|---------------------------|------------------------------------------|
| `qwen3-vl` | `Qwen/Qwen3-VL-2B-Instruct` | 448×448 vision encoder, f16 text decoder |
| `muse-glimmer-vl` | `meta-models/Muse-Glimmer-30B` | ViT-G/14 vision encoder, f16 text decoder |
| [`paddleocr-vl-1.6`](../paddleocr_vl/README.md) | `PaddlePaddle/PaddleOCR-VL-1.6` | Document region recognition |
| [`paddleocr-vl-1.8`](../paddleocr_vl/README.md) | `PaddlePaddle/PaddleOCR-VL-1.8` | Document region recognition |
| `fastvlm-0.5b` | `apple/FastVLM-0.5B` | FastViTHD (hybrid convolution and attention) vision encoder, f16 text decoder, 1024×1024 pad |
| `fastvlm-1.5b` | `apple/FastVLM-1.5B` | FastViTHD (hybrid convolution and attention) vision encoder, f16 text decoder, 1024×1024 pad |
| `fastvlm-7b`   | `apple/FastVLM-7B`   | FastViTHD (hybrid convolution and attention) vision encoder, f16 text decoder, 1024×1024 pad |

**FastVLM license:** the export recipe in this repository is licensed under the
[BSD-3-Clause license](../../LICENSE). The FastVLM model weights are subject to the Apple Machine
Learning Research Model License Agreement (Apple AMLR), which limits their use to non-commercial
research. Review it on the model's Hugging Face page
([0.5B](https://huggingface.co/apple/FastVLM-0.5B),
[1.5B](https://huggingface.co/apple/FastVLM-1.5B),
[7B](https://huggingface.co/apple/FastVLM-7B)) before exporting.

## Exporting

```bash
uv run coreai.vlm.export --list-models          # list supported VLMs
uv run coreai.vlm.export qwen3-vl               # full bundle (text + vision)
uv run coreai.vlm.export qwen3-vl --skip-vision # text decoder + embedding only
```

Options:

- `--max-context-length N` — KV cache context length (default: 4096)
- `--num-layers N` — truncate the text decoder to N layers (debugging)
- `--output-dir DIR` — bundle output directory (default: `<repo-root>/exports/`)
- `--overwrite` — overwrite existing output

## Bundle layout

The export produces a `<name>/` directory (`metadata.json` `kind=vlm`)
with asset roles consumed by the Swift runner's `ModelBundle`:

| Asset       | File             | Role                                            |
|-------------|------------------|-------------------------------------------------|
| `main`      | `<name>.aimodel` | Text decoder (`inputs_embeds`, stateful KV)     |
| `embedding` | `embed.aimodel`  | Token-embedding lookup (`input_ids → embeds`)   |
| `vision`    | `vision.aimodel` | Vision encoder (`pixel_values → image_features`)|
| —           | `tokenizer/`     | Embedded HuggingFace tokenizer                  |

PaddleOCR-VL [differs in two ways](../paddleocr_vl/README.md#bundle-layout): its vision asset
has one `encode_image_<size>` function per canvas size (`vision.image_sizes`, as Gemma 4), and
its decoder takes multimodal RoPE cos/sin in place of `position_ids`. On iOS the decoder embeds
its own tokens, so there is no `embedding` asset.

## Adding a model

For a standard bundle, add a `VLMSpec(...)` entry to `SUPPORTED_MODELS` in
[`vlm/export.py`](../../python/src/coreai_models/vlm/export.py) with the
HuggingFace ID, output name, image token id, and vision geometry (resolution,
patch/merge sizes, normalization stats). Models whose text decoder needs a
new architecture also require a class registered in
[`models/registry.py`](../../python/src/coreai_models/models/registry.py).

## Image preprocessing

The standard bundle’s vision encoder expects a fixed-size square input. How an arbitrary image
reaches that square is controlled by `image_strategy` in `metadata.json`:

| Strategy      | Behavior                                 | Use when                             |
|---------------|------------------------------------------|--------------------------------------|
| `stretch`     | Resize directly to target size           | Default. Works for most models.      |
| `center_crop` | Shortest-edge resize, then center crop   | CLIP-based vision towers             |
| `pad`         | Longest-edge resize, zero-pad remainder  | Models expecting preserved geometry (FastVLM) |

FastVLM uses `pad` because its training and ml-fastvlm's `predict.py` pad images
to a square with black fill.

The strategy is inferred from the model's `preprocessor_config.json` at export
time and written into the bundle's `metadata.json`. Override at runtime:

```bash
swift run -c release llm-runner --model vlm_bundle --image photo.jpg --image-strategy center_crop --prompt "your prompt"
```

### Original resolution in prompt

Some models (Qwen-VL family) benefit from knowing the original image
dimensions. When `include_image_info` is set in the bundle metadata (or
overridden via `--image-info on`), the original `W×H` is prepended to the
text prompt before tokenization.
