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

## Recognize text in an image on macOS

Export [PP-DocLayoutV4](../pp_doclayout_v4/README.md) to detect text regions in a photo and read them in order. For an already cropped region, omit `--layout`.

```bash
USE_OS_COREAI=1 uv run models/paddleocr_vl/read_image.py photo.jpg \
    --layout exports/pp_doclayout_v4/layout_fp16.aimodel --ocr ./my-models/macos/paddleocr_vl_1_8
```

## Evaluation

Exact text matches compare greedy OCR output with the original BF16 checkpoint on 18 crops (10 document regions and eight synthetic samples).

| Model | Decoder / projector MLP | Bundle BPW¹ | Platform | Export size (MB) | Exact text matches |
| --- | --- | ---: | --- | ---: | ---: |
| PaddleOCR-VL-1.6 | none (`float16`) | 15.14 | macOS | 1,814.2 | 18/18 |
| PaddleOCR-VL-1.6 | [`int8` / 8-bit palette](paddleocr_vl_int8.yaml) | 11.27 | macOS | 1,350.9 | 18/18 |
| PaddleOCR-VL-1.6 | [`int4` / 4-bit palette](paddleocr_vl_int4.yaml) | 9.66 | macOS | 1,157.5 | 17/18 |
| PaddleOCR-VL-1.6 | none (`float16`) | 15.15 | iOS | 1,815.2 | 18/18 |
| PaddleOCR-VL-1.6 | [`int8` / 8-bit palette](paddleocr_vl_int8.yaml) | 11.28 | iOS | 1,351.9 | 18/18 |
| PaddleOCR-VL-1.6 | [`int4` / 4-bit palette](paddleocr_vl_int4.yaml) | 9.67 | iOS | 1,159.1 | 17/18 |
| PaddleOCR-VL-1.8 | [`int8` / 8-bit palette](paddleocr_vl_int8.yaml) | 11.27 | macOS | 1,350.9 | 18/18 |
| PaddleOCR-VL-1.8 | [`int4` / 4-bit palette](paddleocr_vl_int4.yaml) | 9.66 | macOS | 1,157.5 | 17/18 |
| PaddleOCR-VL-1.8 | [`int8` / 8-bit palette](paddleocr_vl_int8.yaml) | 11.28 | iOS | 1,351.9 | 18/18 |
| PaddleOCR-VL-1.8 | [`int4` / 4-bit palette](paddleocr_vl_int4.yaml) | 9.67 | iOS | 1,159.1 | 17/18 |

¹ Bundle BPW = 8 × export size in bytes / 958,588,736 checkpoint parameters.
