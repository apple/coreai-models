# PP-DocLayoutV3

[PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors) detects bounding boxes on a document page and predicts their reading order. The FP16 export runs on the GPU on macOS and iOS.

## Setup

Install `uv` and follow the [repository requirements](../../README.md#requirements). Run the export from the repository root.

## Export

```bash
uv run models/pp_doclayout_v3/export.py
```

## Running

Preprocess the image with the checkpoint image processor and cast the pixel tensor to FP16. The expected shape is `[1, 3, 800, 800]`.

Run the frontend to score region proposals, pass the top 300 proposal indices to the query lookup, then run the six decoder layers with reference-box refinement. The frontend’s final detection heads return classes, boxes, and pairwise reading-order scores. [Exported functions](../../python/src/coreai_models/export/pp_doclayout/export.py)

## Evaluation

On the [example page](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/layout_demo.jpg), the FP32 PyTorch checkpoint detected 13 regions at the PaddleOCR-VL layout score threshold of 0.3. We paired GPU detections with reference detections in reading order and computed mean box IoU.

| Device | Regions matching class and reading order | Mean box IoU |
| --- | ---: | ---: |
| M4 Pro | 13/13 | 0.992 |
| iPhone 16 Pro Max | 13/13 | 0.992 |
