# PP-DocLayoutV4

[PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors) detects quadrilateral regions on a document page and predicts their reading order. The default FP16 export targets the GPU on macOS and iOS.

## Setup

Install `uv` and follow the [repository requirements](../../README.md#requirements). Run the export from the repository root.

The repository pins Transformers 5.12.1, which has no PP-DocLayoutV4 model. The export script declares `transformers==5.27.0` in its inline script metadata, so `uv run` builds an environment with that version, as the SAM 3 and Parakeet scripts do.

## Export

```bash
uv run models/pp_doclayout_v4/export.py

# CPU-only specialization
uv run models/pp_doclayout_v4/export.py --cpu-only
```

## Running

Preprocess the image with the checkpoint image processor and cast the pixel tensor to FP16. The expected shape is `[1, 3, 800, 800]`.

For CPU-only inference in a Swift app, include `layout_cpu_fp16.aimodel` as a bundle resource and load it with CPU-only specialization.

```swift
import CoreAI
import Foundation

guard let url = Bundle.main.url(forResource: "layout_cpu_fp16", withExtension: "aimodel") else {
    throw CocoaError(.fileNoSuchFile)
}
let detector = try await AIModel(contentsOf: url, options: .cpuOnly)
```

For GPU inference, load `layout_fp16.aimodel` with `SpecializationOptions(preferredComputeUnitKind: .gpu)`. Both assets expose `main` with the input `pixel_values`. The checkpoint image processor converts the predicted quadrilaterals and order scores into regions sorted in reading order.

## Evaluation

We compared the default FP16 export on GPU with the FP32 PyTorch checkpoint on the [example page](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/layout_demo.jpg) at a score threshold of 0.3. Box IoU uses the enclosing boxes of regions paired in reading order.

| Device | Regions matching class and reading order | Mean box IoU |
| --- | ---: | ---: |
| M4 Pro | 16/16 | 0.982 |
| iPhone 16 Pro Max | 16/16 | 0.984 |
