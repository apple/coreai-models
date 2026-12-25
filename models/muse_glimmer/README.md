# Muse Glimmer

Meta's Muse Glimmer 30B (1.0 and 1.5) for on-device agentic tasks via Core AI. Apache 2.0 license.

## Supported Models

| Model                | Parameters | Context | macOS | iOS |
| -------------------- | ---------- | ------- | ----- | --- |
| Muse-Glimmer-30B     | ~29.6B     | 131072  | Yes   | No  |
| Muse-Glimmer-1.5-30B | ~29.6B     | 131072  | Yes   | No  |

## Muse Glimmer 1.5

1.5 keeps the 1.0 text architecture and exports through the same decoder. It is an instruct
checkpoint: `llm-runner` applies its chat template by default.

| Preset                      | Checkpoint                    | Weights                            |
| --------------------------- | ----------------------------- | ---------------------------------- |
| `muse-glimmer-1.5-30b`      | `Muse-Glimmer-1.5-30B` (BF16) | int4, per block of 32              |
| `muse-glimmer-1.5-30b-int4` | `Muse-Glimmer-1.5-30B-INT4`   | Meta's QAT int4 codes, as trained  |
| `muse-glimmer-1.5-vl`       | `Muse-Glimmer-1.5-30B` (BF16) | text decoder and ViT-G/14 encoder  |

`muse-glimmer-1.5-30b-int4` uses `--compression native_quantized`: it exports the checkpoint's 4-bit
codes and scales as they are. Re-quantizing at a smaller group size costs about 3% perplexity, per
Meta. Only the text model is exported, with float16 activations and KV cache.

Not supported yet: contexts past 131072 tokens, images larger than 448×448, video, and the 1.5
drafter (`--with-drafter` is refused for 1.5).

## Vision-Language Model (VLM)

The VLM variants add a ViT-G/14 vision encoder for image understanding tasks.

```bash
uv run coreai.vlm.export muse-glimmer-vl      # 1.0
uv run coreai.vlm.export muse-glimmer-1.5-vl  # 1.5
```

See [VLM README](../vlm/README.md) for bundle layout and usage.

## Setup to export models

If you haven't installed `uv`, install it by
```bash
brew install uv
```

## Export models

```bash
# Defaults to macOS variant
uv run coreai.llm.export muse-glimmer-30b       # 1.0
uv run coreai.llm.export muse-glimmer-1.5-30b   # 1.5, int4 per block of 32
uv run coreai.llm.export muse-glimmer-1.5-30b-int4  # 1.5, Meta's QAT int4 codes
```

The export memory-maps the weights from a temporary directory under `TMPDIR` (not `--output-dir`).
It needs about 60 GB free there for `muse-glimmer-30b` and `muse-glimmer-1.5-30b` (BF16 checkpoint),
and about 30 GB for `muse-glimmer-1.5-30b-int4`.

**Options:**

```bash
# Full precision
uv run coreai.llm.export muse-glimmer-30b --compression none

# Custom output directory
uv run coreai.llm.export muse-glimmer-30b --output-dir ./my-models/

# Preview resolved config without exporting
uv run coreai.llm.export muse-glimmer-30b --dry-run
```

## Run a Core AI Language Model

### In your iOS and macOS applications via Foundation Models

```swift
import FoundationModels
import CoreAILanguageModels

let model = try await CoreAILanguageModel(resourcesAt: modelURL)

let session = LanguageModelSession(model: model)

let response = try await session.respond(to: "What is quantum computing?")

print(response)
```

### On your Mac using built-in Command Line Tool

```bash
swift run -c release llm-runner --model path/to/exported_model --prompt "Hello"
```

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model path/to/exported_model
```

Defaults: 512 prompt tokens, 1024 generation tokens, 5 trials. Override with `-p`, `-g`, and `-n`.

## Evaluation

Perplexity score on the [`WikiText-2`](https://huggingface.co/datasets/EleutherAI/wikitext_document_level) dataset computed using the [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md) with the Core AI PyTorch models.

Muse Glimmer 1.0:

| Model | Compression               | Bits Per Weight (BPW) | Platform | Perplexity Score |
| ----- | ------------------------- | --------------------- | -------- | ---------------- |
| 30B   | none (`float16`)          | 16.00                 | macOS    | 7.71             |
| 30B   | [4-bit quantized][p-4bit] | 4.50                  | macOS    | 8.46             |

Muse Glimmer 1.5, on the Core AI PyTorch models (MPS, float16, 4096-token window, no chat template), next to the
HuggingFace model (`bfloat16`, CUDA) under the same lm-evaluation-harness settings. tinyMMLU is the 100-question
MMLU subset, zero-shot:

| Model | Compression                  | Bits Per Weight (BPW) | Platform | Perplexity Score | tinyMMLU |
| ----- | ---------------------------- | --------------------- | -------- | ---------------- | -------- |
| 30B   | HuggingFace (`bfloat16`)     | 16.00                 | —        | 8.33             | 76.25    |
| 30B   | none (`float16`)             | 16.00                 | macOS    | 8.33             | 76.25    |
| 30B   | [4-bit quantized][p-4bit]    | 4.50                  | macOS    | 8.93             | 75.77    |

[p-4bit]: ../README.md#quantization-options
