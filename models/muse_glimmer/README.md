# Muse Glimmer

Meta's Muse Glimmer 30B for on-device agentic tasks via Core AI. Apache 2.0 license.

## Supported Models

| Model            | Parameters | Context | macOS | iOS |
|------------------|-----------|---------|-------|-----|
| Muse-Glimmer-30B | ~29.6B    | 131072  | Yes   | No  |
| Muse-Glimmer-1.5-30B | ~29.6B (same architecture) | 131072 | Yes | No |

## Vision-Language Model (VLM)

The VLM variant adds a ViT-G/14 vision encoder for image understanding tasks.

```bash
uv run coreai.vlm.export muse-glimmer-vl
```

See [VLM README](../vlm/README.md) for bundle layout and usage.

## Muse Glimmer 1.5

[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) keeps the 1.0 text
architecture, so it exports through the same decoder. Meta also publishes a quantization-aware-trained
(QAT) INT4 checkpoint, [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4).

| Preset | Checkpoint | Command |
|--------|------------|---------|
| `muse-glimmer-1.5-30b` | BF16 `Muse-Glimmer-1.5-30B`; text decoder quantized to int4 per block of 32 (`4bit`) | `uv run coreai.llm.export muse-glimmer-1.5-30b` |
| `muse-glimmer-1.5-30b-int4` | QAT `Muse-Glimmer-1.5-30B-INT4`; `--compression native_quantized` | `uv run coreai.llm.export muse-glimmer-1.5-30b-int4` |
| `muse-glimmer-1.5-vl` | BF16 `Muse-Glimmer-1.5-30B`; text decoder + ViT-G/14 vision encoder | `uv run coreai.vlm.export muse-glimmer-1.5-vl` |

What the 1.5 export supports today:

- **Quantization.** `muse-glimmer-1.5-30b` quantizes the BF16 checkpoint to int4 per block of 32 weights.
  To export the checkpoint's own trained 4-bit codes, use `muse-glimmer-1.5-30b-int4` (see below); the
  two presets produce different bundles.
- **Context.** The presets cap the context at 131072 tokens. The checkpoint allows 1048576; longer
  contexts need a KV-cache memory plan and are not exported yet.
- **Images.** The `muse-glimmer-1.5-vl` vision encoder takes one 448×448 image (256 visual tokens),
  normalized with mean 0.5 and standard deviation 0.5 as the 1.5 processor does. Larger images need
  the encoder's window attention, which is not implemented.
- **Not supported yet:** video input and the 1.5 speculative-decoding drafter. `--with-drafter` is
  refused for 1.5, because the registered drafter was trained for 1.0.

### QAT INT4 checkpoint (`muse-glimmer-1.5-30b-int4`)

`meta-models/Muse-Glimmer-1.5-30B-INT4` ships the language model already quantized: 4-bit codes from
quantization-aware training, in groups of 256 weights with a float16 scale and a fractional float16
zero point per group. `--compression native_quantized` (this preset's default) exports
those codes, scales and zero points as they are, without quantizing again. Re-quantizing the
dequantized weights at a smaller group size would lose the trained grid (the checkpoint's
`qat_quantization_spec.json` puts that at about 3.1% to 3.7% higher perplexity).

- Every attention and MLP projection, the token embedding and the LM head stay 4-bit, at about
  4.1 bits per weight with the scales and zero points.
- The export computes in float16. Core AI applies each group's zero point after scaling
  (scale × zero point), and the float16 weights differ from the bfloat16 weights the model was
  trained with by a small fraction of one quantization step.
- Only the text model is exported. The INT4 repository's vision encoder uses a different,
  post-training format, and the VLM export refuses it.
- The model was trained with 8-bit activations and a 4-bit KV cache on its global layers. This
  export keeps activations and the KV cache in float16 (4-bit weights, 16-bit activations), which
  the model card lists as supported.
- `--compression native_quantized` refuses a checkpoint that does not declare
  `quant_method: fractional_q4`, and every other preset refuses one that does.

## Setup to export models

If you haven't installed `uv`, install it by
```bash
brew install uv
```

## Export models

```bash
# Defaults to macOS variant
uv run coreai.llm.export muse-glimmer-30b
```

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
|-------|---------------------------|-----------------------|----------|------------------|
| 30B   | none (`float16`)          | 16.00                 | macOS    | 7.71             |
| 30B   | [4-bit quantized][p-4bit] | 4.50                  | macOS    | 8.46             |

[p-4bit]: ../README.md#quantization-options
