# Qwen3 MoE

Alibaba's Qwen3 Mixture-of-Experts models for on-device inference via Core AI.

## Supported Models

| Model                        | Parameters (Total/Active) | macOS | iOS                              |
| ---------------------------- | ------------------------- | ----- | -------------------------------- |
| Qwen3 Coder 30B-A3B Instruct | 30B / 3B                  | Yes   | Streaming experts (experimental) |

## Setup

If you haven't installed `uv`, install it by

```bash
brew install uv
```

## Export

```bash
# Defaults to macOS variant
uv run coreai.llm.export Qwen/Qwen3-Coder-30B-A3B-Instruct --compression 4bit
```

**Options:**

```bash
# Full precision
uv run coreai.llm.export Qwen/Qwen3-Coder-30B-A3B-Instruct --compression none

# Custom output directory
uv run coreai.llm.export Qwen/Qwen3-Coder-30B-A3B-Instruct --output-dir ./my-models/

# Truncate to N layers (for debugging)
uv run coreai.llm.export Qwen/Qwen3-Coder-30B-A3B-Instruct --num-layers 2 --compression none

# Preview resolved config without exporting
uv run coreai.llm.export Qwen/Qwen3-Coder-30B-A3B-Instruct --dry-run
```

## iOS: streaming experts (experimental)

The routed experts of a mixture-of-experts model can be larger than the memory an app may use.
The iOS export keeps them out of the program: `export_ios.py` writes the functions
`load_embeddings`, `gather_embeddings_1`, one `moe_block_<L>` per layer and `moe_head` into
`model.aimodel`, or into several `model_<i>.aimodel` programs listed in `programs.json` when they do
not fit one Neural Engine program, plus an expert sidecar (`experts.safetensors`, `experts.json`)
with every expert quantized to 4 bits (a float16 scale and bias per group of 64 inputs). A
program's Neural Engine functions share a limited number of inputs, outputs and states, so a model
with many layers, such as Qwen3-30B-A3B, gets several programs that a runner loads together. The
app routes each token on the CPU and passes the selected experts of a layer to the next block as
inputs. See `python/src/coreai_models/models/ios/qwen3_moe.py` for the function contract.

```bash
uv run models/qwen3_moe/export_ios.py --model yujiepan/qwen3-moe-tiny-random \
    --max-context-length 512 --output-dir outputs/qwen3_moe_streaming

# Greedy decode through Core AI on this Mac, checked against the PyTorch reference
uv run models/qwen3_moe/ios_streaming_decode.py --model yujiepan/qwen3-moe-tiny-random \
    --export-dir outputs/qwen3_moe_streaming --compute neural-engine \
    --prompt-ids 785,6722,315,9625,374 --new-tokens 48
```

For large models, `--palettize-dense 8` stores the attention projections and the LM head as 8-bit
per-row look-up tables (the LM head in blocks of rows, so every block stays on the Neural Engine).
`--palettize-dense 4` halves those bytes, but on Qwen3-30B-A3B it measurably lowers task accuracy
(tool calling in particular) against the MLX 4-bit checkpoint, while 8 bits matches it. Pass
`--palettize-dense 8` together with `--rescale-attention-inputs`, which scales each attention input
by a power of two (an exact change) so that checkpoints with tiny `input_layernorm` weights do not
produce float16 subnormals, which the Neural Engine flushes to zero.

On the Neural Engine the experts are passed as 4-bit codes, one per byte, centered on the host
(`q - 8`, `int4_affine_centered`): each projection is a matmul of the codes with a block-diagonal
input followed by a small matmul for the scales and biases, so no dequantized weight is formed.
`--expert-format int4_affine` dequantizes the codes in the program instead. `programs.json` records
the format, and runners write the inputs to match.

The blocks are built for the Neural Engine by default. For a Mac GPU, export with
`--compute-target gpu`: the attention heads run as batched matmuls, the RoPE rows are selected
without a gather, the KV caches keep a plain layout instead of the Neural Engine interleave, every
function goes in one program, and the experts are passed as the sidecar's packed 4-bit bytes
(`int4_affine_packed`). A GPU program encodes each op on the CPU on every call, runs gathers on the
CPU and converts an interleaved state in full on every call, so at one token per call these, not
the arithmetic, set its cost. The sidecar is the same for both targets.

```bash
uv run models/qwen3_moe/export_ios.py --model yujiepan/qwen3-moe-tiny-random \
    --max-context-length 512 --compute-target gpu --output-dir outputs/qwen3_moe_streaming_gpu
```

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model path/to/exported_model_folder
```

Defaults: 512 prompt tokens, 1024 generation tokens, 5 trials. Override with `-p`, `-g`, and `-n`.

## Evaluation

Perplexity score on the [`WikiText-2`](https://huggingface.co/datasets/EleutherAI/wikitext_document_level) dataset computed using the [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md) with the Core AI PyTorch models.

| Model                        | Compression               | Bits Per Weight (BPW) | Platform | Perplexity Score |
| ---------------------------- | ------------------------- | --------------------- | -------- | ---------------- |
| Qwen3 Coder 30B-A3B Instruct | none (`float16`)          | 16.00                 | macOS    | 11.06            |
| Qwen3 Coder 30B-A3B Instruct | [4-bit quantized][p-4bit] | 4.50                  | macOS    | 11.90            |

[p-4bit]: ../README.md#quantization-options
