# Qwen4

Alibaba's Qwen4 models for on-device inference via Core AI.

Qwen4-35B-A3B builds on the Qwen3.5-MoE hybrid stack (three gated delta net layers, then one
gated attention layer, with routed experts on every layer) and adds two parts of its own:

- **Hyper-connections.** The residual is `hc_count` copies of the hidden state, mixed into each
  block's input by a low-rank gate.
- **N-gram per-layer embedding (PLE).** One layer adds rows of a large table, looked up by hashed
  bigram and trigram ids of each token and the tokens before it. The runtime computes the ids
  from the constants in `metadata.json` (`language.ngram_hash`) and passes them in as the
  `ngram_ids` input. The tables stay in the program as quantized constants; they are not a
  separate input.

The attention is exported dense: every attention layer attends to the whole KV cache. The
checkpoint's sparse-attention indexer is not exported. Up to 2,051 tokens of context the
reference selects every token, so the two agree; past that the reference attends to a budget of
tokens, and the outputs can differ. The multi-token-prediction head and the vision tower are not
exported.

The checkpoint is the post-trained (instruct) model. With the default chat template it first
writes a reasoning block that ends in `</think>`, then the answer.

## Supported Models

| Model         | Parameters      | macOS       | iOS |
| ------------- | --------------- | ----------- | --- |
| Qwen4 35B-A3B | 35B (3B active) | Yes (27.3+) | No  |

The bundles use metadata version 0.4. `llm-runner` and `llm-server` run them on the sequential
and pipelined engines; `llm-server` serves one request at a time. Running it needs a Mac with at
least 48 GB of memory; the 4-bit bundle is about 31 GB.

## Setup to export models

If you haven't installed `uv`, install it by
```bash
brew install uv
```

## Export models

```bash
# Defaults to macOS, 4-bit weights via qwen4_cfg.yaml, bfloat16 compute, 32,768-token context
uv run coreai.llm.export Qwen/Qwen4-35B-A3B --stream-weights
```

`--stream-weights` lets a 48 GB Mac export Qwen4: it streams the load and the export, so the peak
memory does not grow with the n-gram tables. The bundle is the same as without it. The CLI re-runs
the export once with `MallocLargeCache=0`, which returns freed memory at once; a Python caller of
`ExportConfig(stream_weights=True)` should set `MallocLargeCache=0` in the environment instead.

`qwen4_cfg.yaml` quantizes the linear layers, the embeddings and the n-gram tables to 4 bits
(block 32), the experts to 4 bits (block 64) and the LM head to 8 bits. The router and
hyper-connection gates stay in bfloat16.

**Options:**

```bash
# A longer context, up to the checkpoint's 1,048,576 tokens
uv run coreai.llm.export Qwen/Qwen4-35B-A3B --stream-weights --max-context-length 262144

# Custom output directory
uv run coreai.llm.export Qwen/Qwen4-35B-A3B --stream-weights --output-dir ./my-models/

# Preview resolved config without exporting
uv run coreai.llm.export Qwen/Qwen4-35B-A3B --dry-run
```

## Run a Core AI Language Model

### On your Mac using built-in Command Line Tool

```bash
swift run -c release llm-runner --model path/to/exported_model_folder --prompt "Hello"
```

For long prompts, add `--prefill-graph off`: the default, `auto`, loads the prefill graph only if it fits the GPU working set, and `off` never loads it.

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model path/to/exported_model_folder
```

Defaults: 512 prompt tokens, 1024 generation tokens, 5 trials. Override with `-p`, `-g`, and `-n`.

## Evaluation

Token perplexity of the exported bundle on the
[`WikiText-2`](https://huggingface.co/datasets/Salesforce/wikitext) (raw) test split, run on
device (M1 Ultra, 128 GB): the test text in 2,048-token windows that do not overlap, each from an
empty cache.

| Model         | Compression        | Platform | Perplexity Score |
| ------------- | ------------------ | -------- | ---------------- |
| Qwen4 35B-A3B | [4-bit][qwen4-cfg] | macOS    | 7.736            |

[qwen4-cfg]: qwen4_cfg.yaml
