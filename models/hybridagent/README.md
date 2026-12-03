# HybridAgent

Together AI's [HybridAgent-8B-Agentic](https://huggingface.co/togethercomputer/HybridAgent-8B-Agentic) ([paper](https://arxiv.org/abs/2610.18861), [code](https://github.com/togethercomputer/HybridAgent)) on Core AI. MIT license.

HybridAgent is a Qwen3-8B agent that switches between text and *latent* reasoning inside one generation. After it writes `<latent>`, the next inputs are not tokens: a small adapter, HybridLink (34M parameters), maps each step's final hidden state back into the input-embedding space, and that vector is the next input. The span ends when the model's top token is `</latent>` (after a minimum number of steps) or at a step cap. Tool calls (`<python>`, `<search>`) and the answer are text.

## Supported Models

| Model                   | Parameters | Context | macOS | iOS |
|-------------------------|------------|---------|-------|-----|
| HybridAgent-8B-Agentic  | 8.2B       | 32768   | Yes   | No  |

## Setup to export models

If you haven't installed `uv`, install it by
```bash
brew install uv
```

## Export models

```bash
# 4-bit (default): INT4 per-block-32 weights, HybridLink kept in float16
uv run coreai.llm.export hybridagent-8b-agentic --output-name hybridagent-8b-4bit

# Full precision
uv run coreai.llm.export hybridagent-8b-agentic --compression none --output-name hybridagent-8b-fp16
```

The bundle is a standard text bundle with two graphs in one asset:

| Graph | Inputs | Outputs |
|---|---|---|
| `main` | `input_ids`, `position_ids`, `latent_in` (float16 `[1, 1, hidden]`), `use_latent` (int32 `[1]`); KV cache states | `logits` `[1, q, vocab]`, `latent_next` (float16 `[1, q, hidden]`, HybridLink of every position) |
| `prefill` | `input_ids`, `position_ids`; KV cache states | none |

`use_latent = 1` feeds `latent_in` to the first layer instead of the token embedding. `metadata.json` carries a `language.latent_reasoning` block (special-token ids, system prompt, sampling and latent-span settings of the reference engine) that turns on latent decoding in the runner.

The decode policy lives in the bundle so that it is self-describing: any runtime reproduces the reference engine's behavior (the defaults of its `hybrid_inference/run_batch.py`) without a second source of settings, and `llm-runner` can still override them at run time with `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--min-latent-steps`, `--max-latent-steps` and `--max-response-tokens`.

The system prompt in that block is copied verbatim from the reference implementation's `hybrid_agent/prompts.py` (Copyright (c) 2026 The HybridAgent Authors, MIT License); the full permission notice is in `hybridagent_latent_reasoning.py`.

## Run a Core AI Language Model

### On your Mac using built-in Command Line Tool

```bash
swift run -c release llm-runner --model exports/hybridagent-8b-4bit \
  --prompt "How many trailing zeros does 100! have?" --seed 0 --tools python
```

Each run is one agent trajectory with the reference batch runner's settings (`hybrid_inference/run_batch.py` defaults: temperature 0.6, top-k 20, top-p 0.95, repetition penalty 1.1, latent spans of 4-200 steps, at most 5 tool calls), all written into the bundle's `metadata.json`. The output streams as it decodes, each latent span as `<latent>[N latent steps]</latent>`. Tools are FoundationModels `Tool`s. Python is opt-in (`--tools python`) and sandboxed: each call runs the interpreter at `LLM_RUNNER_PYTHON` (default `/usr/bin/python3`) in a fresh temporary directory with an allow-listed environment, under a Seatbelt profile that confines its file access to that directory plus system and interpreter files, with no network. `<search>` is a placeholder with no backend that returns the reference engine's failure text, `Search failed after 3 attempts for query: <query>`. Useful options:

| Option | Effect |
|---|---|
| `--trace-json-output run.json` | the trajectory, end reason, counters and timing |
| `--dump-latents latents.bin` | every latent vector fed back (raw float16) |
| `--latent-engine sync\|pipelined` | engine choice (default `pipelined`) |
| `--tools python` | enable the sandboxed Python tool (off by default: a call gets the unregistered-tool error) |
| `--seed`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--min-latent-steps`, `--max-latent-steps`, `--max-response-tokens` | overrides of the bundle's settings (`--temperature 0` for greedy) |

See [Latent reasoning](../README.md#latent-reasoning) for the full option list and the trace format.

### In your applications

Latent decoding runs in the `llm-runner` tool today. The Foundation Models adapter (`CoreAILanguageModel`) does not drive latent-reasoning bundles yet: their `main` graph takes the two latent inputs, which the standard engines refuse at load.

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model exports/hybridagent-8b-4bit -p 512 -g 1024 -n 5 --measure-peak-memory
```

For latent-reasoning bundles the benchmark runs the pipelined latent engine for exactly `g` steps, ignoring EOS and tool calls; a latent step costs the same forward pass as a token.

## Evaluation

Perplexity score on the [`WikiText-2`](https://huggingface.co/datasets/EleutherAI/wikitext_document_level) dataset computed using the [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md) with the Core AI PyTorch models (MPS, float16, 4096-token window), next to the HuggingFace model under the same settings. tinyMMLU is the 100-question MMLU subset, zero-shot.

| Model | Compression               | Bits Per Weight (BPW) | Platform | Perplexity Score | tinyMMLU |
|-------|---------------------------|-----------------------|----------|------------------|----------|
| 8B    | HuggingFace (`float16`)   | 16.00                 | —        | 12.78            | 73.02    |
| 8B    | none (`float16`)          | 16.00                 | macOS    | 12.78            | 73.02    |
| 8B    | [4-bit quantized](hybridagent_8b_4bit.yaml) | 4.50 | macOS    | 13.21            | 72.42    |

The HuggingFace rows use eager attention: on MPS, PyTorch 2.9's `scaled_dot_product_attention` gives wrong results for this model from the first layer (tinyMMLU 58.97). With eager attention, MPS matches the CPU in float32 (tinyMMLU 73.02 on both).

Numerical equivalence, on the reference repo's first example prompt (550 tokens) followed by 50 teacher-forced latent steps, no sampling: the Core AI PyTorch model matches HuggingFace transformers plus the reference HybridLink in float32 (last-position logits within 7e-5, teacher-forced latent-step logits within 3e-5), with the same top token at all 550 positions and every latent step. The exported float16 bundle matches it to a logits cosine of at least 0.99999 and a `latent_next` cosine of at least 0.999997, with the same top token on all 50 latent steps and at 548 of 550 prompt positions (the other two are near-ties at float16 rounding).
