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

### Read a latent trace

`models/hybridagent/eval/play.py` runs one question and renders each latent span as the nearest-token readout of its vectors (the reference repo's `readout.py`):

```bash
uv run python models/hybridagent/eval/prepare_data.py   # the 5 reference example questions
uv run python models/hybridagent/eval/play.py --model exports/hybridagent-8b-4bit \
  --bench examples --id q4 --steps --html
```

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model exports/hybridagent-8b-4bit -p 512 -g 1024 -n 5 --measure-peak-memory
```

For latent-reasoning bundles the benchmark runs the pipelined latent engine for exactly `g` steps, ignoring EOS and tool calls; a latent step costs the same forward pass as a token.

## Evaluation

Perplexity score on the [`WikiText-2`](https://huggingface.co/datasets/EleutherAI/wikitext_document_level) dataset computed using the [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md) with the Core AI PyTorch models.

| Model | Compression                                 | Bits Per Weight (BPW) | Platform | Perplexity Score |
| ----- | ------------------------------------------- | --------------------- | -------- | ---------------- |
| 8B    | none (`float16`)                            | 16.00                 | macOS    | 12.78            |
| 8B    | [4-bit quantized](hybridagent_8b_4bit.yaml) | 4.50                  | macOS    | 13.21            |

To run end-to-end agentic trajectories through `llm-runner` on the example questions (or any `<name>.jsonl` question set in `models/hybridagent/eval/data/`):

```bash
uv run python models/hybridagent/eval/prepare_data.py
uv run python models/hybridagent/eval/run_eval.py --model exports/hybridagent-8b-4bit \
  --benchmarks examples --samples 1
```
