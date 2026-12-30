# Gemma 4

Google's Gemma 4 models for on-device inference via Core AI (iOS).

## Supported Models

| Model                                          | Parameters | iOS         | Min. Device RAM (context length 128k) |
| ---------------------------------------------- | ---------- | ----------- | ------------------------------------- |
| Gemma 4 E2B Instruct                           | 5.0B       | Yes (27.2+) | 8 GB                                  |
| Gemma 4 E4B Instruct                           | 8.0B       | Yes (27.2+) | 12 GB+                                |
| Gemma 4 E2B Instruct (QAT mobile transformers) | 5.0B       | Yes (27.2+) | —                                     |
| Gemma 4 E4B Instruct (QAT mobile transformers) | 8.0B       | Yes (27.2+) | —                                     |

> **Device fit:** The 4-bit palettized E4B export is ~5.6 GB on disk and
> peaks above 6 GB resident during on-device specialization. On 8 GB
> devices (iPhone 15 Pro, iPad mini A17 Pro) the system terminates the
> process before specialization completes. E2B fits comfortably on 8 GB
> devices. See [#507](https://github.com/apple/coreai-models/issues/507)
> for measured jetsam thresholds.

These are the Gemma 4 checkpoints sized for a phone. They export through the
standalone [`export.py`](export.py) rather than the generic `coreai.llm.export`
pipeline, for two reasons: the blocked attention's graph depends on the context
length, so each context bucket is traced as its own static graph, and the
Per-Layer Embeddings (PLE) table is dumped as a sidecar next to the asset.

## Gated Access

These Gemma 4 models are gated on [Hugging Face](https://huggingface.co/google/gemma-4-E2B-it) (HF). Before you export, accept the [license](https://huggingface.co/google/gemma-4-E2B-it), make an HF token, and add the token to your machine.

```bash
brew install hf
hf auth login --token <YOUR_TOKEN_HERE>
```

## Setup to export models

If you don't have `uv` yet, install it:

```bash
brew install uv
```

Then, from the repo root:

```bash
uv sync
```

## Export models

[`export.py`](export.py) runs directly rather than through `coreai.llm.export`.
It runs in the workspace environment, so `uv sync` is all the setup needed. Run it
from this directory:

```bash
cd models/gemma4
uv run export.py --model google/gemma-4-E2B-it
```

> **Note:** The export defaults to a mixed-precision 4-bit palettization recipe
> shipped alongside the script,
> [`4bit_palettized.yaml`](4bit_palettized.yaml). iOS requires
> `float16` and defaults to a 131072 context, which is also its maximum. Bigger
> contexts cost export time and program size, so pass `--max-context-length` (a
> power of two) if you need less.

**Options:**

```bash
# Other variant
uv run export.py --model google/gemma-4-E4B-it

# Quantization-aware-trained (QAT) E2B checkpoint, exported with its own quantized weights
# and static INT8 activation quantization
uv run export.py --model google/gemma-4-E2B-it-qat-mobile-transformers

# QAT checkpoint with its quantized weights only, without activation quantization
uv run export.py --model google/gemma-4-E2B-it-qat-mobile-transformers --weights-only

# QAT E4B checkpoint (same options as the QAT E2B one)
uv run export.py --model google/gemma-4-E4B-it-qat-mobile-transformers

# No palettization. The embedding and PLE tables are still 8-bit quantized.
uv run export.py --model google/gemma-4-E2B-it --compression none

# Your own compression recipe
uv run export.py --model google/gemma-4-E2B-it --compression-config my_palett.yaml

# Cap the context to reduce export time and program size
uv run export.py --model google/gemma-4-E2B-it --max-context-length 8192

# Custom output directory
uv run export.py --model google/gemma-4-E2B-it --output-dir ./my-models/
```

The export follows the standard iOS flow (`coreai_models.export.ios`), except
that each transformer (context bucket, query length) pair is traced as its own
fully static program, `extend_{ctx}_{q}` / `prompt_opt_{ctx}_{q}`: the blocked
attention unrolls its block loop, so the graph depends on the context length. A
flat global KV cache is paired with a fixed-depth sliding-window ring, RoPE
arrives precomputed as `rope_cos`/`rope_sin` inputs, and the INT8 Per-Layer
Embeddings table is written as a sidecar next to the asset.

The `--compression`, `--compression-config` and `--include-vision` options are not supported
for the QAT checkpoint since we load the pre-quantized version. By default its export also
quantizes the projections' inputs with the static INT8 activation scales the checkpoint was
trained with. `--weights-only` keeps only the quantized weights; that export's accuracy can be
lower than that of the
standard checkpoint's default export. It runs like any other export.

## Note on AOT Compilation

Due to a known issue with coreai-build in Xcode 27.2 beta, Ahead-of-time compilation is not supported for this model. Please use on-device specialization from .aimodel directly.

### Image input (vision)

Pass `--include-vision` to also export a vision encoder into the bundle,
upgrading it to `kind:vlm`:

```bash
uv run export.py --model google/gemma-4-E2B-it --include-vision
```

The vision encoder is a ladder of canvas-size buckets, not one fixed
resolution: at runtime, an input image is letterboxed (aspect-preserving
resize + zero-pad, never upscaled) into the smallest bucket that fits it, and
the padding is masked out of attention. Options:

```bash
# Custom bucket ladder (px), smallest first. Each must be a multiple of
# patch_size * pooling_kernel_size (48 for E2B/E4B) so padding stays
# pool-block-aligned. Defaults to 384/768/1152.
uv run export.py --model google/gemma-4-E2B-it --include-vision \
  --vision-image-sizes 384,768,1152

# Compression for the vision tower (default matches the text decoder's
# 4-bit palettization). Use 'none' to ship the tower at fp16.
uv run export.py --model google/gemma-4-E2B-it --include-vision \
  --vision-compression none
```

### Draft head (speculative decoding)

A Gemma 4 assistant checkpoint can be exported as a draft head that proposes tokens for the
exported model. Export the model with its final hidden state as an extra decode output, then add
the draft head to the bundle:

```bash
uv run export.py --model google/gemma-4-E2B-it --emit-hidden-states
uv run export_drafter.py --model google/gemma-4-E2B-it --bundle <bundle>
```

The assistant is the target's own, `<model>-assistant` on the hub (`google/gemma-4-E2B-it-assistant`
for E2B, `google/gemma-4-E4B-it-assistant` for E4B). `export_drafter.py` downloads its safetensors
and `config.json` on first use. `--drafter` takes another hub repo id or a local directory instead.
An assistant is trained for one target, so the script refuses one whose hidden size does not match
`--model`. `--bundle` takes the bundle that `export.py` wrote with `--emit-hidden-states`; the
script refuses a bundle exported without it.

`--emit-hidden-states` makes the decode graphs return their post-norm final hidden state as a
second output, `hidden_states`, and records `language.overrides.emits_hidden_states` in the bundle
metadata. The default export is unchanged.

Pass the same `--max-context-length` to `export.py` and `export_drafter.py`: the head's full-attention
layer covers up to that length, and a head exported for more than the target needs is a larger program.
The other speculative decoding options are described under
[Speculative Decoding](../README.md#speculative-decoding).

`export_drafter.py` exports the head's layer stack as one static-shape program, `draft_step.aimodel`,
with one function per context bucket of the target export's ladder, up to `--max-context-length`.
The token-embedding lookup and the candidate scan stay outside the program, over
`draft_scan.bin`. `--bundle` copies the files into the bundle and declares them as the `drafter`
component: the program under `assets.drafter`, and `drafter_config`, `drafter_scan` and
`drafter_scan_index` under `auxiliary_assets`. It also sets `speculative.drafter_kind` to `mtp`,
because other drafters use the same `drafter` asset key with different semantics; `--bundle`
refuses a bundle that already declares one. `draft_step.json` also records what the head expects of
the target (the hidden-state output name, an unscaled token embedding, and K/V from the target's
last storing layer) under `contract`, and the runner refuses a head whose expectations it does
not implement. The head attends to the target's K/V in the most
recent 512 positions in its sliding layers and to the whole context in its full-attention layer.

Run the model with its draft head through `llm-runner --speculative`:

```bash
llm-runner --model <bundle> --sampling-strategy greedy --speculative --prompt "..."
```

The head and the target live in the same bundle, so `--speculative` takes no separate path. Under
greedy decoding the output is token for token what greedy decoding of the target alone produces;
with `--temperature` it follows the target's distribution, since each drafted token is accepted with
the target's probability for it. The head only changes how many tokens one verify pass of the
target commits. The runner needs a target exported with `--emit-hidden-states` and either a bundle
with a `drafter` of kind `mtp` or `--draft-head-pack`, and it says which is missing. The head drafts
the most likely token, so it is accepted less often as the temperature rises. `--speculative`
combines with `--prompt-lookup` (a block whose recent tokens recur in the context is proposed by
lookup, any other by the head) and, under greedy decoding, with `--json-schema`.
`--num-draft-tokens` sets the drafts per round; by default a round drafts one less than the target's
verify tile is wide, and `--no-align-proposals` drops that limit. `--drafter-top-k` sets how many
centroids the head's candidate scan scores.

`--draft-head-pack <draft_head.safetensors>` runs the same head on the CPU instead of as a program,
from the pack `export_draft_pack.py` writes (see [Draft head pack for the CPU](#draft-head-pack-for-the-cpu)),
and leaves the target's accelerator to the target. The bundle then need not declare a `drafter`.
One difference from the program: the CPU head's full-attention layer attends to the most recent
1024 positions rather than the whole context, which keeps a draft step's cost and memory flat at
long context. Up to 1024 positions it drafts what the program drafts, up to rounding; past that its
drafts can differ, which can lower acceptance but never changes the greedy output or the
distribution sampled with `--temperature`.

The run summary reports the share of drafts accepted and the tokens committed per target pass, then
the same timing summary as a plain run.

#### Draft head pack for the CPU

`export_draft_pack.py` packs the same assistant for a runtime that runs the whole head on the CPU
instead of as a Core AI program. It writes one safetensors file, `draft_head.safetensors`: the
candidate-scan table permuted as in `draft_scan.bin`, the centroids, and every layer's weights, with
the head's geometry, sliding window and RoPE parameters in its `__metadata__`.

```bash
uv run export_draft_pack.py --model google/gemma-4-E2B-it
```

Weights are fp16. The pack is per variant, like the assistant: its `post_projection` is as wide as
the target's hidden size, so the script refuses an assistant whose width does not match `--model`.
It writes `exports/draft_head/<model>/draft_head.safetensors`, one directory per variant;
`--output-dir` writes elsewhere. As with `export_drafter.py`, the assistant is `<model>-assistant`
by default, and `--drafter` takes another hub repo id or a local directory.

### Runner side

There is no Gemma-specific engine. The generic static-shape engine drives these
assets, wiring up handlers from what the graph declares plus the bundle
metadata: precomputed dual-RoPE rows (`language.overrides.rope`), the
sliding-window mask and ring write offset (`language.overrides.sliding_window`),
the final-logit soft cap applied before sampling
(`language.overrides.final_logit_softcapping`), and the per-layer embeddings
gather (`auxiliary_assets.per_layer_embeddings`). The global KV cache is classified as
per-bucket automatically — its backing buffer varies across the ladder — so it is
allocated at the running context bucket and re-laid-out as decode grows into
larger ones, while the fixed-depth sliding ring is allocated once.

## Run a Core AI Language Model

Exports land in `<repo-root>/exports/` unless you pass `--output-dir`.

### In your iOS applications via Foundation Models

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
swift run -c release llm-runner --model path/to/exported_model_folder --prompt "Hello"
```

For a bundle exported with `--include-vision`, pass `--image`:

```bash
swift run -c release llm-runner --model path/to/exported_model_folder \
  --image path/to/photo.jpg --prompt "Describe this image."
```

## Benchmark a Core AI Language Model

```bash
swift run -c release llm-benchmark --model path/to/exported_model_folder
```

Defaults: 512 prompt tokens, 1024 generation tokens, 5 trials. Override with `-p`, `-g`, and `-n`.

## Evaluation

| HF ID                 | MMLU (BF16) | MMLU (4-bit palettized, 8-bit PLE) |
| --------------------- | ----------- | ---------------------------------- |
| google/gemma-4-E2B-it | 0.5752      | 0.5240                             |
| google/gemma-4-E4B-it | 0.6995      | 0.6546                             |
