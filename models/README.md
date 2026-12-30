# Models

This directory contains export recipes for converting supported open-source models to Core AI `.aimodel` format.

Only models listed in the catalog below or registered in the [model registry](../python/src/coreai_models/model_registry.py) are supported.

## Setup

If you haven't installed `uv`, install it by

```bash
brew install uv
```

## Exporting Supported Models

### Listing Available Models

```bash
uv run coreai.model.registry --list-models --type llm               # all LLM presets
uv run coreai.model.registry --list-models --type llm --platform macOS # macOS only
uv run coreai.model.registry --list-models --type diffusion         # diffusion models
```

### Language Models

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B                 # macOS (default)
uv run coreai.llm.export Qwen/Qwen3-0.6B --platform iOS  # iOS
```

The export tool resolves compression, precision, and context length automatically for known models.

To try exporting a model that has Python source but no registry preset, use `--experimental`:

```bash
uv run coreai.llm.export org/NewModel \
    --experimental \
    --compute-precision float16 \
    --compression 4bit \
    --max-context-length 4096
```

#### Downloading from ModelScope

By default models are downloaded from the HuggingFace Hub. Pass
`--backend modelscope` to `coreai.llm.export` to download from
[ModelScope](https://modelscope.cn) instead. Install it with
`uv pip install "modelscope>=1.37"` (or `pip install "modelscope>=1.37"`);
it is imported lazily, so the default HuggingFace path needs nothing. Model ids belong to the selected hub's namespace; the registry
carries a ModelScope id override for the one preset whose repo lives under a
different namespace (`gpt-oss-20b` → `openai-mirror/gpt-oss-20b`), so
`--list-models --backend modelscope` shows the id each preset resolves to.

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B --backend modelscope
```

Add `--dry-run` to preview which backend and repo id the export will use
without downloading anything:

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B --backend modelscope --dry-run
```

#### Quantization Options

| Platform      | Preset                                     | Description                                          |
|---------------|--------------------------------------------|------------------------------------------------------|
| macOS         | `4bit` (default)                           | INT4 weight-only, block size 32 (all layers)         |
| macOS         | `native_quantized`                         | Checkpoint's QAT int4 weights, imported unchanged    |
| macOS         | `4bit_weights_8bit_kv_cache`               | INT4 weight-only with INT8 per-tensor KV cache       |
| macOS (27.2+) | `fp4_weights_fp8_activations_fp8_kv_cache` | FP4 (e2m1) weights, FP8 (e4m3) activations, KV cache |
| macOS (27.2+) | `fp8_weights_fp8_activations_fp8_kv_cache` | FP8 (e4m3) weights, activations, and KV cache        |
| macOS         | `none`                                     | Full precision                                       |
| iOS           | `4bit_weight_palettized_group32` (default) | 4-bit palettization with channel group size 32       |
| iOS           | `4bit_weight_palettized_group8`            | 4-bit palettization with channel group size 8        |
| iOS           | `none`                                     | Full precision                                       |

**Note:** All `iOS` palettization presets quantize the Embedding to 8-bit per tensor by default.

**Note:** The `fp4_weights_fp8_activations_fp8_kv_cache` and `fp8_weights_fp8_activations_fp8_kv_cache` presets quantize weights to per-block FP4 (e2m1) and per-tensor FP8 (e4m3) respectively, with activations and KV Cache per-tensor quantized to FP8 (e4m3). Both presets require macOS 27.2+.

Override the default with `--compression`:

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B --compression none                        # full precision
uv run coreai.llm.export Qwen/Qwen3-0.6B --platform iOS --compression 4bit_weight_palettized_group8
```

**Note:** By default, all quantization presets use `coreai-opt`'s `eager` execution mode, except the KV cache presets (see below) and `native_quantized`, which runs no quantizer. Use the `--quantization-mode graph` argument to override and use graph-mode quantization.


##### KV Cache Quantization

KV Cache quantization can be specified for `macOS` models using `coreai-opt`'s `kv_cache_quant_configs` option in the config as follows:

```py
"kv_cache_quant_configs": {
    "mutable_cache_update_and_fetch": {
        "op_quantizer_config": {
            "op_input_spec": {
                1: {
                    "dtype": "int8",
                    "qscheme": "symmetric",
                    "granularity": {"type": "per_tensor"},
                }
            },
            "op_output_spec": None,
            "op_state_spec": None,
        },
    }
}
```

For more details, please see the `4bit_weights_8bit_kv_cache` preset in [presets.py](../python/src/coreai_models/export/presets.py). Note that KV Cache quantization requires `coreai-opt`'s graph execution mode.

Please see the [Qwen2.5](qwen2/README.md) and [Qwen3](qwen3/README.md) model cards for examples of models exported with KV Cache quantization.


##### Specifying Compression Configs via YAML files

Specialized compression recipes that aren't covered by pre-defined presets can be specified as YAML files using the `--compression-config` option with the path to a [coreai-opt](https://github.com/apple/coreai-optimization) config.
This option should be used instead of `--compression` which is specifically for presets.

`--compression-config` takes a path to a YAML file:

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B --platform iOS \
    --compression-config my_custom_recipe.yaml
```

For more details on compression configurations, please refer to the [coreai-opt documentation](https://apple.github.io/coreai-optimization/introduction/how_to_use_coreaiopt.html).

Custom mixed precision compression recipes for some models are available alongside the respective model card under `models/<family>/` (for example, [`models/qwen3/qwen3_0_6b_mixed_4bit_8bit.yaml`](qwen3/qwen3_0_6b_mixed_4bit_8bit.yaml)). Some registry presets (e.g. `qwen3-0.6b` iOS) use one of these YAMLs by default. For instance `uv run coreai.llm.export qwen3-0.6b --platform iOS` already uses the right compression recipe without needing to pass in `--compression-config`.

#### Context Length

macOS models use dynamic KV cache and default to the model's maximum supported context. iOS models require a fixed context length at export time.

```bash
# macOS: omit for full model context, or cap it to reduce memory
uv run coreai.llm.export Qwen/Qwen3-0.6B --max-context-length 4096

# iOS: required (static shapes)
uv run coreai.llm.export Qwen/Qwen3-0.6B --platform iOS --max-context-length 4096
```

#### Debug Information

Exports default to the converter's `RELEASE` mode, which embeds minimum debug information in the exported `.aimodel`. This keeps assets as small as possible and is what you want for anything you ship.

Pass `--include-debug-info` to switch the converter to `DEBUG` mode, which embeds full debug information in the exported `.aimodel`. That's worth doing when you're diagnosing a conversion — wrong numerics, an op that fails to lower, or a graph you need to map back to Python source:

```bash
uv run coreai.llm.export Qwen/Qwen3-0.6B --include-debug-info
```

The flag is available on `coreai.llm.export`, `coreai.vlm.export`, `coreai.diffusion.export`, `coreai.segmentation.export`, `coreai.embedding.export`, `coreai.decision.export`, and every standalone `models/<name>/export.py` recipe, so all export paths produce assets carrying the same debug information by default.

**Note:** `--include-debug-info` is independent of `--verbose`/`-v`. `--verbose` only raises the console log level; it does not change what goes into the asset.

You don't need to re-export to shed debug information from an asset you already converted. Load it, strip the debug information in place, and save it back out:

```python
from pathlib import Path

from coreai.authoring import AIModelAsset
from coreai_torch.debugging.debug_info import strip_debug_info

source = AIModelAsset.load("inputModel.aimodel")

# `save_asset` writes only what the program carries, so capture the curated
# metadata first — it lives on the asset, not on the program.
metadata = source.metadata
author, license_, description = metadata.author, metadata.license, metadata.model_description

program = source.program
strip_debug_info(program)  # modifies the program in place
program.save_asset(Path("outputModel.aimodel"))  # save_asset requires a Path

# Re-attach it, otherwise `author`, `license` and `description` are lost.
AIModelAsset.load("outputModel.aimodel").update_metadata(
    lambda m: (
        setattr(m, "author", author),
        setattr(m, "license", license_),
        setattr(m, "model_description", description),
    )
)
```

`outputModel.aimodel` then carries the same minimum debug information a default `RELEASE` export would produce.

**Note:** the re-attach step is not optional bookkeeping. `program.save_asset()` persists only `creationDate`, `assetVersion` and `producer`; without it the round-trip silently drops the model's `author`, `license` and `description`, so a shipped asset would lose its attribution and license. The metadata attribute is `model_description`, even though the key serialized into `metadata.json` is `description`. `creationDate` is always reset to the time of the save.

#### Speculative Decoding

`llm-runner` can decode faster by proposing several tokens at a time and having the target verify them in one pass. The target runs on the static-shape engine, so it has to be exported for it (the Gemma 4 recipe is one); a draft model does too. The runner reports an engine that does not support speculation.

| Proposals come from        | Flag                     | Notes                                                                                                                                              |
|----------------------------|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| A separate draft model     | `--draft-model <bundle>` | Shares the tokenizer and vocabulary with `--model`. Greedy or sampling.                                                                            |
| The running context        | `--prompt-lookup`        | Needs no extra model; a block whose recent tokens recur earlier proposes what followed. Helps when the output copies from the prompt.             |
| A draft head in the bundle | `--speculative`          | Gemma 4; see [its README](gemma4/README.md#draft-head-speculative-decoding).                                                                      |

With greedy decoding (`--sampling-strategy greedy` or `--temperature 0`) the output is token for token what the target produces alone. With temperature sampling the output follows the target's distribution (the accept/reject scheme of [Chen et al. 2023](https://arxiv.org/abs/2302.01318)), and `--seed` makes a run reproducible. Speculation samples with the temperature alone: `--top-k`, `--top-p`, `--min-p` and `--repetition-penalty` are refused. `--prompt-lookup` and `--speculative` propose each token with no draft distribution, which the scheme treats as a draw with all its mass on that token: it is accepted with the target's probability for it, so these drafts are accepted less often as the temperature rises. `--json-schema` with speculation still needs greedy decoding.

```bash
# Prompt lookup, no extra model
swift run -c release llm-runner --model path/to/exported_model_folder \
  --sampling-strategy greedy --prompt-lookup --prompt "..."

# A draft model, greedy
swift run -c release llm-runner --model path/to/target_folder \
  --draft-model path/to/draft_folder --sampling-strategy greedy --prompt "..."

# A draft model with sampling, reproducible
swift run -c release llm-runner --model path/to/target_folder \
  --draft-model path/to/draft_folder --temperature 0.7 --seed 1234 --prompt "..."
```

Run `llm-runner --help` for the options that tune speculation, such as the number of draft tokens per step. Options that cannot be combined with speculation, or that it does not apply, are reported when the run starts. Generation stops at the tokenizer's end-of-sequence tokens and at each `--stop-tokens` string that encodes to a single token; one that encodes to several tokens is named in a warning and not applied.

The run summary reports how many proposed tokens the target accepted (`draft accepted`), the tokens committed per target pass (`tokens / target pass`, above 1 when the target ran fewer passes than tokens produced), and the speed of the generation loop alone (`generation-only`, to compare with the `Generation:` line of a plain run). Acceptance depends on the workload, so measure on prompts like yours.

On a row of logits that contains NaN, plain greedy decoding and the verify scan can pick different tokens: plain greedy returns the first index, and the scan treats NaN as negative infinity.

#### Latent reasoning

Latent-reasoning decoding turns on automatically when the bundle's `metadata.json` has a `language.latent_reasoning` block (the standard engines cannot run such a decoder, so there is no plain-decoding mode). HybridAgent bundles (`togethercomputer/HybridAgent-8B-Agentic`, exported with `uv run coreai.llm.export hybridagent-8b-agentic` as a text bundle whose decoder takes `input_ids` with `latent_in`/`use_latent`, returns `latent_next` for every position, and comes with an id-only `prefill` graph, declared as `decoder_inputs: "ids_or_latent"`) carry it; a bundle with any other `decoder_inputs`, or none, or without the `prefill` graph or the per-position `latent_next`, is refused. Each run is one agent trajectory: the prompt is the raw question; the runner sends it with the `language.latent_reasoning.system_prompt` of `metadata.json` through the bundle's chat template. Text mode samples with the metadata settings (repetition penalty over the context, then temperature, top-k, top-p); `<latent>` switches to latent mode, which feeds `latent_next` back as the next input embedding until the `</latent>` readout (after `min_latent_steps`) or `max_latent_steps`; a closing `</python>` or `</search>` tag runs the tool and feeds `<result>…</result>` back. The KV cache, logits, and `latent_next` stay on the GPU, and each step's sampling and exit readout run there too; `--seed` fixes the one uniform draw per text token. By default (`--latent-engine pipelined`) the latent/think state machine also runs on the GPU and writes the next step's inputs, so steps are encoded ahead of the CPU, which reads each step back to detokenize and to stop at EOS, a tool call, or the budget (rewinding the steps run past the stop). Both engines need an int32 `use_latent`. `--latent-engine sync` waits for every step's readout instead, and is what `--replay-trajectory` and `--dump-latents` use. Both engines give the same trajectory for a seed. Sampling, stops, and the budget come from the metadata. `--temperature`, `--top-k`, `--top-p`, and `--repetition-penalty` override its sampling settings when given (`--sampling-strategy greedy` means temperature 0); options the latent path would ignore (`--min-p`, `--repetition-penalty-window`, `--stop-tokens`, `--max-tokens`, `--apply-chat-template=false`, `--inference-engine-variant`, `--warmup`, memory measurement, and the like) are refused.

```bash
swift run -c release llm-runner --model path/to/bundle \
  --prompt "How many trailing zeros does 100! have?" --seed 0 --trace-json-output result.json
```

`--trace-json-output` writes the trajectory (`output`, with each latent span rendered as `<latent>[N latent steps]</latent>`), its `end_reason` (`eos`, `budget`, `tool_cap`, `max_turns`, or `invalid:<reason>`), its counters and timing, and per span the latent vectors fed back (`latent_span_steps`) and how the span ended (`latent_span_exits`: `anchor`, `max_steps`, or, for a span still open at the end, the trajectory's `end_reason`). `--dump-latents <path>` writes every latent vector fed back as raw little-endian float16 values (hidden size per vector, concatenated, no header), and the JSON's `latent_dump` names the file (`null` without a dump). `--min-latent-steps`, `--max-latent-steps`, and `--max-response-tokens` (text tokens plus latent steps) override the metadata. `--replay-trajectory` needs temperature 0: pass `--temperature 0`.

Tools are FoundationModels `Tool`s: `<python>code</python>` calls the tool named `python` with `{"code": …}` and `<search>query</search>` the tool named `search` with `{"query": …}`, and the tool's output is fed back as `<result>…</result>`. Python is opt-in with `--tools python` (`PythonInterpreterTool`; `models/hybridagent/eval` passes it): the interpreter at `LLM_RUNNER_PYTHON` (default `/usr/bin/python3`), a 120 s timeout, and a 2000-character output cap, without the reference's address-space limit. Each call is sandboxed: it runs in a fresh temporary directory (its working directory, `HOME`, and `TMPDIR`), deleted afterwards, with only an allow-listed environment (`PATH=/usr/bin:/bin:/usr/sbin:/sbin`, `LANG`, `LC_ALL`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`), under a Seatbelt profile (`sandbox-exec`) that lets it read and write only that directory, read only system files and the interpreter's own directories (its prefixes and `sys.path`, asked of the interpreter once), run only system binaries and the interpreter's, and gives it no network. File metadata stays visible, so code can tell whether a path exists but not read it or list its directory. The interpreter is started as its own `sys.executable`, so a venv keeps its packages and the `/usr/bin/python3` shim is bypassed. If the sandbox cannot be set up, the call returns an error instead of running unconfined. `search` (`SearchTool`) is a placeholder with no backend, always registered: every query returns `Search failed after 3 attempts for query: <query>`, the reference engine's text when search is unreachable; replace it with a real search tool to give the model results. A call to a tool that is not enabled gets `Tool execution failed: Tool '<tag>' is not registered`.

### Diffusion Models

```bash
uv run coreai.diffusion.export black-forest-labs/FLUX.2-klein-4B
uv run coreai.diffusion.export sana-sprint-0.6b
uv run coreai.diffusion.export sana-sprint-1.6b
uv run coreai.diffusion.export sana-sprint-0.6b --platform iOS # Neural Engine
```

### Vision-Language Models (VLMs)

```bash
uv run coreai.vlm.export --list-models   # list supported VLMs
uv run coreai.vlm.export qwen3-vl        # text decoder + token embedding + vision encoder
```

This produces a single `<name>/` bundle (`kind=vlm`) holding the text
decoder (`main`), token-embedding lookup (`embedding`), vision encoder
(`vision`), tokenizer, and `metadata.json`. Pass `--skip-vision` to export the
text portion only.

### Embedding Models

```bash
uv run coreai.embedding.export --list-models
uv run coreai.embedding.export clip-vit-b32                 # text + image towers (macOS)
uv run coreai.embedding.export clap-htsat --platform iOS    # text + audio towers (iOS)
uv run coreai.embedding.export clip-vit-b32 --fused         # a single fused asset, including a `main`
uv run coreai.embedding.export embeddinggemma-2                 # text + image (macOS)
uv run coreai.embedding.export embeddinggemma-2 --platform iOS  # Neural Engine
uv run coreai.embedding.export qwen3-embedding-0.6b             # text (macOS)
```

Each export writes a bundle directory `exports/<name>/` with:

- one `.aimodel` per tower: `text_encoder`, plus `image_encoder` (CLIP) or `audio_encoder` (CLAP);
  with `--fused`, a single `model.aimodel` holding every tower; EmbeddingGemma 2's are listed in
  its model card
- `tokenizer/`
- `metadata.json`: how a host tokenizes, preprocesses and batches inputs
  ([contract](../python/src/coreai_models/embedding/contract.py))

Every tower returns L2-normalized vectors in one shared space: the cosine of a
text vector and an image or audio vector is their similarity. In Swift,
`CoreAIEmbeddings` runs the text and image towers; see the [CLIP](clip/README.md), [EmbeddingGemma 2](embedding_gemma2/README.md), [Qwen3-Embedding](qwen3_embedding/README.md) and [CLAP](clap/README.md) (text tower) model cards.

- `--text-only` exports the text tower alone.
- `--compute-precision` picks the compute precision; `--list-models` shows each model's options.

Details are in the [CLIP](clip), [CLAP](clap), [EmbeddingGemma 2](embedding_gemma2) and
[Qwen3-Embedding](qwen3_embedding) model cards. To add a model, register an
`EmbeddingExporter` in `EXPORTERS`
([`embedding/export.py`](../python/src/coreai_models/embedding/export.py)) and
add a `UtilityModel` row with `export_script="coreai.embedding.export"` to
`UTILITY_PRESETS`.

### Decision Models

```bash
uv run coreai.decision.export --list-models
uv run coreai.decision.export gliner2.5-decide                              # float16 (macOS)
uv run coreai.decision.export gliner2.5-decide --platform iOS               # float16 (Neural Engine), writes exports/gliner2.5-decide-ios/
```

The export writes a bundle directory `exports/<name>/`, or `exports/<name>-ios/` for iOS, with
`model.aimodel` (one function per token length), `tokenizer/` and `metadata.json`, which says how
a host writes the tasks and the text as tokens and turns the logits into per-label probabilities
([contract](../python/src/coreai_models/decision/contract.py)). In Swift,
`CoreAIDecisionModels` runs the bundle and `decision-runner` runs it from the command line.
Details are in the [GLiNER2.5-Decide](gliner2_5_decide) model card.

### Standalone Export Scripts

Models with a standalone `export.py` are run directly:

```bash
uv run models/<name>/export.py
uv run models/<name>/export.py --include-debug-info   # embed debug information in exported .aimodel
```

## Model Catalog

### Language Models (LLMs)

- [Gemma 3](gemma3)
- [Gemma 4](gemma4)
- [GPT-OSS](gpt_oss)
- [HybridAgent](hybridagent)
- [Mistral](mistral)
- [Mixtral](mixtral)
- [Muse Glimmer](muse_glimmer)
- [Phi](phi)
- [Qwen2.5](qwen2)
- [Qwen3](qwen3)
- [Qwen3 MoE](qwen3_moe)
- [Qwen3.5](qwen3_5)
- [Qwen4](qwen4)
- [SmolLM2](smollm2)
- [SmolLM3](smollm3)

### Diffusion Models

- [FLUX.2](flux2)
- [Sana Sprint](sana)

### Vision-Language Models (VLMs)

- [PaddleOCR-VL-1.6 and 1.8](paddleocr_vl)
- [Qwen3-VL](vlm)

### Vision Models

- [Depth Anything v3](depth-anything)
- [EDSR](edsr)
- [EfficientSAM](efficient-sam)
- [PP-DocLayoutV3](pp_doclayout_v3)
- [PP-DocLayoutV4](pp_doclayout_v4)
- [PVT v2](pvt)
- [SAM 3](sam3)
- [SAM 3 Video](sam3_video)
- [YOLOS](yolo)

### Audio Models

- [Parakeet TDT](parakeet)
- [Wav2Vec 2.0](wav2vec2)
- [Whisper](whisper)

### Text Models

- [RoBERTa](roberta)
- [T5](t5)

### Decision Models

- [GLiNER2.5-Decide](gliner2_5_decide)

### Embedding Models

- [CLAP](clap)
- [CLIP](clip)
- [EmbeddingGemma 2](embedding_gemma2)
- [Qwen3-Embedding](qwen3_embedding)

## Adding a Model

To make a new model exportable via short-name, add a `ModelPreset(...)` entry to `LLM_PRESETS` or `DIFFUSION_PRESETS` in [`python/src/coreai_models/model_registry.py`](../python/src/coreai_models/model_registry.py). Set the short name, HuggingFace ID, family, variant, and the export defaults (compression, compute precision, max context length).

For models with bespoke export logic that doesn't fit the standard `coreai.llm.export` / `coreai.diffusion.export` flow, write a standalone recipe under `models/<name>/export.py` — see existing recipes for the [PEP 723](https://peps.python.org/pep-0723/) pattern and `models/README.md` for the contribution checklist.

- `export.py` — Standalone conversion script with [PEP 723](https://peps.python.org/pep-0723/) inline dependencies. It must accept a `--include-debug-info` flag and construct its `TorchConverter` with `TorchConverter.Mode.RELEASE` by default, so that every export path in the repo produces assets with the same debug information. See [Debug Information](#debug-information).
- `README.md` — Model introduction, export recipe and example Swift code to make app integration easier.

For models that fit the standard `coreai.llm.export` or `coreai.diffusion.export` pipeline, add a `ModelPreset` entry to [`model_registry.py`](../python/src/coreai_models/model_registry.py) instead. An LLM that exports through its own recipe can have a preset too: set `export_script` to the recipe's path, and `coreai.llm.export` skips the preset and names the script.

### Declaring State Kinds

The Swift runtime infers each language-model state's kind from its shape and name: a state with a dynamic dimension is a KV cache (`kv_cache`); a fixed-shape state whose name contains `sliding` is a sliding-window ring cache (`sliding_cache`); any other fixed-shape state whose name contains `cache` or `kv` is a KV cache with a fixed capacity, such as one exported at its full context; and any other state is `fixed`, such as a convolution or recurrent state. A `fixed` state cannot be partially rewound with `reset(to:)`. When the inference is wrong, for example for a ring cache whose name doesn't contain `sliding`, set the kinds in the `language` section of the bundle's `metadata.json`:

```json
"language": {
  "states": {
    "keyCache": "kv_cache",
    "valueCache": "kv_cache",
    "convStates": "fixed",
    "recurrentStates": "fixed"
  }
}
```

States the map leaves out keep their inferred kind. Only `kv_cache` states may have a dynamic dimension; a bundle that gives a dynamic-shaped state another kind fails to load.

## Compiling models

Models can optionally be ahead-of-time compiled. Run `xcrun coreai-build compile --help` for usage. If you compile a model, replace the corresponding asset in the bundle directory and update `metadata.json` to reference the new filename.

The iOS LLM exports prefer the Neural Engine. Pass that preference when you compile them (without it, they run on the GPU, several times slower):

```bash
xcrun coreai-build compile <bundle>/<name>.aimodel --platform macOS --architecture <arch> --preferred-compute neural-engine
```
