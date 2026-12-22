# GLiNER2.5-Decide

English zero-shot decision model from the GLiNER2 family: given a text and caller-named tasks and labels, one forward pass returns a probability for every label. A request can carry several tasks at once, single-label or multi-label, with an optional question per task and optional label descriptions. The encoder is DeBERTa-v3-large with GLiNER2's classification head (340M parameters).[^1]

## Setup

If you haven't installed `uv`, install it by

```bash
brew install uv
```

## Export

```sh
uv run coreai.decision.export gliner2.5-decide
```

Saves to `<repo-root>/exports/gliner2.5-decide/` (macOS, GPU, float16 compute). Pass `--output-dir <path>` to change the parent directory; `--compute-precision float32` writes `gliner2.5-decide-float32/`.

```sh
uv run coreai.decision.export gliner2.5-decide --platform iOS
```

Saves to `<repo-root>/exports/gliner2.5-decide-ios/`: the same bundle for the Neural Engine, float16 only. The encoder is rewritten for the Neural Engine ([`models/ios/gliner2.py`](../../python/src/coreai_models/models/ios/gliner2.py): channels-first layout, 1x1-convolution linears, overflow-safe float16 LayerNorms, DeBERTa's relative-position scores folded into the attention mask, and the label states read with a one-hot matmul); the inputs and outputs are the macOS bundle's.

```sh
uv run coreai.decision.export --help
```

**Options:**

| Flag                   | Description                                        | Default                |
| ---------------------- | -------------------------------------------------- | ---------------------- |
| `--platform`           | `macOS` (GPU) or `iOS` (Neural Engine)             | `macOS`                |
| `--compute-precision`  | `float16` or `float32` (iOS: `float16`)            | `float16`              |
| `--output-dir`         | Parent directory for the bundle                    | `<repo-root>/exports/` |
| `--model-dir`          | A local snapshot directory instead of downloading  | —                      |
| `--overwrite`          | Overwrite an existing bundle                       | —                      |
| `--include-debug-info` | Embed conversion debug info in the `.aimodel` file | —                      |
| `--dry-run`            | Print the export plan without writing              | —                      |
| `--list-models`        | List the supported models and exit                 | —                      |

**Supported models:**

| Model            | HuggingFace ID           | Parameters |
| ---------------- | ------------------------ | ---------- |
| gliner2.5-decide | fastino/GLiNER2.5-Decide | 340M       |

## Bundle

`metadata.json` (`kind: "decision"`, [contract](../../python/src/coreai_models/decision/contract.py)) lists `model.aimodel` under `assets`; `compute_units` is `["gpu"]` for the macOS bundle and `["neural_engine"]` for the iOS bundle. The asset has one batch-1 function per token length, sharing one copy of the weights:

| Function | Tokens | Label slots | Inputs                                                                         | Output                 |
| -------- | ------ | ----------- | ------------------------------------------------------------------------------ | ---------------------- |
| `len128` | 128    | 64          | `input_ids`, `attention_mask` `int32[1,128]`, `label_positions` `int32[1,64]` | `logits` `float32[1,64]` |
| `len256` | 256    | 64          | same, `L = 256`                                                                | same                   |
| `len512` | 512    | 64          | same, `L = 512`                                                                | same                   |

## Run in Swift

`decision-runner` runs a bundle on a text and prints each task's label probabilities and
selected labels as JSON:

```sh
swift run -c release decision-runner --bundle exports/gliner2.5-decide \
  --text "My subscription renewed after the service was already down. Can I get that charge refunded?" \
  --tasks '[{"name": "intent", "labels": ["order_status", "refund_request", "cancel_subscription", "other"]},
            {"name": "topics", "labels": ["billing", "outage", "shipping"], "multi_label": true}]'
```

`--tasks` is a JSON array (`--tasks-file` reads it from a file, and `--text-file` the text); a task has a `name` and `labels`, and optionally
`multi_label`, `threshold`, a `prompt` question and `descriptions` (label -> description).
`--compute-unit` (`gpu` or `neural_engine`) overrides the bundle's compute unit, and `--repeats N`
times the request.

In an app, the `CoreAIDecisionModels` library runs the bundle:

```swift
import CoreAIDecisionModels

let model = try await CoreAIDecisionModel(resourcesAt: bundleURL)
let result = try await model.classify(text, tasks: [
    try DecisionTask(name: "intent", labels: ["order_status", "refund_request", "other"]),
    try DecisionTask(name: "topics", labels: ["billing", "outage"], multiLabel: true),
])
for task in result.tasks { print(task.task, task.selected, task.probabilities) }
```

`result.droppedWords` counts the trailing words left out of a text longer than 512 tokens.
`DecisionModelTests` tests the encoder, the limits and the probabilities on synthetic inputs.
With `COREAI_TEST_DECISION_BUNDLES=<dir>` (holding `gliner2.5-decide` and/or
`gliner2.5-decide-ios`), it also checks the token rows and probabilities of the exported bundles
against the 25 accuracy requests below.

## Using the bundle

A host runs a request as follows (`decision` block of `metadata.json`):

- **Tasks:** each task is the pieces `(`, `[P]`, the prompt, `(`, then `[L]` and the label for each label, then `)`, `)`. The prompt is the task name, or `name: question` when the task has a question; each label description appends ` [DESCRIPTION] label: description`. Tasks are joined with `[SEP_STRUCT]`, and `[SEP_TEXT]` follows the last.
- **Text:** append `.` unless the text ends in `.`, `!` or `?`, split it into words with `text.word_pattern` (case-insensitive) and lowercase each word.
- **Tokens:** tokenize every piece and word on its own with the bundled tokenizer, without special tokens, and concatenate the ids. Marker text (`[P]`, `[L]`, `[DESCRIPTION]`, ...) is never tokenized: split a piece at it and write the marker's `markers.<role>.id`. Record the position of each `[L]` token.
- **Limits:** the longest function holds 512 tokens and 64 labels. When the row is longer than 512 tokens, drop trailing text words (whole words, never part of one) until it fits, and report how many were dropped. Refuse a request whose tasks alone, with `[SEP_TEXT]`, take more than 512 tokens, or whose tasks have more than 64 labels in total.
- **Call:** pick the shortest function that holds the row, right-pad `input_ids` with `text.pad_token_id`, set `attention_mask` to 1 on real tokens, and pass the `[L]` positions in `label_positions` (padded with 0).
- **Probabilities:** softmax across a single-label task's logits, sigmoid on each logit of a multi-label task. A multi-label task selects the labels at or above its threshold (default `0.5`), or its most probable label when none is.

The tokenizer is the checkpoint's SentencePiece Unigram `tokenizer.json`. `swift-transformers` 1.4.0 has no `DebertaV2Tokenizer` entry, so `CoreAIDecisionModels` loads it through its Unigram class (registered as `XLMRobertaTokenizer`); writing the markers by id, as above, also covers that tokenizer's lack of ids for added tokens. Done this way, Swift reproduces the token ids of all 25 accuracy requests below.

## Accuracy

Parity with the `gliner2` package (2.2.0, PyTorch float32 on CPU) on 25 requests (36 tasks: single-label, multi-task, multi-label, questions, label descriptions, ordinal scales; 30 to 444 tokens, every function length). Token ids equal the package's on all 25 requests. PyTorch rows run on the CPU; Core AI rows run the exported bundles through the Core AI Python runtime on a Mac, on the compute unit named in the row.

| Runtime                                        | max \|Δ logit\| | max \|Δ p\| | Argmax agreement | Selections agreement |
| ---------------------------------------------- | --------------- | ----------- | ---------------- | -------------------- |
| PyTorch definition, float32 (CPU)              | 4.3e-6          | 8.1e-7      | 36/36            | —                    |
| Core AI float32 bundle, GPU                    | 1.1e-5          | 2.6e-6      | 36/36            | 36/36                |
| Core AI float32 bundle, CPU                    | 6.7e-6          | 1.2e-6      | 36/36            | 36/36                |
| Core AI float16 bundle, GPU                    | 6.2e-3          | 2.1e-3      | 36/36            | 36/36                |
| PyTorch iOS definition, float16 (CPU)          | 2.2e-2          | 3.5e-3      | 36/36            | 36/36                |
| Core AI iOS bundle, Neural Engine              | 3.0e-2          | 8.3e-3      | 36/36            | 36/36                |

`CoreAIDecisionModels` in Swift, from the text and the tasks, gives the same token ids on all 25 requests, max |Δ p| 2.1e-3 with the float16 bundle on the GPU and 8.3e-3 with the iOS bundle on the Neural Engine, and 36/36 selections on both.

[^1]: [Paper](https://arxiv.org/abs/2507.18546) · [GitHub](https://github.com/fastino-ai/GLiNER2) · [HuggingFace](https://huggingface.co/fastino/GLiNER2.5-Decide)
