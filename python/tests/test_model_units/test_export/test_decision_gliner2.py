# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the GLiNER2 decision-model exporter and host (``coreai_models.decision``).

Request encoding, probabilities, metadata and CLI tests need no hardware or weights. The bundle
tests export a tiny random GLiNER2 checkpoint with a word-level tokenizer and compare the Core AI
runtime (CPU and GPU) with Hugging Face's ``DebertaV2Model`` plus a reference head. The last two
tests run only when the ``fastino/GLiNER2.5-Decide`` snapshot is in the local Hugging Face cache:
they compare encodings, logits and probabilities with values recorded from the ``gliner2``
package, the second on full 512-token rows in float32 and float16.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import shutil
import struct
import zlib
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from coreai_models.decision import export as decision_export
from coreai_models.decision.contract import io_specs, validate_block
from coreai_models.decision.gliner2 import (
    GLINER2_5_DECIDE,
    MARKERS,
    WORD_PATTERN,
    Task,
    check_text_rules,
    decide,
    decision_block,
    encode_request,
    probabilities,
    text_words,
)
from tests.test_model_units.test_export._decision_host import (
    DecisionBundle,
    as_json,
    parse_tasks,
)
from tests.test_model_units.test_export._embedding_host import (
    REVISION,
    asset_signatures,
    run_function,
    runtime_options,
)
from tests.test_model_units.test_export._gliner2_full_length import (
    cached_snapshot,
    check_full_length,
)

ACTIVATION = {"single_label": "softmax", "multi_label": "sigmoid"}
TEXT_BLOCK = {
    "embedded_tokenizer": True,
    "pad_token_id": 0,
    "append_period": True,
    "lowercase_words": True,
    "word_pattern": WORD_PATTERN,
}
WORDS = [
    "[UNK]",
    "(",
    ")",
    ":",
    ".",
    "?",
    "intent",
    "refund",
    "cancel",
    "other",
    "urgency",
    "low",
    "high",
    "is",
    "it",
    "urgent",
    "my",
    "card",
    "was",
    "charged",
    "twice",
    "please",
    "help",
]
MARKER_IDS = {role: 30 + i for i, role in enumerate(MARKERS)}
VOCAB = 40
# Functions len16 and len32 with 8 label slots.
TINY = dataclasses.replace(GLINER2_5_DECIDE, length_buckets=(16, 32), max_labels=8)


def _word_tokenizer():
    """A word-level tokenizer: ``WORDS`` take ids 0.., the markers ``MARKER_IDS``, ``[PAD]`` 39."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {word: i for i, word in enumerate(WORDS)}
    vocab |= {MARKERS[role]: i for role, i in MARKER_IDS.items()}
    vocab["[PAD]"] = VOCAB - 1
    vocab |= {f"<unused{i}>": i for i in range(VOCAB) if i not in vocab.values()}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    fast.add_special_tokens({"additional_special_tokens": list(MARKERS.values())})
    return fast


def _tokenize(tokenizer):
    return lambda piece: tokenizer(piece, add_special_tokens=False)["input_ids"]


TASKS = [
    Task("intent", ("refund", "cancel", "other")),
    Task("urgency", ("low", "high"), multi_label=True, prompt="is it urgent?"),
]


# --- Requests ---


def test_task_from_spec_accepts_the_classify_text_forms():
    plain = Task.from_spec("intent", ["refund", "cancel"])
    assert (plain.labels, plain.multi_label, plain.prompt) == (("refund", "cancel"), False, None)
    described = Task.from_spec("intent", {"refund": "Money back", "cancel": "Stop it"})
    assert (
        described.labels == ("refund", "cancel") and described.descriptions["cancel"] == "Stop it"
    )
    full = Task.from_spec(
        "tags",
        {"labels": ["a", "b"], "multi_label": True, "cls_threshold": 0.3, "prompt": "Which?"},
    )
    assert (full.multi_label, full.threshold, full.prompt) == (True, 0.3, "Which?")
    with pytest.raises(ValueError, match="unsupported options"):
        Task.from_spec("t", {"labels": ["a"], "top_k": 2})
    with pytest.raises(ValueError, match="repeats"):
        Task("t", ("a", "a"))


@pytest.mark.parametrize(
    "spec",
    ["refund", 3, ["a", 2], [None], {"a": 1}, {1: "x"}, {"labels": "ab"}, {"labels": [["a"]]}],
)
def test_task_from_spec_rejects_malformed_labels(spec):
    with pytest.raises(ValueError, match="labels must be|must map strings"):
        Task.from_spec("t", spec)


def test_text_rules_must_be_the_supported_ones():
    check_text_rules(TEXT_BLOCK)
    for key, value in (
        ("lowercase_words", False),
        ("append_period", False),
        ("word_pattern", r"\S+"),
    ):
        with pytest.raises(ValueError, match="unsupported text rules"):
            check_text_rules({**TEXT_BLOCK, key: value})


def test_task_pieces():
    """``( [P] prompt ( [L] label ... ) )``; descriptions follow the prompt in caller order."""
    task = Task(
        "intent",
        ("refund", "cancel"),
        prompt="What is wanted?",
        descriptions={"cancel": "Stop it", "refund": "Money back", "unused": "x"},
    )
    assert task.pieces() == [
        "(",
        "[P]",
        "intent: What is wanted? [DESCRIPTION] cancel: Stop it [DESCRIPTION] refund: Money back",
        "(",
        "[L]",
        "refund",
        "[L]",
        "cancel",
        ")",
        ")",
    ]


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Please Help", ["please", "help", "."]),
        ("Is it urgent?", ["is", "it", "urgent", "?"]),
        ("", ["."]),
        (
            "Mail ops@example.org or see https://x.example/a?b=1 now!",
            ["mail", "ops@example.org", "or", "see", "https://x.example/a?b=1", "now", "!"],
        ),
        (
            "@team re-open the well_known café's ticket",
            ["@team", "re-open", "the", "well_known", "café", "'", "s", "ticket", "."],
        ),
        ("été ok.", ["été", "ok", "."]),
    ],
)
def test_text_words(text, words):
    assert text_words(text) == words


def test_encode_request_layout():
    """Tasks, separators and words in order; label positions point at the ``[L]`` markers."""
    tokenizer = _word_tokenizer()
    request = encode_request(_tokenize(tokenizer), MARKER_IDS, "My card was charged twice", TASKS)
    w = {word: i for i, word in enumerate(WORDS)}
    m = MARKER_IDS
    first = [w["("], m["prompt"], w["intent"], w["("]]
    first += [m["label"], w["refund"], m["label"], w["cancel"], m["label"], w["other"]]
    first += [w[")"], w[")"]]
    second = [w["("], m["prompt"], w["urgency"], w[":"], w["is"], w["it"], w["urgent"], w["?"]]
    second += [w["("], m["label"], w["low"], m["label"], w["high"], w[")"], w[")"]]
    text = [w[x] for x in ("my", "card", "was", "charged", "twice", ".")]
    assert request.input_ids == first + [m["sep_struct"]] + second + [m["sep_text"]] + text
    assert [request.input_ids[p] for p in request.label_positions] == [m["label"]] * 5
    assert request.label_positions == [4, 6, 8, 22, 24]
    assert (request.label_counts, request.dropped_words) == ([3, 2], 0)


def test_markers_are_written_by_id():
    """Marker text, also inside a prompt with label descriptions, takes the marker id; only the
    text between markers reaches the tokenizer."""
    seen: list[str] = []

    def tokenize(text: str) -> list[int]:
        seen.append(text)
        return [100 + len(text)]

    task = Task("intent", ("a", "b"), descriptions={"a": "first"})
    request = encode_request(tokenize, MARKER_IDS, "ok", [task])
    m = MARKER_IDS
    assert request.input_ids[:4] == [101, m["prompt"], 100 + len("intent "), m["description"]]
    assert not any(marker in text for text in seen for marker in MARKERS.values())
    assert [request.input_ids[p] for p in request.label_positions] == [m["label"]] * 2


def test_encode_request_drops_trailing_words_to_fit():
    tokenizer = _word_tokenizer()
    full = encode_request(_tokenize(tokenizer), MARKER_IDS, "My card was charged twice", TASKS)
    cut = encode_request(
        _tokenize(tokenizer), MARKER_IDS, "My card was charged twice", TASKS, max_tokens=31
    )
    # 29 task tokens, then "my" and "card"; "was", "charged", "twice" are dropped, and the
    # appended "." is not counted.
    assert cut.input_ids == full.input_ids[:31] and cut.dropped_words == 3
    with pytest.raises(ValueError, match="the tasks take"):
        encode_request(_tokenize(tokenizer), MARKER_IDS, "x", TASKS, max_tokens=20)
    with pytest.raises(ValueError, match="at least one task"):
        encode_request(_tokenize(tokenizer), MARKER_IDS, "x", [])


def test_dropped_words_leave_out_the_appended_period():
    """A text that fits exactly when only the appended ``.`` does not drops none of its words."""
    tokenizer = _word_tokenizer()
    text = "My card was charged twice"
    full = encode_request(_tokenize(tokenizer), MARKER_IDS, text, TASKS)
    assert len(full.input_ids) == 35 and full.input_ids[-1] == WORDS.index(".")
    fit = encode_request(_tokenize(tokenizer), MARKER_IDS, text, TASKS, max_tokens=34)
    assert fit.input_ids == full.input_ids[:34] and fit.dropped_words == 0
    one = encode_request(_tokenize(tokenizer), MARKER_IDS, text, TASKS, max_tokens=33)
    assert one.input_ids == full.input_ids[:33] and one.dropped_words == 1
    # The caller's own "." is a word of the text.
    own = encode_request(_tokenize(tokenizer), MARKER_IDS, text + ".", TASKS, max_tokens=34)
    assert own.dropped_words == 1


def test_probabilities_and_decisions():
    """Softmax across a single-label task, sigmoid per label of a multi-label task."""
    logits = [2.0, 0.0, -1.0, 0.5, -3.0]
    single, multi = probabilities(logits, TASKS, ACTIVATION)
    exps = [math.exp(v) for v in logits[:3]]
    assert single == pytest.approx([e / sum(exps) for e in exps])
    assert multi == pytest.approx([1 / (1 + math.exp(-0.5)), 1 / (1 + math.exp(3.0))])
    assert decide(TASKS[0], single, 0.5) == ["refund"]
    assert decide(TASKS[1], multi, 0.5) == ["low"]
    # Nothing at or above the threshold: the most probable label.
    assert decide(TASKS[1], [0.2, 0.3], 0.5) == ["high"]
    picky = dataclasses.replace(TASKS[1], threshold=0.01)
    assert decide(picky, multi, 0.5) == ["low", "high"]


# --- Metadata ---


def test_decision_block():
    block = decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float16")
    validate_block(block, {"model": "model.aimodel"})
    assert [f["function"] for f in block["functions"]] == ["len128", "len256", "len512"]
    assert {f["labels"] for f in block["functions"]} == {64}
    assert (block["inputs"], block["outputs"]) == io_specs()
    assert block["markers"]["label"] == {"text": "[L]", "id": MARKER_IDS["label"]}
    assert block["activation"] == ACTIVATION
    with pytest.raises(ValueError, match="computes in"):
        decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "bfloat16")
    assert block["compute_units"] == ["gpu"]


def test_ios_decision_block():
    """The iOS block runs on the Neural Engine in float16 with the macOS block's inputs and
    outputs."""
    block = decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float16", "iOS")
    validate_block(block, {"model": "model.aimodel"})
    macos = decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float16")
    assert block["compute_units"] == ["neural_engine"]
    assert {k: v for k, v in block.items() if k != "compute_units"} == {
        k: v for k, v in macos.items() if k != "compute_units"
    }
    with pytest.raises(ValueError, match="on iOS computes in float16"):
        decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float32", "iOS")
    with pytest.raises(ValueError, match="no watchOS export"):
        decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float16", "watchOS")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "other"}, "unknown format"),
        ({"activation": {"single_label": "softmax", "multi_label": "relu"}}, "multi_label"),
        ({"functions": []}, "non-empty"),
        ({"functions": [{"function": "a", "length": 8, "labels": 9}]}, "labels <= length"),
        ({"default_threshold": 2}, "default_threshold"),
        ({"compute_units": []}, "compute_units"),
        ({"compute_units": ["ane"]}, "compute_units"),
        (
            {"compute_units": ["neural_engine"], "compute_precision": "float32"},
            "neural_engine bundle computes in float16",
        ),
        ({"markers": {}}, "markers lacks"),
        ({"markers": {**{r: {"text": "x", "id": 1} for r in MARKERS}, "label": 7}}, "'label'"),
        ({"markers": {r: {"text": "x", "id": "1"} for r in MARKERS}}, "id: int"),
        ({"text": {"pad_token_id": 0}}, "text.word_pattern"),
        ({"text": {**TEXT_BLOCK, "pad_token_id": True}}, "text.pad_token_id"),
        ({"text": {**TEXT_BLOCK, "append_period": "yes"}}, "text.append_period"),
        ({"compute_precision": "bfloat16"}, "compute_precision 'bfloat16'"),
        ({"compute_precision": None}, "compute_precision None"),
        ({"activation": "softmax"}, "activation must be an object"),
        ({"markers": ["prompt"]}, "markers must be an object"),
        ({"functions": "len128"}, "functions must be an array"),
        ({"functions": ["len128"]}, "function entry must be an object"),
        ({"functions": [{"function": "a", "length": True, "labels": True}]}, "integer length"),
        ({"functions": [{"function": "a", "length": 8, "labels": False}]}, "integer length"),
        ({"default_threshold": True}, "default_threshold True is not a number"),
    ],
)
def test_validate_block_rejects(change, message):
    block = decision_block(GLINER2_5_DECIDE, MARKER_IDS, 0, "float16")
    with pytest.raises(ValueError, match=message):
        validate_block({**block, **change}, {"model": "model.aimodel"})


def test_read_pad_token_id_takes_the_tokenizer_and_checks_the_config(tmp_path):
    """The pad id is the tokenizer's; a config that leaves it out or disagrees is refused."""
    from types import SimpleNamespace

    from coreai_models.decision.gliner2 import read_pad_token_id

    def snapshot(encoder_config: dict) -> Path:
        (tmp_path / "config.json").write_text(json.dumps({"encoder_config": encoder_config}))
        return tmp_path

    tokenizer = _word_tokenizer()
    assert read_pad_token_id(snapshot({"pad_token_id": VOCAB - 1}), tokenizer) == VOCAB - 1
    with pytest.raises(ValueError, match="encoder_config.pad_token_id .* is None"):
        read_pad_token_id(snapshot({}), tokenizer)
    with pytest.raises(ValueError, match="pads with 39"):
        read_pad_token_id(snapshot({"pad_token_id": 0}), tokenizer)
    with pytest.raises(ValueError, match="no pad token"):
        read_pad_token_id(snapshot({"pad_token_id": 0}), SimpleNamespace(pad_token_id=None))


# --- Bundle (tiny random checkpoint) ---


def _encoder_config() -> dict:
    return {
        "model_type": "deberta-v2",
        "vocab_size": VOCAB,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "relative_attention": True,
        "position_buckets": 8,
        "max_relative_positions": 16,
        "pos_att_type": ["p2c", "c2p"],
        "share_att_key": True,
        "norm_rel_ebd": "layer_norm",
        "position_biased_input": False,
        "type_vocab_size": 0,
        "layer_norm_eps": 1e-7,
        "hidden_act": "gelu",
        "pad_token_id": VOCAB - 1,
    }


def _reference(snapshot: Path) -> tuple[nn.Module, nn.Module]:
    """Hugging Face's encoder and a plain head with the snapshot's weights."""
    from safetensors.torch import load_file
    from transformers import DebertaV2Config, DebertaV2Model

    tensors = load_file(str(snapshot / "model.safetensors"))
    encoder = DebertaV2Model(DebertaV2Config(**_encoder_config())).eval()
    encoder.load_state_dict(
        {k[len("encoder.") :]: v for k, v in tensors.items() if k.startswith("encoder.")},
        strict=False,
    )
    head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1)).eval()
    head.load_state_dict(
        {k[len("classifier.") :]: v for k, v in tensors.items() if k.startswith("classifier.")}
    )
    return encoder, head


def _reference_logits(snapshot: Path, ids: torch.Tensor, positions: list[int]) -> torch.Tensor:
    encoder, head = _reference(snapshot)
    with torch.no_grad():
        hidden = encoder(input_ids=ids.long()).last_hidden_state[0]
        return head(hidden[positions]).squeeze(-1)


def _snapshot(root: Path) -> Path:
    """A fake HF snapshot of a tiny GLiNER2 checkpoint with the word-level tokenizer."""
    from transformers import DebertaV2Config, DebertaV2Model

    snap = root / "models--fastino--GLiNER2.5-Decide" / "snapshots" / REVISION
    snap.mkdir(parents=True)
    config = {
        "model_type": "gliner2",
        "architecture": "span",
        "token_pooling": "first",
        "encoder_config": _encoder_config(),
    }
    (snap / "config.json").write_text(json.dumps(config))
    _word_tokenizer().save_pretrained(snap)
    torch.manual_seed(0)
    encoder = DebertaV2Model(DebertaV2Config(**_encoder_config()))
    head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))
    tensors = {f"encoder.{k}": v for k, v in encoder.state_dict().items() if "position" not in k}
    tensors |= {f"classifier.{k}": v for k, v in head.state_dict().items()}
    with torch.no_grad():
        for value in tensors.values():
            value.add_(torch.randn_like(value) * 0.2)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(snap / "model.safetensors"))
    return snap


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory) -> tuple[Path, Path]:
    """``(snapshot, bundle)``: ``TINY`` exported in float32 from a tiny random checkpoint."""
    root = tmp_path_factory.mktemp("gliner2")
    snapshot = _snapshot(root / "hf")
    out = root / "bundle"
    decision_export.export_bundle(TINY, out, compute_precision="float32", model_dir=str(snapshot))
    return snapshot, out


@pytest.fixture(scope="module")
def tiny_ios_bundle(tiny_bundle, tmp_path_factory) -> tuple[Path, Path]:
    """``(snapshot, bundle)``: ``TINY`` exported for iOS (float16, Neural Engine program)."""
    snapshot, _ = tiny_bundle
    out = tmp_path_factory.mktemp("gliner2-ios") / "bundle"
    decision_export.export_bundle(TINY, out, platform="iOS", model_dir=str(snapshot))
    return snapshot, out


def test_runtime_options_refuse_unknown_compute_units():
    for name in ("ane", "neuralEngine", "GPU"):
        with pytest.raises(KeyError, match="unknown compute unit"):
            runtime_options(name)


def test_tiny_ios_bundle_files_match_metadata(tiny_ios_bundle):
    _, out = tiny_ios_bundle
    meta = json.loads((out / "metadata.json").read_text())
    assert sorted(p.name for p in out.iterdir()) == ["metadata.json", "model.aimodel", "tokenizer"]
    assert (meta["kind"], meta["name"]) == ("decision", "gliner2.5-decide-ios")
    block = meta["decision"]
    validate_block(block, meta["assets"])
    assert (block["compute_precision"], block["compute_units"]) == ("float16", ["neural_engine"])
    signatures = asset_signatures(out / "model.aimodel")
    assert sorted(signatures) == ["len16", "len32"]
    for name, (inputs, outputs) in signatures.items():
        length = int(name[3:])
        assert [n for n, _ in inputs] == ["input_ids", "attention_mask", "label_positions"]
        assert f"Int32, 1 × {length})" in inputs[0][1] and "Int32, 1 × 8)" in inputs[2][1]
        assert outputs[0][0] == "logits" and "Float32, 1 × 8)" in outputs[0][1]


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("compute_unit", ["cpu", "gpu", "neural_engine"])
def test_tiny_ios_bundle_matches_reference(tiny_ios_bundle, compute_unit):
    """The Neural Engine program on a right-padded row matches Hugging Face's encoder plus the
    head within float16 error."""
    options = runtime_options(compute_unit)
    snapshot, out = tiny_ios_bundle
    tokenizer = _word_tokenizer()
    for length, text, tasks in (
        (16, "help", TASKS[:1]),
        (32, "My card was charged twice", TASKS[:1]),
    ):
        request = encode_request(_tokenize(tokenizer), MARKER_IDS, text, tasks)
        n, k = len(request.input_ids), len(request.label_positions)
        ids = torch.full((1, length), VOCAB - 1, dtype=torch.int32)
        ids[0, :n] = torch.tensor(request.input_ids)
        mask = torch.zeros(1, length, dtype=torch.int32)
        mask[0, :n] = 1
        positions = torch.zeros(1, 8, dtype=torch.int32)
        positions[0, :k] = torch.tensor(request.label_positions)
        inputs = {"input_ids": ids, "attention_mask": mask, "label_positions": positions}
        (got,) = run_function(out / "model.aimodel", f"len{length}", inputs, options).values()
        want = _reference_logits(
            snapshot, torch.tensor([request.input_ids]), request.label_positions
        )
        torch.testing.assert_close(got[0, :k], want, atol=3e-2, rtol=0)


@pytest.mark.flaky(reruns=5)
def test_ios_host_defaults_to_the_neural_engine(tiny_ios_bundle):
    """``DecisionBundle`` prefers the bundle's compute unit and selects like the
    reference."""
    runtime_options("neural_engine")
    snapshot, out = tiny_ios_bundle
    text = "my card was charged twice please help"

    async def run():
        async with DecisionBundle(out) as bundle:
            assert bundle.compute_unit == "neural_engine"
            return bundle.encode(text, TASKS), await bundle.classify(text, TASKS)

    request, result = asyncio.run(run())
    want = _reference_logits(snapshot, torch.tensor([request.input_ids]), request.label_positions)
    expected = probabilities(want.tolist(), TASKS, ACTIVATION)
    for task, got, probs in zip(TASKS, result.tasks, expected, strict=True):
        assert list(got.probabilities.values()) == pytest.approx(probs, abs=1e-2)
        assert got.selected == decide(task, probs, 0.5)


def test_tiny_bundle_files_match_metadata(tiny_bundle):
    _, out = tiny_bundle
    meta = json.loads((out / "metadata.json").read_text())
    assert sorted(p.name for p in out.iterdir()) == ["metadata.json", "model.aimodel", "tokenizer"]
    assert (meta["kind"], meta["name"]) == ("decision", "gliner2.5-decide-float32")
    assert meta["source"]["hf_revision"] == REVISION
    block = meta["decision"]
    validate_block(block, meta["assets"])
    assert block["markers"]["sep_text"]["id"] == MARKER_IDS["sep_text"]
    assert block["text"]["pad_token_id"] == VOCAB - 1
    signatures = asset_signatures(out / "model.aimodel")
    assert sorted(signatures) == ["len16", "len32"]
    for name, (inputs, outputs) in signatures.items():
        length = int(name[3:])
        assert [n for n, _ in inputs] == ["input_ids", "attention_mask", "label_positions"]
        assert f"Int32, 1 × {length})" in inputs[0][1] and "Int32, 1 × 8)" in inputs[2][1]
        assert outputs[0][0] == "logits" and "Float32, 1 × 8)" in outputs[0][1]


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("compute_unit", ["cpu", "gpu"])
def test_tiny_bundle_matches_reference(tiny_bundle, compute_unit):
    """Each function on a right-padded row matches Hugging Face's encoder plus the head on the
    unpadded row within atol = rtol = 1e-4."""
    options = runtime_options(compute_unit)
    snapshot, out = tiny_bundle
    tokenizer = _word_tokenizer()
    for length, text, tasks in (
        (16, "help", TASKS[:1]),
        (32, "My card was charged twice", TASKS[:1]),
    ):
        request = encode_request(_tokenize(tokenizer), MARKER_IDS, text, tasks)
        n, k = len(request.input_ids), len(request.label_positions)
        assert n < length
        ids = torch.full((1, length), VOCAB - 1, dtype=torch.int32)
        ids[0, :n] = torch.tensor(request.input_ids)
        mask = torch.zeros(1, length, dtype=torch.int32)
        mask[0, :n] = 1
        positions = torch.zeros(1, 8, dtype=torch.int32)
        positions[0, :k] = torch.tensor(request.label_positions)
        inputs = {"input_ids": ids, "attention_mask": mask, "label_positions": positions}
        (got,) = run_function(out / "model.aimodel", f"len{length}", inputs, options).values()
        want = _reference_logits(
            snapshot, torch.tensor([request.input_ids]), request.label_positions
        )
        torch.testing.assert_close(got[0, :k], want, atol=1e-4, rtol=1e-4)


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("compute_unit", ["cpu", "gpu"])
def test_host_classifies_like_the_reference(tiny_bundle, compute_unit):
    """``DecisionBundle`` picks the shortest function, and its probabilities and selections
    follow the reference logits."""
    runtime_options(compute_unit)
    snapshot, out = tiny_bundle
    tasks = parse_tasks(
        {
            "intent": ["refund", "cancel", "other"],
            "urgency": {"labels": ["low", "high"], "multi_label": True, "prompt": "is it urgent?"},
        }
    )

    async def run():
        async with DecisionBundle(out, compute_unit) as bundle:
            short = bundle.encode("help", tasks[:1])
            long = bundle.encode("my card was charged twice please help", tasks)
            assert bundle.function_for(short)["function"] == "len16"
            assert bundle.function_for(long)["function"] == "len32"
            return long, await bundle.classify("my card was charged twice please help", tasks)

    request, result = asyncio.run(run())
    assert result.dropped_words == request.dropped_words
    results = result.tasks
    want = _reference_logits(snapshot, torch.tensor([request.input_ids]), request.label_positions)
    expected = probabilities(want.tolist(), tasks, ACTIVATION)
    for task, result, probs in zip(tasks, results, expected, strict=True):
        assert result.task == task.name
        assert list(result.probabilities.values()) == pytest.approx(probs, abs=1e-4)
        assert result.selected == decide(task, probs, 0.5)


LONG_TEXT = "my card was charged twice please help " * 4


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("compute_unit", ["cpu", "gpu"])
def test_host_reports_dropped_words(tiny_bundle, compute_unit):
    """A text longer than the longest function loses trailing words, and ``classify`` says how
    many."""
    runtime_options(compute_unit)
    _, out = tiny_bundle
    tasks = TASKS[:1]

    async def run():
        async with DecisionBundle(out, compute_unit) as bundle:
            return bundle.encode(LONG_TEXT, tasks), await bundle.classify(LONG_TEXT, tasks)

    request, result = asyncio.run(run())
    assert len(request.input_ids) == 32
    # 19 words fit; the appended "." is not counted.
    assert result.dropped_words == request.dropped_words == len(text_words(LONG_TEXT)) - 1 - 19
    assert as_json(result)["dropped_words"] == result.dropped_words


def test_host_refuses_other_text_rules(tiny_bundle, tmp_path):
    _, out = tiny_bundle
    copy = tmp_path / "bundle"
    shutil.copytree(out, copy)
    meta = json.loads((copy / "metadata.json").read_text())
    meta["decision"]["text"]["lowercase_words"] = False
    (copy / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="unsupported text rules"):
        DecisionBundle(copy)


def test_export_checks_the_precision_before_touching_anything(tiny_bundle, tmp_path, monkeypatch):
    """An unsupported precision is refused before the output is touched or a snapshot is
    fetched."""
    _, out = tiny_bundle
    copy = tmp_path / "bundle"
    shutil.copytree(out, copy)

    def fail(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("must not resolve a snapshot")

    monkeypatch.setattr(decision_export, "resolve_snapshot", fail)
    with pytest.raises(ValueError, match="computes in"):
        decision_export.export_bundle(TINY, copy, compute_precision="bfloat16", overwrite=True)
    assert sorted(p.name for p in copy.iterdir()) == ["metadata.json", "model.aimodel", "tokenizer"]
    assert [p.name for p in tmp_path.iterdir()] == ["bundle"]


def test_export_downloads_the_weights_patterns(tmp_path, monkeypatch):
    """Without ``model_dir`` the export downloads the JSON and safetensors files."""
    import huggingface_hub

    calls = []

    def download(repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        raise RuntimeError("offline")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    with pytest.raises(RuntimeError, match="offline"):
        decision_export.export_bundle(TINY, tmp_path / "out")
    assert calls == [("fastino/GLiNER2.5-Decide", ["*.json", "*.safetensors"])]
    assert not (tmp_path / "out").exists()


def test_export_refuses_an_existing_bundle(tiny_bundle):
    snapshot, out = tiny_bundle
    with pytest.raises(FileExistsError):
        decision_export.export_bundle(TINY, out, model_dir=str(snapshot))


def test_failed_overwrite_keeps_the_existing_bundle(tiny_bundle, tmp_path, monkeypatch):
    """``overwrite`` replaces the bundle only once the new one is complete: a failed export
    leaves the old bundle and no partial directory."""
    snapshot, out = tiny_bundle
    copy = tmp_path / "bundle"
    shutil.copytree(out, copy)
    before = (copy / "metadata.json").read_text()

    def fail(*args, **kwargs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(decision_export, "export_program", fail)
    with pytest.raises(RuntimeError, match="conversion failed"):
        decision_export.export_bundle(
            TINY, copy, compute_precision="float32", overwrite=True, model_dir=str(snapshot)
        )
    assert (copy / "metadata.json").read_text() == before
    assert (copy / "model.aimodel").exists()
    assert {p.name for p in tmp_path.iterdir()} == {"bundle", ".bundle.lock"}


# --- CLI and registry ---


def test_cli_dry_run_and_list_models(capsys):
    assert decision_export.main(["fastino/GLiNER2.5-Decide", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "precision: float16" in out and "len128, len256, len512" in out
    assert out.rstrip().endswith("gliner2.5-decide")
    argv = ["gliner2.5-decide", "--compute-precision", "float32", "--dry-run"]
    assert decision_export.main(argv) == 0
    assert capsys.readouterr().out.rstrip().endswith("gliner2.5-decide-float32")
    argv = ["gliner2.5-decide", "--platform", "iOS", "--dry-run"]
    assert decision_export.main(argv) == 0
    out = capsys.readouterr().out
    assert "platform:  iOS" in out and "precision: float16" in out
    assert out.rstrip().endswith("gliner2.5-decide-ios")
    assert decision_export.main(["--list-models"]) == 0
    assert capsys.readouterr().out.split() == [
        "gliner2.5-decide",
        "fastino/GLiNER2.5-Decide",
        "macOS:float16,float32",
        "iOS:float16",
    ]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nope"], "No decision model"),
        (["gliner2.5-decide", "--compute-precision", "bfloat16"], "invalid choice"),
        ([], "a model is required"),
        (["gliner2.5-decide", "--platform", "iOS", "--compute-precision", "float32"], "on iOS"),
    ],
)
def test_cli_refuses(argv, message, capsys):
    with pytest.raises(SystemExit) as info:
        decision_export.main(argv)
    assert info.value.code == 2 and message in capsys.readouterr().err


def test_cli_refuses_an_existing_bundle_without_overwrite(tmp_path, capsys):
    """An existing bundle without ``--overwrite`` is a usage error, also with ``--dry-run``."""
    (tmp_path / "gliner2.5-decide").mkdir()
    for extra in ([], ["--dry-run"]):
        with pytest.raises(SystemExit) as info:
            decision_export.main(["gliner2.5-decide", "--output-dir", str(tmp_path), *extra])
        assert info.value.code == 2 and "exists; pass --overwrite" in capsys.readouterr().err
    argv = ["gliner2.5-decide", "--output-dir", str(tmp_path), "--overwrite", "--dry-run"]
    assert decision_export.main(argv) == 0
    assert capsys.readouterr().out.rstrip().endswith(str(tmp_path / "gliner2.5-decide"))


def test_registry_lists_the_decision_models():
    from coreai_models.decision.gliner2 import FAMILIES
    from coreai_models.model_registry import UTILITY_PRESETS

    rows = [u for u in UTILITY_PRESETS if u.export_script == "coreai.decision.export"]
    assert {row.short_name for row in rows} == set(FAMILIES)
    for row in rows:
        assert row.task == "decision"
        assert row.hf_id == FAMILIES[row.short_name].hf_model_id
        assert set(row.platforms) == {"macOS", "iOS"}


# --- Real checkpoint (local cache only) ---

# Recorded with the gliner2 package (2.2.0, CPU, float32) for fastino/GLiNER2.5-Decide at
# RECORDED_REVISION: token count, CRC-32 of the little-endian int32 ids, and each task's label
# logits.
RECORDED = [
    (
        "My subscription renewed on April 15 for ¥5,400 after the service was already down. "
        "Can I get that charge refunded?",
        {
            "intent": [
                "order_status",
                "refund_request",
                "cancel_subscription",
                "update_payment",
                "login_problem",
                "shipping_delay",
                "bug_report",
                "speak_to_human",
                "other",
            ]
        },
        68,
        3018562384,
        [[-4.8493, 3.5138, -3.8711, -4.2539, -5.7724, -5.4905, -5.1027, -3.5974, -4.1886]],
    ),
    (
        "Battery dies before lunch, but the keyboard and the screen are the best I have used on "
        "a laptop.",
        {
            "aspects": {
                "labels": ["battery", "keyboard", "screen", "camera", "price", "support"],
                "multi_label": True,
                "cls_threshold": 0.4,
            }
        },
        40,
        3673505116,
        [[1.6774, 4.9915, 4.0002, -7.0071, -6.8949, -5.6954]],
    ),
    (
        "Guest in room 1408 says the AC has been out since yesterday and they want to move "
        "tonight or leave. They also asked for the incidentals hold to be released.",
        {
            "intent": [
                "maintenance",
                "room_change",
                "checkout",
                "billing",
                "complaint",
                "amenity_request",
            ],
            "priority": ["low", "normal", "high", "urgent"],
            "needs_human": ["yes", "no"],
            "topics": {
                "labels": ["hvac", "billing", "housekeeping", "noise", "safety"],
                "multi_label": True,
                "cls_threshold": 0.4,
            },
        },
        102,
        3403719138,
        [
            [-2.6984, 0.5427, -1.8464, -3.8297, -3.0349, -3.0202],
            [-1.6097, -1.4882, -1.0346, -0.6457],
            [0.3757, -0.3147],
            [2.1432, -1.9354, -0.4642, -2.3596, -1.9099],
        ],
    ),
    (
        "The treaty was signed in Paris in 1992. It entered into force the following year, after "
        "the last signatory ratified it.",
        {"answer": {"labels": ["yes", "no"], "prompt": "Did the treaty enter into force in 1992?"}},
        45,
        2905188310,
        [[2.9081, -2.6777]],
    ),
    (
        "Please reset the card PIN. The new one never arrived and the old one is locked after "
        "three tries.",
        {
            "intent": {
                "labels": {
                    "card_pin_change": "The customer wants a new PIN or the current PIN replaced",
                    "card_lost": "The physical card is missing",
                    "balance_inquiry": "The customer wants the current balance",
                }
            }
        },
        81,
        218104518,
        [[1.4398, 0.6179, -2.5709]],
    ),
]


def test_real_checkpoint_matches_recorded_gliner2_outputs():
    """Encodings equal the gliner2 package's and float32 logits match within 1e-3."""
    from coreai_models.decision.gliner2 import load_tokenizer, marker_ids
    from coreai_models.models.macos.gliner2 import load_gliner2_classifier

    snapshot = cached_snapshot()
    tokenizer = load_tokenizer(snapshot)
    model = load_gliner2_classifier(snapshot)
    for text, spec, count, crc, logits in RECORDED:
        tasks = parse_tasks(spec)
        request = encode_request(_tokenize(tokenizer), marker_ids(tokenizer), text, tasks, 512)
        ids = request.input_ids
        assert (len(ids), zlib.crc32(struct.pack(f"<{len(ids)}i", *ids))) == (count, crc)
        with torch.no_grad():
            got = model(
                torch.tensor([ids], dtype=torch.int32),
                torch.ones(1, len(ids), dtype=torch.int32),
                torch.tensor([request.label_positions], dtype=torch.int32),
            )[0]
        want = torch.tensor([v for task in logits for v in task])
        torch.testing.assert_close(got, want, atol=1e-3, rtol=0)


# Measured max |dp| on the full-length rows: 1.5e-6 (float32), 8.0e-4 (float16; the Core AI float16
# GPU bundle gives 1.7e-3). 5e-3 is below the smallest decision margin in those requests (a
# multi-label probability 7.8e-3 from its threshold; half the smallest top-two gap is 8.9e-3), so
# a model within it selects the same labels.
@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, 1e-4), (torch.float16, 5e-3)])
def test_real_checkpoint_full_length_rows_match_recorded_gliner2_outputs(dtype, tolerance):
    """512-token rows: finite logits, the package's top and selected labels, and probabilities
    within ``tolerance`` of its float32 ones, with the encoder in ``dtype``."""
    from coreai_models.models.macos.gliner2 import load_gliner2_classifier

    snapshot = cached_snapshot()
    check_full_length(load_gliner2_classifier(snapshot, dtype), snapshot, tolerance)
