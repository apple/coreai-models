# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""GLiNER2 decision-model exporter and request encoding (``format: "gliner2"``).

The bundle holds ``model.aimodel`` with one batch-1 function per token length
(``len128``, ``len256``, ``len512``), all sharing one copy of the weights, and the checkpoint's
tokenizer. The macOS program runs on the GPU (``models/macos/gliner2.py``); the iOS program is
the float16 channels-first rewrite for the Neural Engine (``models/ios/gliner2.py``) with the same
inputs and outputs. ``encode_request`` writes a request the way the ``gliner2`` package does for
``classify_text``; ``probabilities`` and ``decide`` turn the logits into per-label probabilities
and selections.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from coreai_models.decision.contract import (
    INPUT_NAMES,
    MODEL_COMPONENT,
    OUTPUT_NAME,
    PLATFORMS,
    function_name,
    io_specs,
)

MARKERS = {
    "prompt": "[P]",
    "label": "[L]",
    "description": "[DESCRIPTION]",
    "sep_struct": "[SEP_STRUCT]",
    "sep_text": "[SEP_TEXT]",
}

# ICU syntax; ``python_word_pattern`` expands ``\p{M}`` for Python's ``re``.
WORD_PATTERN = (
    r"(?:https?://[^\s]+|www\.[^\s]+)"
    r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
    r"|@[a-z0-9_]+"
    r"|[\w\p{M}\u200c\u200d]+(?:[-_][\w\p{M}\u200c\u200d]+)*"
    r"|\S"
)

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


@dataclass(frozen=True)
class GLiNER2Family:
    """An exportable GLiNER2 decision checkpoint and its function plan."""

    key: str
    hf_model_id: str
    # platform -> allowed compute precisions, default first
    precisions: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: {"macOS": ("float16", "float32"), "iOS": ("float16",)}
    )
    length_buckets: tuple[int, ...] = (128, 256, 512)
    max_labels: int = 64
    default_threshold: float = 0.5


def resolve_compute_precision(
    family: GLiNER2Family, requested: str | None = None, platform: str = "macOS"
) -> str:
    """``requested``, or the family's default precision on ``platform`` when it is None.

    Raises:
        ValueError: if the family has no ``platform`` export or ``requested`` is not one of its
            precisions there.
    """
    allowed = family.precisions.get(platform)
    if platform not in PLATFORMS or not allowed:
        raise ValueError(f"{family.key} has no {platform} export")
    precision = requested or allowed[0]
    if precision not in allowed:
        raise ValueError(
            f"{family.key} on {platform} computes in {' or '.join(allowed)}, not {precision}"
        )
    return precision


def compute_units(platform: str) -> list[str]:
    """The ``compute_units`` of a ``platform`` bundle: the Neural Engine on iOS, else the GPU."""
    return ["neural_engine"] if platform == "iOS" else ["gpu"]


GLINER2_5_DECIDE = GLiNER2Family(key="gliner2.5-decide", hf_model_id="fastino/GLiNER2.5-Decide")
FAMILIES = {family.key: family for family in (GLINER2_5_DECIDE,)}


# --- requests ---


@dataclass(frozen=True)
class Task:
    """One decision: a name, its labels and how they are scored.

    ``prompt`` is an optional question; ``descriptions`` maps labels to a description, kept in
    the caller's order. ``threshold`` (multi-label only) defaults to the bundle's.
    """

    name: str
    labels: tuple[str, ...]
    multi_label: bool = False
    prompt: str | None = None
    descriptions: Mapping[str, str] = field(default_factory=dict)
    threshold: float | None = None

    def __post_init__(self) -> None:
        if len(self.labels) < 1:
            raise ValueError(f"task {self.name!r} has no labels")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"task {self.name!r} repeats a label")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError(f"task {self.name!r} threshold {self.threshold} is not in [0, 1]")

    @classmethod
    def from_spec(cls, name: str, spec: Any) -> Task:
        """Build from the ``gliner2`` ``classify_text`` form: a label list, a label ->
        description dict, or a dict with ``labels`` and optional ``multi_label``,
        ``cls_threshold`` and ``prompt``.

        Raises:
            ValueError: if the labels are not a list of strings or a string -> string mapping,
                or an option is unsupported.
        """
        options: dict[str, Any] = {}
        if isinstance(spec, Mapping) and "labels" in spec:
            options = {k: v for k, v in spec.items() if k != "labels"}
            spec = spec["labels"]
        unknown = set(options) - {"multi_label", "cls_threshold", "prompt"}
        if unknown:
            raise ValueError(f"task {name!r} has unsupported options {sorted(unknown)}")
        if isinstance(spec, Mapping):
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in spec.items()):
                raise ValueError(f"task {name!r} label descriptions must map strings to strings")
            descriptions = dict(spec)
        elif isinstance(spec, (list, tuple)) and all(isinstance(label, str) for label in spec):
            descriptions = {}
        else:
            raise ValueError(
                f"task {name!r} labels must be a list of strings or a label -> description "
                f"mapping, got {spec!r}"
            )
        return cls(
            name=name,
            labels=tuple(spec),
            multi_label=bool(options.get("multi_label", False)),
            prompt=options.get("prompt"),
            descriptions=descriptions,
            threshold=options.get("cls_threshold"),
        )

    def pieces(self) -> list[str]:
        """The task's pieces (C5)."""
        prompt = f"{self.name}: {self.prompt}" if self.prompt else self.name
        for label, description in self.descriptions.items():
            if label in self.labels:
                prompt += f" {MARKERS['description']} {label}: {description}"
        pieces = ["(", MARKERS["prompt"], prompt, "("]
        for label in self.labels:
            pieces += [MARKERS["label"], label]
        return pieces + [")", ")"]


# The ``text`` rules ``encode_request`` implements (C5).
TEXT_RULES = {"append_period": True, "lowercase_words": True, "word_pattern": WORD_PATTERN}


def check_text_rules(text: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless a bundle's ``text`` block asks for the rules
    ``encode_request`` implements."""
    differ = {k: text.get(k) for k, want in TEXT_RULES.items() if text.get(k) != want}
    if differ:
        raise ValueError(f"unsupported text rules {differ}; this host implements {TEXT_RULES}")


@cache
def python_word_pattern() -> re.Pattern[str]:
    """``WORD_PATTERN`` for Python's ``re``, with ``\\p{M}`` spelled out."""
    marks = "".join(
        chr(c) for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)).startswith("M")
    )
    return re.compile(WORD_PATTERN.replace(r"\p{M}", marks), re.IGNORECASE)


def appends_period(text: str) -> bool:
    """Whether C5 appends a ``.`` to ``text``: it does not end in ``.``, ``!`` or ``?``."""
    return not text.endswith((".", "!", "?"))


def text_words(text: str) -> list[str]:
    """The text's words (C5): a ``.`` appended unless it ends a sentence, split, lowercased."""
    if appends_period(text):
        text += "."
    return [m.group().lower() for m in python_word_pattern().finditer(text)]


@cache
def marker_pattern() -> re.Pattern[str]:
    """Splits text at marker text, keeping the markers."""
    return re.compile("(" + "|".join(re.escape(m) for m in MARKERS.values()) + ")")


@dataclass(frozen=True)
class EncodedRequest:
    """A request as tokens: the row, each label's marker position, and labels per task."""

    input_ids: list[int]
    label_positions: list[int]
    label_counts: list[int]
    dropped_words: int = 0


def encode_request(
    tokenize: Callable[[str], list[int]],
    marker_ids: Mapping[str, int],
    text: str,
    tasks: Sequence[Task],
    max_tokens: int | None = None,
) -> EncodedRequest:
    """Write ``tasks`` and ``text`` as one token row (C5).

    ``tokenize`` maps text to its ids without special tokens; marker text inside a piece is
    replaced by the marker's id first, so ``tokenize`` never sees it. Trailing words are dropped to
    fit ``max_tokens``; ``dropped_words`` counts the caller's words, not an appended ``.``.

    Raises:
        ValueError: if there are no tasks, or the tasks alone do not fit ``max_tokens``.
    """
    if not tasks:
        raise ValueError("a request needs at least one task")
    by_text = {MARKERS[role]: marker_ids[role] for role in MARKERS}

    def piece_ids(piece: str) -> list[int]:
        out: list[int] = []
        for part in marker_pattern().split(piece):
            if part in by_text:
                out.append(by_text[part])
            elif part:
                out.extend(tokenize(part))
        return out

    ids: list[int] = []
    positions: list[int] = []
    for index, task in enumerate(tasks):
        if index:
            ids.append(marker_ids["sep_struct"])
        pieces = task.pieces()
        for p, piece in enumerate(pieces):
            if 4 <= p < len(pieces) - 2 and p % 2 == 0:
                positions.append(len(ids))
            ids.extend(piece_ids(piece))
    ids.append(marker_ids["sep_text"])
    if max_tokens is not None and len(ids) > max_tokens:
        raise ValueError(f"the tasks take {len(ids)} tokens; the bundle holds {max_tokens}")
    words = text_words(text)
    # The appended ``.`` is the last word; leaving it out drops none of the caller's text.
    added = int(appends_period(text) and words[-1] == ".")
    dropped = 0
    for w, word in enumerate(words):
        word_ids = piece_ids(word)
        if max_tokens is not None and len(ids) + len(word_ids) > max_tokens:
            dropped = len(words) - w - added
            break
        ids.extend(word_ids)
    return EncodedRequest(ids, positions, [len(t.labels) for t in tasks], dropped)


def probabilities(
    logits: Sequence[float], tasks: Sequence[Task], activation: Mapping[str, str]
) -> list[list[float]]:
    """Per-task label probabilities from the request's label logits (C4)."""

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))

    out, start = [], 0
    for task in tasks:
        values = [float(v) for v in logits[start : start + len(task.labels)]]
        start += len(task.labels)
        kind = activation["multi_label" if task.multi_label else "single_label"]
        if kind == "softmax":
            top = max(values)
            exps = [math.exp(v - top) for v in values]
            out.append([e / sum(exps) for e in exps])
        else:
            out.append([sigmoid(v) for v in values])
    return out


def decide(task: Task, probs: Sequence[float], default_threshold: float) -> list[str]:
    """The task's selected labels (C4)."""
    best = max(range(len(probs)), key=probs.__getitem__)
    if not task.multi_label:
        return [task.labels[best]]
    threshold = default_threshold if task.threshold is None else task.threshold
    chosen = [label for label, p in zip(task.labels, probs, strict=True) if p >= threshold]
    return chosen or [task.labels[best]]


# --- export ---


def marker_ids(tokenizer: Any) -> dict[str, int]:
    """The marker token ids of ``tokenizer``; each marker must be a single token.

    Raises:
        ValueError: if a marker is not a single token of the vocabulary.
    """
    ids = {}
    for role, text in MARKERS.items():
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(encoded) != 1 or encoded[0] == tokenizer.unk_token_id:
            raise ValueError(f"marker {text!r} is not a single token: {encoded}")
        ids[role] = encoded[0]
    return ids


def decision_block(
    family: GLiNER2Family,
    markers: Mapping[str, int],
    pad_token_id: int,
    compute_precision: str,
    platform: str = "macOS",
) -> dict[str, Any]:
    """The ``decision`` block of ``metadata.json`` (C2).

    Raises:
        ValueError: if ``compute_precision`` is not one of the family's on ``platform``.
    """
    resolve_compute_precision(family, compute_precision, platform)
    inputs, outputs = io_specs()
    return {
        "format": "gliner2",
        "compute_precision": compute_precision,
        "compute_units": compute_units(platform),
        "inputs": inputs,
        "outputs": outputs,
        "functions": [
            {"function": function_name(length), "length": length, "labels": family.max_labels}
            for length in sorted(family.length_buckets)
        ],
        "text": {
            "embedded_tokenizer": True,
            "pad_token_id": pad_token_id,
            **TEXT_RULES,
        },
        "markers": {role: {"text": MARKERS[role], "id": markers[role]} for role in MARKERS},
        "activation": {"single_label": "softmax", "multi_label": "sigmoid"},
        "default_threshold": family.default_threshold,
    }


def save_tokenizer(snapshot: Path, dest: Path) -> None:
    """Copy the snapshot's tokenizer files to ``dest``.

    Raises:
        FileNotFoundError: if the snapshot lacks ``tokenizer.json``.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        source = snapshot / name
        if source.exists():
            shutil.copyfile(source, dest / name)
        elif name == "tokenizer.json":
            raise FileNotFoundError(f"{snapshot} has no tokenizer.json")


def load_tokenizer(path: Path) -> Any:
    """The fast tokenizer in ``path``."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def export_program(
    snapshot: Path,
    out: Path,
    family: GLiNER2Family,
    block: dict[str, Any],
    include_debug_info: bool,
) -> None:
    """Convert the classifier at the block's precision and save ``out/model.aimodel``.

    A ``neural_engine`` block gets the Neural Engine model, converted with Core AI's Neural Engine
    lowerings; any other block the macOS model.
    """
    import torch

    from coreai_models.converter import add_function, convert_ane_functions, make_converter
    from coreai_models.export import metadata as export_metadata

    dtype = {"float16": torch.float16, "float32": torch.float32}[block["compute_precision"]]

    def args(entry: Mapping[str, int]) -> tuple[Any, ...]:
        length, slots = entry["length"], entry["labels"]
        return (
            torch.zeros(1, length, dtype=torch.int32),
            torch.ones(1, length, dtype=torch.int32),
            torch.zeros(1, slots, dtype=torch.int32),
        )

    if "neural_engine" in block["compute_units"]:
        from coreai_models.models.ios.gliner2 import load_gliner2_classifier_for_neural_engine

        model = load_gliner2_classifier_for_neural_engine(snapshot, dtype=dtype)
        program = convert_ane_functions(
            [
                (entry["function"], model, args(entry), INPUT_NAMES, (OUTPUT_NAME,))
                for entry in block["functions"]
            ],
            include_debug_info=include_debug_info,
        )
    else:
        from coreai_models.models.macos.gliner2 import load_gliner2_classifier

        model = load_gliner2_classifier(snapshot, dtype=dtype)
        converter = make_converter(include_debug_info)
        for entry in block["functions"]:
            add_function(
                converter, entry["function"], model, args(entry), INPUT_NAMES, [OUTPUT_NAME]
            )
        program = converter.to_coreai()
    program.save_asset(
        out / f"{MODEL_COMPONENT}.aimodel",
        export_metadata.build_aimodel_metadata(family.hf_model_id, component=MODEL_COMPONENT),
    )


def read_pad_token_id(snapshot: Path, tokenizer: Any) -> int:
    """The tokenizer's ``pad_token_id`` (DeBERTa's ``[PAD]``), checked against the encoder config.

    Raises:
        ValueError: if the tokenizer has no pad token, or the snapshot's
            ``encoder_config.pad_token_id`` is missing or differs from it.
    """
    pad = tokenizer.pad_token_id
    if pad is None:
        raise ValueError(f"the tokenizer of {snapshot} has no pad token")
    config = json.loads((snapshot / "config.json").read_text())
    expected = (config.get("encoder_config") or {}).get("pad_token_id")
    if expected != pad:
        raise ValueError(
            f"the tokenizer pads with {pad}, but encoder_config.pad_token_id of {snapshot} is "
            f"{expected!r}"
        )
    return pad
