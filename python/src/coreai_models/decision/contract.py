# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The ``kind: "decision"`` bundle: what ``metadata.json`` holds and how a host uses it.

A bundle directory holds ``metadata.json``, the ``model.aimodel`` asset and the tokenizer in
``tokenizer/``. A request is one text and one or more tasks; a task has a name, two or more
labels and is single-label or multi-label. The host writes the tasks and the text into one token
row, runs one function, and reads one logit per label.

C1. Top-level keys: ``metadata_version``, ``kind`` (``"decision"``), ``name``, ``assets``
    (asset name -> file), ``decision`` (below), ``source``, ``compression``,
    ``compilation``.

C2. ``decision`` keys:
    - ``format``: how a request becomes tokens. ``"gliner2"`` is the only format (C5).
    - ``compute_precision``, ``compute_units``: ``["gpu"]`` for a macOS bundle,
      ``["neural_engine"]`` for an iOS bundle (float16 only). Both take the same inputs and give
      the same outputs.
    - ``inputs``, ``outputs``: name -> ``"dtype[shape]"``, always int32 or float32. ``L`` is the
      token length and ``K`` the label slots of a function.
    - ``functions``: ``[{function, length, labels}]``; every function has batch 1.
    - ``text``: tokenizer and text rules (C5).
    - ``markers``: marker token text and id by role (C5).
    - ``activation``: ``{single_label, multi_label}``, ``"softmax"`` or ``"sigmoid"``.
    - ``default_threshold``: the probability a multi-label label needs to be selected.

C3. Calling: the host picks the function with the smallest ``length`` that holds the token row
    and ``labels`` slots for every label of the request. ``input_ids`` is the row padded with
    ``text.pad_token_id``, ``attention_mask`` is 1 on the row and 0 on the padding, and
    ``label_positions`` holds the row position of each label's marker in request order, padded
    with 0. ``logits[0, i]`` is the logit of label ``i``; the padded slots are ignored.

C4. Probabilities: a single-label task applies ``activation.single_label`` across its labels'
    logits; a multi-label task applies ``activation.multi_label`` to each. A single-label task
    selects its most probable label. A multi-label task selects every label at or above its
    threshold (``default_threshold`` unless the caller sets one), or its most probable label when
    none is.

C5. ``format: "gliner2"``. Pieces are tokenized one at a time without special tokens, and their
    ids are concatenated. Marker text inside a piece (a label description inside a prompt) is
    not tokenized: the piece is split at it and the marker takes its ``markers.<role>.id``.
    - A task is the pieces ``(``, ``markers.prompt``, its prompt, ``(``, then
      ``markers.label`` and the label for each label, then ``)``, ``)``. The prompt is the task
      name, or ``"<name>: <question>"`` when the caller asks a question; each label description
      appends ``" <markers.description> <label>: <description>"``, in the caller's order.
    - Tasks are separated by ``markers.sep_struct``, and ``markers.sep_text`` follows the last.
    - The text: when ``text.append_period`` and it does not end in ``.``, ``!`` or ``?``, a
      ``.`` is appended. It is split into words with ``text.word_pattern`` (an ICU regular
      expression, case-insensitive), each word lowercased when ``text.lowercase_words``, and the
      words follow ``markers.sep_text`` as pieces.
    - A row longer than the longest function drops trailing words.

C6. A reader refuses a bundle with a ``kind``, ``format`` or activation it does not know.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from coreai_models._constants import METADATA_VERSION

BUNDLE_KIND = "decision"
MODEL_COMPONENT = "model"
INPUT_NAMES = ("input_ids", "attention_mask", "label_positions")
OUTPUT_NAME = "logits"
FORMATS = ("gliner2",)
ACTIVATIONS = ("softmax", "sigmoid")
PLATFORMS = ("macOS", "iOS")
COMPUTE_UNITS = ("gpu", "neural_engine")
SUPPORTED_COMPUTE_PRECISIONS = ("float16", "float32")
MARKER_ROLES = ("prompt", "label", "description", "sep_struct", "sep_text")
# The ``text`` keys C3 and C5 name, with their types.
TEXT_KEYS = {
    "pad_token_id": int,
    "append_period": bool,
    "lowercase_words": bool,
    "word_pattern": str,
}

_BLOCK_KEYS = (
    "format",
    "compute_precision",
    "compute_units",
    "inputs",
    "outputs",
    "functions",
    "text",
    "markers",
    "activation",
    "default_threshold",
)


def io_specs() -> tuple[dict[str, str], dict[str, str]]:
    """The ``inputs`` and ``outputs`` of every function (C2)."""
    inputs = {
        "input_ids": "int32[1,L]",
        "attention_mask": "int32[1,L]",
        "label_positions": "int32[1,K]",
    }
    return inputs, {OUTPUT_NAME: "float32[1,K]"}


def function_name(length: int) -> str:
    return f"len{length}"


def _is_int(value: Any) -> bool:
    """An int that is not a bool (JSON ``true`` / ``false`` load as bool, a subclass of int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_block(block: dict[str, Any], assets: dict[str, str]) -> None:
    """Raise ``ValueError`` if ``block`` breaks C2 or ``assets`` lacks the model; malformed values
    of any type are reported the same way."""
    problems = [f"missing {key!r}" for key in _BLOCK_KEYS if key not in block]
    if MODEL_COMPONENT not in assets:
        problems.append(f"assets has no {MODEL_COMPONENT!r}")
    if block.get("format") not in FORMATS:
        problems.append(f"unknown format {block.get('format')!r}")
    if block.get("compute_precision") not in SUPPORTED_COMPUTE_PRECISIONS:
        problems.append(
            f"compute_precision {block.get('compute_precision')!r} not in "
            f"{SUPPORTED_COMPUTE_PRECISIONS}"
        )
    activation = block.get("activation", {})
    if not isinstance(activation, dict):
        problems.append(f"activation must be an object, got {activation!r}")
        activation = {}
    for key in ("single_label", "multi_label"):
        if activation.get(key) not in ACTIVATIONS:
            problems.append(f"activation.{key} {activation.get(key)!r} not in {ACTIVATIONS}")
    units = block.get("compute_units")
    if not (isinstance(units, list) and units and all(u in COMPUTE_UNITS for u in units)):
        problems.append(f"compute_units {units!r} must be a non-empty list from {COMPUTE_UNITS}")
    elif "neural_engine" in units and block.get("compute_precision") != "float16":
        problems.append(
            f"a neural_engine bundle computes in float16, not {block.get('compute_precision')!r}"
        )
    functions = block.get("functions") or []
    if not functions:
        problems.append("functions must be a non-empty array")
    if not isinstance(functions, list):
        problems.append(f"functions must be an array, got {functions!r}")
        functions = []
    entries = [f for f in functions if isinstance(f, dict)]
    if len(entries) != len(functions):
        problems.append(f"every function entry must be an object, got {functions!r}")
    names = [f.get("function") for f in entries]
    if len(set(map(repr, names))) != len(names):
        problems.append(f"duplicate function names {names}")
    for entry in entries:
        if not (_is_int(entry.get("length")) and _is_int(entry.get("labels"))):
            problems.append(f"function {entry} needs integer length and labels")
        elif not 0 < entry["labels"] <= entry["length"]:
            problems.append(f"function {entry} needs 0 < labels <= length")
    markers = block.get("markers", {})
    if not isinstance(markers, dict):
        problems.append(f"markers must be an object, got {markers!r}")
        markers = {}
    missing = [role for role in MARKER_ROLES if role not in markers]
    if missing:
        problems.append(f"markers lacks {missing}")
    for role, marker in markers.items():
        if not (
            isinstance(marker, dict)
            and isinstance(marker.get("text"), str)
            and _is_int(marker.get("id"))
        ):
            problems.append(f"marker {role!r} must be {{text: str, id: int}}, got {marker!r}")
    text = block.get("text", {})
    if not isinstance(text, dict):
        problems.append(f"text must be an object, got {text!r}")
        text = {}
    for key, kind in TEXT_KEYS.items():
        value = text.get(key)
        if not (_is_int(value) if kind is int else isinstance(value, kind)):
            problems.append(f"text.{key} must be {kind.__name__}, got {value!r}")
    threshold = block.get("default_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        problems.append(f"default_threshold {threshold!r} is not a number")
    elif not 0 <= threshold <= 1:
        problems.append(f"default_threshold {threshold!r} is not in [0, 1]")
    if problems:
        raise ValueError(f"decision block breaks the contract: {problems}")


def build_bundle_metadata(
    block: dict[str, Any],
    *,
    name: str,
    hf_model_id: str,
    hf_revision: str | None,
) -> dict[str, Any]:
    """Wrap a ``decision`` block in the ``metadata.json`` envelope (C1)."""
    return {
        "metadata_version": METADATA_VERSION,
        "kind": BUNDLE_KIND,
        "name": name,
        "assets": {MODEL_COMPONENT: f"{MODEL_COMPONENT}.aimodel"},
        "decision": block,
        "source": {
            "model_definition": "torch",
            "hf_model_id": hf_model_id,
            "hf_revision": hf_revision,
        },
        "compression": None,
        "compilation": {"date": datetime.now().astimezone().isoformat(), "targets": []},
    }
