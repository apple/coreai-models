# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Test host for ``kind: "decision"`` bundles: builds a request with the bundle's metadata,
runs it on the Core AI runtime, and returns each task's probabilities and selected labels."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coreai_models.decision.contract import BUNDLE_KIND, OUTPUT_NAME, validate_block
from coreai_models.decision.gliner2 import (
    EncodedRequest,
    Task,
    check_text_rules,
    decide,
    encode_request,
    load_tokenizer,
    probabilities,
)


@dataclass(frozen=True)
class TaskResult:
    """A task's selected labels and the probability of each of its labels."""

    task: str
    selected: list[str]
    probabilities: dict[str, float]


@dataclass(frozen=True)
class DecisionResult:
    """One request's task results, in task order, and the trailing text words left out to fit
    the longest function."""

    tasks: list[TaskResult]
    dropped_words: int = 0


class DecisionBundle:
    """A bundle directory, used through its metadata alone.

    Use as an async context manager; ``classify`` runs one request. ``compute_unit``
    (``"gpu"``, ``"neural_engine"`` or ``"cpu"``) is the preferred compute unit; the default is
    the bundle's first ``compute_units`` entry.
    """

    def __init__(self, path: str | Path, compute_unit: str | None = None) -> None:
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        if self.metadata.get("kind") != BUNDLE_KIND:
            raise ValueError(f"{self.path} is a {self.metadata.get('kind')!r} bundle")
        self.block = self.metadata.get("decision")
        if not isinstance(self.block, dict):
            raise ValueError(f"{self.path} has no decision block in metadata.json")
        validate_block(self.block, self.metadata.get("assets") or {})
        check_text_rules(self.block["text"])
        self.tokenizer = load_tokenizer(self.path / "tokenizer")
        self.markers = {role: m["id"] for role, m in self.block["markers"].items()}
        self.functions = sorted(self.block["functions"], key=lambda f: f["length"])
        self.compute_unit = compute_unit or self.block["compute_units"][0]
        self._model: Any = None
        self._context: Any = None
        self._loaded: dict[str, Any] = {}

    def tokenize(self, piece: str) -> list[int]:
        return self.tokenizer(piece, add_special_tokens=False)["input_ids"]

    def encode(self, text: str, tasks: Sequence[Task]) -> EncodedRequest:
        return encode_request(
            self.tokenize, self.markers, text, tasks, max_tokens=self.functions[-1]["length"]
        )

    def function_for(self, request: EncodedRequest) -> dict[str, Any]:
        """The shortest function that holds the row and the labels (C3).

        Raises:
            ValueError: if no function has enough label slots.
        """
        for entry in self.functions:
            if entry["length"] >= len(request.input_ids) and entry["labels"] >= len(
                request.label_positions
            ):
                return entry
        raise ValueError(f"{len(request.label_positions)} labels exceed every function's slots")

    def inputs(self, request: EncodedRequest, entry: Mapping[str, Any]) -> dict[str, Any]:
        """``input_ids``, ``attention_mask`` and ``label_positions`` for ``entry`` (C3)."""
        import torch

        length, slots = entry["length"], entry["labels"]
        pad = self.block["text"]["pad_token_id"]
        n, k = len(request.input_ids), len(request.label_positions)
        ids = torch.full((1, length), pad, dtype=torch.int32)
        ids[0, :n] = torch.tensor(request.input_ids, dtype=torch.int32)
        mask = torch.zeros(1, length, dtype=torch.int32)
        mask[0, :n] = 1
        positions = torch.zeros(1, slots, dtype=torch.int32)
        positions[0, :k] = torch.tensor(request.label_positions, dtype=torch.int32)
        return {"input_ids": ids, "attention_mask": mask, "label_positions": positions}

    async def __aenter__(self) -> DecisionBundle:
        import coreai.runtime as rt
        from coreai.authoring import AIModelAsset

        if self.compute_unit == "cpu":
            options = rt.SpecializationOptions.cpu_only()
        else:
            kind = {
                "gpu": rt.ComputeUnitKind.gpu,
                "neural_engine": rt.ComputeUnitKind.neural_engine,
            }
            options = rt.SpecializationOptions.from_preferred_compute_unit_kind(
                kind[self.compute_unit]()
            )
        asset = AIModelAsset.load(self.path / self.metadata["assets"]["model"])
        self._context = asset.executable(options)
        self._model = await self._context.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._loaded.clear()
        await self._context.__aexit__(*exc)

    async def logits(self, request: EncodedRequest) -> list[float]:
        """The label logits of an encoded request, in request order."""
        import coreai.runtime as rt

        entry = self.function_for(request)
        name = entry["function"]
        if name not in self._loaded:
            self._loaded[name] = self._model.load_function(name)
        inputs = self.inputs(request, entry)
        outputs = await self._loaded[name](
            {key: rt.NDArray(data=value.contiguous()) for key, value in inputs.items()}
        )
        values = outputs[OUTPUT_NAME].numpy().reshape(-1)
        return [float(v) for v in values[: len(request.label_positions)]]

    async def classify(self, text: str, tasks: Sequence[Task]) -> DecisionResult:
        """Run one request (C3, C4)."""
        request = self.encode(text, tasks)
        probs = probabilities(await self.logits(request), tasks, self.block["activation"])
        threshold = self.block["default_threshold"]
        results = [
            TaskResult(
                task.name, decide(task, p, threshold), dict(zip(task.labels, p, strict=True))
            )
            for task, p in zip(tasks, probs, strict=True)
        ]
        return DecisionResult(results, request.dropped_words)


def as_json(result: DecisionResult) -> dict[str, Any]:
    """``result`` as a JSON-serializable dict."""
    return {
        "dropped_words": result.dropped_words,
        "tasks": {
            r.task: {"selected": r.selected, "probabilities": r.probabilities} for r in result.tasks
        },
    }


def parse_tasks(spec: str | Mapping[str, Any]) -> list[Task]:
    """Tasks from the ``classify_text`` form, as JSON text or a mapping."""
    tasks = json.loads(spec) if isinstance(spec, str) else spec
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("tasks must be a non-empty JSON object of task name -> labels")
    return [Task.from_spec(name, value) for name, value in tasks.items()]
