# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Unit tests for graph_identity.py.

Run from this directory: ``python3 -m pytest test_graph_identity.py -q``.
They need torch only: the spec modules are plain ``torch.nn`` layers.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest
import torch

from graph_identity import compare, snapshot

_LINEAR_SPEC = """
import torch

def cases():
    return [{{
        "name": "linear",
        "build": lambda: torch.nn.Linear(4, 4).to({dtype}),
        "inputs": lambda: (torch.randn(1, 4, dtype={dtype}),),
    }}]
"""

# Linear can't run in float8, so the float8 weight is a buffer the forward upcasts.
_FLOAT8_SPEC = """
import torch

class Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.randn(4).to(torch.float8_e4m3fn))

    def forward(self, x):
        return x * self.scale.float()

def cases():
    return [{"name": "scale", "build": Scale, "inputs": lambda: (torch.randn(4),)}]
"""


@pytest.fixture(autouse=True)
def _restore_import_state(monkeypatch):
    # snapshot() prepends to sys.path and sets PYTHONPATH for extras() subprocesses.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))


def _snapshot(tmp_path, spec_text: str, out: str) -> dict:
    spec = tmp_path / f"spec_{out}.py"
    spec.write_text(spec_text)
    assert snapshot(spec, tmp_path, tmp_path / out) == 0
    return json.loads((tmp_path / out / "record.json").read_text())


def _raw_bytes_hash(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def test_snapshot_bfloat16_state_dict(tmp_path):
    spec = _LINEAR_SPEC.format(dtype="torch.bfloat16")
    record = _snapshot(tmp_path, spec, "a")
    torch.manual_seed(0)
    weight = torch.nn.Linear(4, 4).to(torch.bfloat16).weight
    assert record["cases"]["linear"]["state_dict"]["weight"] == [
        [4, 4],
        "torch.bfloat16",
        _raw_bytes_hash(weight),
    ]
    _snapshot(tmp_path, spec, "b")
    assert compare(tmp_path / "a", tmp_path / "b") == 0


def test_snapshot_float8_state_dict(tmp_path):
    record = _snapshot(tmp_path, _FLOAT8_SPEC, "a")
    shape, dtype, digest = record["cases"]["scale"]["state_dict"]["scale"]
    assert (shape, dtype, len(digest)) == ([4], "torch.float8_e4m3fn", 64)


def test_snapshot_float32_hash_is_unchanged(tmp_path):
    # Dtypes numpy supports keep the hash of their numpy bytes, so existing snapshots still compare.
    record = _snapshot(tmp_path, _LINEAR_SPEC.format(dtype="torch.float32"), "a")
    torch.manual_seed(0)
    weight = torch.nn.Linear(4, 4).weight.detach()
    expected = hashlib.sha256(weight.contiguous().numpy().tobytes()).hexdigest()
    assert record["cases"]["linear"]["state_dict"]["weight"][2] == expected
