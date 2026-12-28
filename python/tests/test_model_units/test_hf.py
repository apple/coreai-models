# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the RoPE config helpers in coreai_models._hf."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from transformers import Qwen3Config

from coreai_models._hf import is_default_rope_scaling, resolve_rope_type

_DEFAULT = {"rope_type": "default", "rope_theta": 10000.0}


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (None, "default"),
        ({"rope_theta": 10000.0}, "default"),
        ({"type": "linear"}, "linear"),
        ({"type": "su", "rope_type": "longrope"}, "longrope"),
    ],
)
def test_resolve_rope_type(params: dict[str, Any] | None, expected: str) -> None:
    assert resolve_rope_type(params) == expected


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"rope_scaling": None, "rope_parameters": None},
        {"rope_scaling": _DEFAULT},
        {"rope_scaling": {"type": "default"}},
        {"rope_scaling": None, "rope_parameters": _DEFAULT},
        {"rope_parameters": {"rope_theta": 10000.0}},
        {
            "rope_parameters": {
                **_DEFAULT,
                "full_attention": _DEFAULT,
                "sliding_attention": _DEFAULT,
            }
        },
    ],
)
def test_unscaled_rope_is_default(fields: dict[str, Any]) -> None:
    assert is_default_rope_scaling(SimpleNamespace(**fields))


@pytest.mark.parametrize("key", ["rope_type", "type"])
def test_rope_scaling_is_not_default(key: str) -> None:
    """Scaling counts under either key, in every place a config can keep it."""
    yarn = {key: "yarn", "factor": 4.0}
    per_layer_type = {**_DEFAULT, "full_attention": yarn, "sliding_attention": _DEFAULT}
    assert not is_default_rope_scaling(SimpleNamespace(rope_scaling=yarn))
    assert not is_default_rope_scaling(SimpleNamespace(rope_scaling=None, rope_parameters=yarn))
    assert not is_default_rope_scaling(
        SimpleNamespace(rope_scaling=None, rope_parameters=per_layer_type)
    )


@pytest.mark.parametrize(
    ("full_attention", "sliding_attention"),
    [
        pytest.param({**_DEFAULT, "rope_type": "linear", "factor": 4.0}, _DEFAULT, id="scaling"),
        pytest.param({**_DEFAULT, "rope_theta": 1e6}, _DEFAULT, id="theta"),
        # Both agree, but the model is built with the flat theta that Transformers adds.
        pytest.param(
            {**_DEFAULT, "rope_theta": 1e6}, {**_DEFAULT, "rope_theta": 1e6}, id="both_thetas"
        ),
    ],
)
def test_layer_type_entries_that_differ_are_refused(
    full_attention: dict[str, Any], sliding_attention: dict[str, Any]
) -> None:
    config = Qwen3Config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": dict(full_attention),
            "sliding_attention": dict(sliding_attention),
        },
    )
    assert not is_default_rope_scaling(config)
