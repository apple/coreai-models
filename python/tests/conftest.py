# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Test fixtures shared by every test under ``python/tests/``.

The autouse ``_seed_rngs`` fixture seeds Python, NumPy and torch before each
test. Most layer tests build their weights and inputs with ``torch.randn``;
unseeded, each run draws new numbers, and a draw that lands outside a
tolerance (or, in a mixture-of-experts layer, on a router tie) fails at random.
Seeding per test makes a test's numbers independent of which xdist worker
runs it and of the tests that ran before it on that worker. It covers what a
test and its function-scoped fixtures draw; module-, class- and session-scoped
fixtures are set up before this fixture runs, so any of them that draw random
numbers must seed themselves.

The seed is 0 unless the ``COREAI_TEST_SEED`` environment variable sets
another integer, for example to check how close a test runs to its tolerance:
``COREAI_TEST_SEED=7 uv run --frozen pytest ...``. The run's header shows it.
The suite passes at seed 0; other seeds can draw numbers that some layer tests'
tolerances do not cover. A retry from ``flaky`` reseeds and draws the same
numbers, so it does not hide such a failure.
"""

import os
import random

import numpy as np
import pytest
import torch

_SEED_VARIABLE = "COREAI_TEST_SEED"


def _seed() -> int:
    value = os.environ.get(_SEED_VARIABLE, "0")
    try:
        seed = int(value)
    except ValueError:
        seed = -1
    if not 0 <= seed < 2**32:  # NumPy's range
        msg = f"{_SEED_VARIABLE} must be an integer from 0 to 2**32 - 1, not {value!r}"
        raise pytest.UsageError(msg)
    return seed


_SEED = _seed()


def pytest_report_header() -> str:
    """Name the seed, so a failure can be reproduced with the same numbers."""
    return f"random seed: {_SEED} (set {_SEED_VARIABLE} to change it)"


@pytest.fixture(autouse=True)
def _seed_rngs() -> None:
    """Seed every random number generator the tests draw from."""
    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.manual_seed(_SEED)
