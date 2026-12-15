# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Regression tests for per-test seeding and directory-scoped retries."""

import os
import random

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("_repeat", range(2))
def test_rngs_start_at_configured_seed(_repeat):
    seed = int(os.environ.get("COREAI_TEST_SEED", "0"))
    assert random.random() == random.Random(seed).random()
    assert np.random.random() == np.random.RandomState(seed).random()
    assert (
        torch.rand(1).item() == torch.rand(1, generator=torch.Generator().manual_seed(seed)).item()
    )


def test_retry_defaults_stay_in_their_own_directories(request):
    # A full run collects this alongside all four layer and primitive conftests.
    assert request.node.get_closest_marker("flaky") is None
