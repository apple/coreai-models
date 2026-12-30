# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Shared hooks for the conftests that opt into runtime retries."""

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Only conftests in the item's directory and its parents receive this hook."""
    if item.get_closest_marker("flaky") is None:
        item.add_marker(pytest.mark.flaky(reruns=5))
