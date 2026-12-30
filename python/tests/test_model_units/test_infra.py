# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Regression test for directory-scoped retries."""


def test_retry_defaults_stay_in_their_own_directories(request):
    # A full run collects this alongside all four layer and primitive conftests.
    assert request.node.get_closest_marker("flaky") is None
