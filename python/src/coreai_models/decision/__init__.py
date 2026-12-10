# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Decision-model bundles: text plus caller-named tasks and labels in, one
probability per label out, in a single forward pass.

Export one with ``uv run coreai.decision.export <model>``.
"""
