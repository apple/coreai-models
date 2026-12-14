# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Phase markers in the export log, for lining up a memory sampler with the export's stages."""

import logging
import time

logger = logging.getLogger(__name__)


def log_export_phase(name: str) -> None:
    """Log that the export has entered phase ``name``, with a monotonic timestamp.

    The line is ``EXPORT_PHASE <name> t=<seconds>``. The clock is ``time.monotonic``, so a
    sampler running in the same host can line its readings up with the phases.
    """
    logger.info("EXPORT_PHASE %s t=%.6f", name, time.monotonic())
