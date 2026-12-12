# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from pathlib import Path

from coreai_models.export.pp_doclayout.cli import run_export
from coreai_models.export.pp_doclayout.export import export_decoder, export_frontend, export_query

if __name__ == "__main__":
    run_export(
        "PP-DocLayoutV3",
        "pp_doclayout_v3",
        Path(__file__).resolve().parents[2] / "exports",
        (export_frontend, export_query, export_decoder),
    )
