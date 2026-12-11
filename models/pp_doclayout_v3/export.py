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
