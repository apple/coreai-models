# /// script
# requires-python = ">=3.11"
# dependencies = ["coreai-models", "transformers==5.27.0"]
#
# [tool.uv]
# override-dependencies = [
#     "transformers==5.27.0",
#     "huggingface-hub>=2.4,<3",
#     "tokenizers>=0.23.1,<0.24",
# ]
#
# [tool.uv.sources]
# coreai-models = { path = "../../python", editable = true }
# ///

from pathlib import Path

from coreai_models.export.pp_doclayout.cli import run_export
from coreai_models.export.pp_doclayout.v4 import export_v4, export_v4_cpu

if __name__ == "__main__":
    run_export(
        "PP-DocLayoutV4",
        "pp_doclayout_v4",
        Path(__file__).resolve().parents[2] / "exports",
        (export_v4,),
        cpu_stages=(export_v4_cpu,),
    )
