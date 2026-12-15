# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export a decision model to a bundle directory.

  uv run coreai.decision.export --list-models
  uv run coreai.decision.export gliner2.5-decide
  uv run coreai.decision.export gliner2.5-decide --compute-precision float32
  uv run coreai.decision.export gliner2.5-decide --platform iOS

``coreai_models.decision.contract`` describes the bundle.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from coreai_models._constants import DEFAULT_INCLUDE_DEBUG_INFO
from coreai_models.decision.contract import (
    PLATFORMS,
    SUPPORTED_COMPUTE_PRECISIONS,
    build_bundle_metadata,
    validate_block,
)
from coreai_models.decision.gliner2 import (
    FAMILIES,
    GLiNER2Family,
    decision_block,
    export_program,
    load_tokenizer,
    marker_ids,
    read_pad_token_id,
    resolve_compute_precision,
    save_tokenizer,
)
from coreai_models.export.bundle import staged_bundle_dir
from coreai_models.export.paths import default_export_dir
from coreai_models.hub import resolve_snapshot

logger = logging.getLogger(__name__)

SNAPSHOT_PATTERNS = ["*.json", "*.safetensors"]


def family_for_model(name: str) -> GLiNER2Family:
    """Return the family whose key or HF id matches ``name`` (case-insensitive)."""
    wanted = name.lower()
    for family in FAMILIES.values():
        if wanted in (family.key.lower(), family.hf_model_id.lower()):
            return family
    raise KeyError(f"No decision model {name!r}; known: {sorted(FAMILIES)}")


def bundle_name(family: GLiNER2Family, compute_precision: str, platform: str = "macOS") -> str:
    """The bundle directory name: the family key, plus ``-ios`` for iOS and the precision when
    it is not the platform's default (``-float32``)."""
    default = family.precisions[platform][0]
    return (
        family.key
        + ("-ios" if platform == "iOS" else "")
        + ("" if compute_precision == default else f"-{compute_precision}")
    )


def export_bundle(
    family: GLiNER2Family,
    output_dir: Path,
    *,
    compute_precision: str | None = None,
    platform: str = "macOS",
    overwrite: bool = False,
    include_debug_info: bool = DEFAULT_INCLUDE_DEBUG_INFO,
    model_dir: str | None = None,
) -> dict[str, Any]:
    """Export one bundle to ``output_dir`` and return its ``metadata.json`` content.

    ``output_dir`` receives ``model.aimodel``, ``tokenizer/`` and ``metadata.json``. The bundle is
    built in a sibling directory and replaces ``output_dir`` only once ``metadata.json`` is
    written; a failed export leaves ``output_dir`` as it was.

    Args:
        compute_precision: Default: the family's first precision on ``platform``.
        platform: ``macOS`` (GPU program) or ``iOS`` (Neural Engine program).
        model_dir: A local snapshot directory. Default: download the Hugging Face snapshot.

    Raises:
        ValueError: on an unsupported precision or checkpoint.
        FileExistsError: if ``output_dir`` exists and ``overwrite`` is False.
    """
    precision = resolve_compute_precision(family, compute_precision, platform)
    out = Path(output_dir)
    with staged_bundle_dir(out, overwrite=overwrite) as staged:
        snapshot, sha = resolve_snapshot(
            family.hf_model_id, model_dir, allow_patterns=SNAPSHOT_PATTERNS
        )
        save_tokenizer(snapshot, staged / "tokenizer")
        tokenizer = load_tokenizer(staged / "tokenizer")
        block = decision_block(
            family,
            marker_ids(tokenizer),
            read_pad_token_id(snapshot, tokenizer),
            precision,
            platform,
        )
        export_program(snapshot, staged, family, block, include_debug_info)
        metadata = build_bundle_metadata(
            block,
            name=bundle_name(family, precision, platform),
            hf_model_id=family.hf_model_id,
            hf_revision=sha or None,
        )
        validate_block(block, metadata["assets"])
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    logger.info("wrote %s", out)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coreai.decision.export",
        description="Export a decision model to a kind=decision bundle.",
    )
    parser.add_argument("model", nargs="?", help="Registry short name or Hugging Face model ID")
    parser.add_argument(
        "--platform",
        choices=list(PLATFORMS),
        default="macOS",
        help="macOS builds a GPU program; iOS a float16 Neural Engine program (bundle name gets "
        "-ios).",
    )
    parser.add_argument(
        "--compute-precision",
        choices=list(SUPPORTED_COMPUTE_PRECISIONS),
        default=None,
        help="Precision to compute in. Default: the platform's first one in --list-models.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Parent directory for the bundle (default: <repo_root>/exports).",
    )
    parser.add_argument(
        "--model-dir", default=None, help="A local snapshot directory instead of downloading."
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing bundle.")
    parser.add_argument("--dry-run", action="store_true", help="Print the export plan and exit.")
    parser.add_argument("--list-models", action="store_true", help="List the models and exit.")
    parser.add_argument(
        "--include-debug-info",
        action="store_true",
        help="Embed debug information in the exported .aimodel for debugging a conversion. "
        "Default: off, which embeds minimum debug information and makes the exported asset "
        "smaller.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_models:
        for family in FAMILIES.values():
            precisions = " ".join(
                f"{platform}:{','.join(values)}" for platform, values in family.precisions.items()
            )
            print(f"{family.key:20s} {family.hf_model_id:32s} {precisions}")
        return 0
    if args.model is None:
        parser.error("a model is required (e.g. gliner2.5-decide); see --list-models")
    try:
        family = family_for_model(args.model)
    except KeyError as error:
        parser.error(str(error))
    try:
        precision = resolve_compute_precision(family, args.compute_precision, args.platform)
    except ValueError as error:
        parser.error(str(error))
    out = Path(args.output_dir or default_export_dir()) / bundle_name(
        family, precision, args.platform
    )
    if out.exists() and not args.overwrite:
        parser.error(f"{out} exists; pass --overwrite")
    if args.dry_run:
        print(f"platform:  {args.platform}")
        print(f"precision: {precision}")
        print(f"functions: {', '.join(f'len{n}' for n in sorted(family.length_buckets))}")
        print(f"labels:    {family.max_labels}")
        print(f"output:    {out}")
        return 0
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    export_bundle(
        family,
        out,
        compute_precision=precision,
        platform=args.platform,
        overwrite=args.overwrite,
        include_debug_info=args.include_debug_info,
        model_dir=args.model_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
