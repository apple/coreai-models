# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from coreai_torch import TorchConverter


def run_export(model_name, bundle_name, default_output, stages, *, cpu_stages=()):
    parser = argparse.ArgumentParser(description=f"Export {model_name} for Core AI.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Parent directory for the layout bundle.",
    )
    parser.add_argument(
        "--include-debug-info",
        action="store_true",
        help="Retain Core AI debug information in each asset.",
    )
    if cpu_stages:
        parser.add_argument(
            "--cpu-only", action="store_true", help="Export for CPU-only specialization."
        )
    args = parser.parse_args()
    if cpu_stages and args.cpu_only:
        bundle_name += "_cpu"
        stages = cpu_stages
    mode = TorchConverter.Mode.DEBUG if args.include_debug_info else TorchConverter.Mode.RELEASE
    parent = args.output_dir
    parent.mkdir(parents=True, exist_ok=True)
    bundle = parent / bundle_name
    if bundle.exists():
        parser.error(f"{bundle} already exists. Choose a new output directory.")
    with TemporaryDirectory(dir=parent) as temp, torch.no_grad():
        staging = Path(temp) / bundle.name
        staging.mkdir()
        for export in stages:
            print(f"Exporting {export.__name__.removeprefix('export_')}...", flush=True)
            export(staging, mode=mode)
        staging.rename(bundle)
    print(f"Export complete: {bundle}")
