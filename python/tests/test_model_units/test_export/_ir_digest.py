# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The IR digest the export tests compare two exports by."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# An externalized composite is named after its module path and a random 8-hex suffix,
# which differs from run to run for the same export, e.g. `@...down_proj.gather_mm_3ef80af9`.
# Some appear only as a quoted name, e.g. the drafter's `"encoder_norm_rmsnorm_impl_b1a559c0"`.
_COMPOSITE_HASH = re.compile(r"([@\"][\w.]+?)_([0-9a-f]{8})\b")


def _load_module(mlirb: Path):  # type: ignore[no-untyped-def]
    from coreai._compiler._mlir_libs._coreaiIR._bindings.compiler import (
        load_module_from_bytecode,
    )
    from coreai.authoring.context import Context

    return load_module_from_bytecode(context=Context()._mlir_context, path=mlirb)


def ir_text(mlirb: Path) -> str:
    """The module's IR text, with large elements elided."""
    return _load_module(mlirb).operation.get_asm(large_elements_limit=16, enable_debug_info=False)


def ir_digest(mlirb: Path) -> str:
    """sha256 of a module's IR, with the run-to-run names canonicalized, and blobs included.

    Each ``resource_<random>`` blob name and each externalized composite's random 8-hex suffix
    is renamed by first use. The IR is printed with large elements elided, and then each blob's
    payload is hashed in first-use order. Equal exports give equal digests; a different op graph,
    a different constant or a different constant order gives a different one.
    """
    module = _load_module(mlirb)
    text = module.operation.get_asm(large_elements_limit=16, enable_debug_info=False)
    full = str(module.operation)

    resources: dict[str, int] = {}
    for name in re.findall(r"dense_resource<(resource_\d+)>", text):
        resources.setdefault(name, len(resources))
    canonical = re.sub(
        r"resource_\d+", lambda m: f"resource_#{resources.get(m.group(0), -1)}", text
    )

    composites: dict[str, int] = {}

    def rename_composite(match: re.Match[str]) -> str:
        index = composites.setdefault(match.group(2), len(composites))
        return f"{match.group(1)}_#{index}"

    canonical = _COMPOSITE_HASH.sub(rename_composite, canonical)

    blobs = dict(re.findall(r'(resource_\d+): "0x([0-9A-F]+)"', full))
    # A resource without a printed payload would hash as empty and hide a changed weight.
    missing = sorted(set(resources) - set(blobs))
    assert resources, f"no weight blobs found in {mlirb}"
    assert not missing, f"no blob payload printed for {missing} in {mlirb}"
    digest = hashlib.sha256(canonical.encode())
    for name in sorted(resources, key=resources.get):
        digest.update(hashlib.sha256(blobs[name].encode()).digest())
    return digest.hexdigest()
