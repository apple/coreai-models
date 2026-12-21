# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Check that recipe export scripts bound the torch version they resolve.

Every ``models/*/export.py`` whose PEP 723 header depends on ``coreai-torch``
must also give ``torch`` an upper bound, so ``uv run`` does not resolve a newer
torch release than coreai-torch supports.
"""

import re
from pathlib import Path

import tomllib
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models"

# Reference regex from PEP 723.
_SCRIPT_BLOCK = re.compile(
    r"^# /// script$\s(?P<body>(^#(| .*)$\s)+)^# ///$",
    re.MULTILINE,
)


def _script_dependencies(path: Path) -> list[Requirement] | None:
    match = _SCRIPT_BLOCK.search(path.read_text())
    if match is None:
        return None
    body = "\n".join(
        line[2:] if line.startswith("# ") else line[1:] for line in match.group("body").splitlines()
    )
    return [Requirement(dep) for dep in tomllib.loads(body).get("dependencies", [])]


def _has_upper_bound(req: Requirement) -> bool:
    return any(spec.operator in ("<", "<=", "==", "===") for spec in req.specifier)


def test_coreai_torch_recipes_bound_torch():
    checked = []
    unbounded = []
    for path in sorted(MODELS_DIR.glob("*/export.py")):
        deps = _script_dependencies(path)
        if not deps or not any(d.name == "coreai-torch" for d in deps):
            continue
        checked.append(path)
        torch_reqs = [d for d in deps if d.name == "torch"]
        if not any(_has_upper_bound(r) for r in torch_reqs):
            unbounded.append(path.parent.name)

    assert checked, "no recipe export scripts depend on coreai-torch"
    assert not unbounded, (
        "recipes depending on coreai-torch without a torch upper bound: " + ", ".join(unbounded)
    )
