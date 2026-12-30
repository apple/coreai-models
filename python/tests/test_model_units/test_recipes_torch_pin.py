# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Check that recipe export scripts bound the torch version they resolve.

Every ``models/*/export.py`` whose PEP 723 header depends on ``coreai-torch``
must also bound ``torch``: below the first release its coreai-torch does not
support, and admitting the torch version CI tests with (``python/pyproject.toml``).
"""

import re
from pathlib import Path

import tomllib
from packaging.requirements import Requirement
from packaging.version import Version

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


#: The first torch release each pinned coreai-torch version does not support: the minor after the
#: torch its ``test`` extra pins (coreai-torch 0.4.3 tests ``torch==2.13.0``). A recipe may cap
#: lower for its own dependencies, but never above this.
FIRST_UNSUPPORTED_TORCH = {"0.4.3": Version("2.14.0")}


def _pinned_version(req: Requirement) -> str | None:
    """The version of an ``==`` requirement, or None."""
    pins = [spec.version for spec in req.specifier if spec.operator == "=="]
    return pins[0] if len(pins) == 1 else None


def _repo_torch_version() -> Version:
    """The torch version CI tests the package with, from ``python/pyproject.toml``."""
    project = tomllib.loads((REPO_ROOT / "python" / "pyproject.toml").read_text())["project"]
    (torch,) = [Requirement(d) for d in project["dependencies"] if Requirement(d).name == "torch"]
    version = _pinned_version(torch)
    assert version is not None, f"python/pyproject.toml pins torch as {torch}, not with =="
    return Version(version)


def test_coreai_torch_recipes_bound_torch():
    """Every coreai-torch recipe caps torch at or below what its coreai-torch supports, and admits
    the torch CI tests with, so the recipes cannot drift above the converter or away from CI."""
    tested = _repo_torch_version()
    checked = []
    problems = []
    for path in sorted(MODELS_DIR.glob("*/export.py")):
        deps = _script_dependencies(path)
        coreai_torch = [d for d in deps or [] if d.name == "coreai-torch"]
        if not coreai_torch:
            continue
        checked.append(path)
        name = path.parent.name
        pin = _pinned_version(coreai_torch[0])
        if pin not in FIRST_UNSUPPORTED_TORCH:
            missing = pin or coreai_torch[0]
            problems.append(f"{name}: add coreai-torch {missing} to FIRST_UNSUPPORTED_TORCH")
            continue
        ceiling = FIRST_UNSUPPORTED_TORCH[pin]
        torch_reqs = [d for d in deps if d.name == "torch"]
        if len(torch_reqs) != 1:
            problems.append(f"{name}: needs exactly one torch requirement, has {len(torch_reqs)}")
            continue
        spec = torch_reqs[0].specifier
        too_new = (ceiling, Version("99"))
        if any(spec.contains(version, prereleases=True) for version in too_new):
            problems.append(f"{name}: torch {spec} allows {ceiling} or later")
        if not spec.contains(tested):
            problems.append(f"{name}: torch {spec} excludes {tested}, the version CI tests")

    assert checked, "no recipe export scripts depend on coreai-torch"
    assert not problems, "\n".join(problems)


def test_bound_check_catches_a_loose_or_drifted_bound():
    """The bounds the check refuses: none, above the converter, and one that excludes CI's torch."""
    ceiling = FIRST_UNSUPPORTED_TORCH["0.4.3"]
    for loose in ("torch", "torch<99", "torch<=2.14.0"):
        spec = Requirement(loose).specifier
        assert spec.contains(ceiling, prereleases=True) or spec.contains(Version("99"))
    assert not Requirement("torch<2.9").specifier.contains(_repo_torch_version())
    assert not Requirement("torch<2.14").specifier.contains(ceiling)
