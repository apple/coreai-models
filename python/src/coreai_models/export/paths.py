# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Where the export front ends write: the checkout root and its ``exports/`` directory."""

from __future__ import annotations

from pathlib import Path


def find_repo_root() -> Path | None:
    """The checkout root (the directory holding ``pyproject.toml`` and ``python/``) above this
    package, or None when the package is installed outside a checkout."""
    d = Path(__file__).resolve().parent
    while d != d.parent:
        if (d / "pyproject.toml").exists() and (d / "python").is_dir():
            return d
        d = d.parent
    return None


def default_export_dir() -> Path:
    """``<repo_root>/exports``, or ``exports`` relative to the working directory when the
    package is installed outside a checkout."""
    root = find_repo_root()
    return root / "exports" if root is not None else Path("exports")
