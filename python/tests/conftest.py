# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Use fresh random inputs each session and replay them on every test attempt."""

import os
import random
from pathlib import Path

import pytest

_SEED_VARIABLE = "COREAI_TEST_SEED"
_SEED = pytest.StashKey[int]()


def _session_seed(run_id: str | None = None) -> int:
    value = os.environ.get(_SEED_VARIABLE)
    if value is None:
        # Normally seeded from system randomness. If only workers discovered this
        # conftest during collection, their shared xdist run ID keeps them in sync.
        return random.Random(run_id).getrandbits(32)
    try:
        seed = int(value)
    except ValueError:
        seed = -1
    if not 0 <= seed < 2**32:  # NumPy's seed range
        raise pytest.UsageError(
            f"{_SEED_VARIABLE} must be an integer from 0 to 2**32 - 1, got {value!r}"
        )
    return seed


def pytest_configure(config: pytest.Config) -> None:
    worker = getattr(config, "workerinput", {})
    if _SEED_VARIABLE in worker:
        config.stash[_SEED] = worker[_SEED_VARIABLE]
    else:
        config.stash[_SEED] = _session_seed(worker.get("testrunuid"))


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node) -> None:
    """Send the controller's seed to every xdist worker, including replacements."""
    node.workerinput[_SEED_VARIABLE] = node.config.stash[_SEED]


def pytest_report_header(config: pytest.Config) -> str:
    return f"random seed: {_SEED_VARIABLE}={config.stash[_SEED]}"


def _seed_hint(config: pytest.Config) -> str:
    return f"reproduce with {_SEED_VARIABLE}={config.stash[_SEED]}"


def _add_seed_hint(report: pytest.TestReport, config: pytest.Config) -> None:
    hint = _seed_hint(config)
    # Keep the hint in the traceback so it survives xdist and JUnit XML.
    addsection = getattr(report.longrepr, "addsection", None)
    if addsection is not None:
        addsection("Random seed", hint)
    else:
        report.longrepr = f"{report.longrepr}\n{hint}"


def _in_seeded_tree(report: pytest.TestReport, config: pytest.Config) -> bool:
    # Crash and terminal hooks receive reports from outside this conftest's tree.
    path: Path = config.rootpath / report.fspath
    return path.resolve().is_relative_to(Path(__file__).resolve().parent)


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(report: pytest.TestReport) -> None:
    """xdist creates a crashed worker's report without calling makereport."""
    config = report.node.config
    if _in_seeded_tree(report, config):
        _add_seed_hint(report, config)


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    """Compact tracebacks omit failure sections. Print the hint once instead."""
    if config.option.tbstyle not in ("line", "no"):
        return
    for outcome in ("failed", "error"):
        for report in terminalreporter.getreports(outcome):
            if isinstance(report, pytest.TestReport) and _in_seeded_tree(report, config):
                terminalreporter.write_line(_seed_hint(config))
                return


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item):
    report = yield
    if report.failed:
        _add_seed_hint(report, item.config)
    return report


@pytest.fixture(autouse=True)
def _seed_rngs(pytestconfig: pytest.Config) -> None:
    """Reset before function-scoped fixtures and the test, including retries."""
    import numpy as np
    import torch

    seed = pytestconfig.stash[_SEED]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
