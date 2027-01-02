# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Check seed selection, and replay of a failing draw in a real pytest session."""

import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests import conftest


@pytest.mark.parametrize("value", ["", "abc", "-1", str(2**32)])
def test_invalid_seed(monkeypatch, value):
    monkeypatch.setenv("COREAI_TEST_SEED", value)
    with pytest.raises(pytest.UsageError, match="COREAI_TEST_SEED"):
        conftest._session_seed()


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_seed_boundaries(monkeypatch, seed):
    monkeypatch.setenv("COREAI_TEST_SEED", str(seed))
    assert conftest._session_seed() == seed


def test_workers_discovering_conftest_during_collection(monkeypatch):
    monkeypatch.delenv("COREAI_TEST_SEED", raising=False)
    seed = conftest._session_seed("first-run")
    assert conftest._session_seed("first-run") == seed
    assert conftest._session_seed("second-run") != seed


def test_crash_hint_stays_in_the_seeded_tree(pytestconfig):
    root = Path(conftest.__file__).parent.relative_to(pytestconfig.rootpath)
    node = SimpleNamespace(config=pytestconfig)
    for directory, seeded in [(root, True), (root.parent / "other", False)]:
        path = f"{directory}/test_case.py"
        report = pytest.TestReport(
            nodeid=f"{path}::test_case",
            location=(path, None, "test_case"),
            keywords={},
            outcome="failed",
            longrepr="worker crashed",
            when="call",
            node=node,
        )
        conftest.pytest_handlecrashitem(report)
        assert ("reproduce with COREAI_TEST_SEED=" in str(report.longrepr)) is seeded


def test_replay_worker_failure_without_xdist(tmp_path, monkeypatch):
    # Run two tests on each worker, then replay both in each compact traceback mode.
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("COREAI_TEST_SEED", raising=False)
    shutil.copy(conftest.__file__, tmp_path / "conftest.py")
    (tmp_path / "test_draw.py").write_text("""
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

@pytest.fixture
def draw():
    with Path(f"draws-{os.getpid()}").open("a") as stream:
        print(random.random(), np.random.rand(), torch.rand(1).item(), file=stream)

@pytest.mark.parametrize("case", [0, 1])
def test_draw(draw, case):
    pytest.fail("intentional failure")
""")

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--color=no", "--junitxml=report.xml", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        return result.stdout

    def check_xml(hint, count):
        failures = ET.parse(tmp_path / "report.xml").findall(".//failure")
        assert len(failures) == count
        assert all(hint in (failure.text or "") for failure in failures)

    output = run("-p", "xdist", "-n", "2", "--dist=each", "--tb=short")
    header = re.search(r"random seed: COREAI_TEST_SEED=(\d+)", output)
    assert header, output
    seed = int(header.group(1))
    hint = f"reproduce with COREAI_TEST_SEED={seed}"
    assert output.count(hint) == 4
    check_xml(hint, 4)

    monkeypatch.setenv("COREAI_TEST_SEED", str(seed))
    for style in ("line", "no"):
        output = run("-p", "rerunfailures", "--reruns=1", "-q", f"--tb={style}")
        assert output.count(hint) == 1, output
        check_xml(hint, 2)

    draws = [line for path in tmp_path.glob("draws-*") for line in path.read_text().splitlines()]
    expected = (
        random.Random(seed).random(),
        np.random.RandomState(seed).rand(),
        torch.rand(1, generator=torch.Generator().manual_seed(seed)).item(),
    )
    # Four worker draws plus two serial runs of two tests with one retry each.
    assert draws == [" ".join(map(str, expected))] * 12
