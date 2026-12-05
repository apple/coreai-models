# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import grade  # noqa: E402
import run_eval  # noqa: E402


def test_extract_contract_output():
    out = "<think>x</think><latent>[16 latent steps]</latent>so <answer>\\boxed{24}</answer>"
    assert grade.extract_answer(out) == "24"
    assert grade.extract_answer("blah \\boxed{\\text{70}}") == "70"
    assert grade.extract_answer("<answer>\\boxed{\\frac{1}{2}}</answer>") == "\\frac{1}{2}"
    assert grade.extract_answer("<answer>42</answer>") == "42"
    assert grade.extract_answer("nothing") == ""


def test_examples_strings_and_tuples():
    ok = grade.is_correct
    assert ok("(-12, -8, 36)", "(-12, -8, 36)")
    assert ok("(-12,-8,36)", "(-12, -8, 36)")
    assert ok("-12, -8, 36", "(-12, -8, 36)")
    assert ok("\\left(-12,-8,36\\right)", "(-12, -8, 36)")
    assert ok("(-12.0, -8, 36)", "(-12, -8, 36)")
    assert not ok("(-12, 8, 36)", "(-12, -8, 36)")
    assert ok("[0,1)", "[0, 1)")
    assert not ok("[0,1)", "(0,1]")
    assert not ok("[0,1)", "[0,1]")
    assert ok("29", "29") and ok("29.0", "29") and not ok("30", "29")


def _setup(tmp_path: Path, questions: list[str]) -> tuple[list[str], Path]:
    """Examples benchmark of the given questions (even index answers 24, which the fake
    runner gives), plus base run_eval args and the benchmark's result directory."""
    data = tmp_path / "data"
    data.mkdir()
    rows = [
        {"id": f"q{i}", "question": q, "answer": "24" if i % 2 == 0 else "7"}
        for i, q in enumerate(questions)
    ]
    (data / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = tmp_path / "my-bundle"
    model.mkdir()
    base = [
        "--model",
        str(model),
        "--bin",
        f"{sys.executable} {HERE / 'fake_runner.py'}",
        "--benchmarks",
        "examples",
        "--data-dir",
        str(data),
        "--results-root",
        str(tmp_path / "res"),
        "--base-seed",
        "100",
    ]
    return base, tmp_path / "res" / run_eval.bundle_tag(model) / "examples"


def test_fake_runner_resume_limit_layout(tmp_path, capsys):
    base, d = _setup(tmp_path, [f"Q{i}?" for i in range(4)])
    assert d.parent.name.startswith("my-bundle-")
    assert run_eval.main([*base, "--limit", "2", "--samples", "2"]) == 0
    assert sorted(p.name for p in d.glob("*.json")) == [
        "q0_s100.json",
        "q0_s101.json",
        "q1_s100.json",
        "q1_s101.json",
    ]
    assert json.loads((d / "q0_s101.json").read_text())["seed"] == 101
    mtime = (d / "q0_s100.json").stat().st_mtime_ns
    capsys.readouterr()
    assert run_eval.main([*base, "--limit", "3", "--samples", "2"]) == 0
    assert "4 done, 2 to run" in capsys.readouterr().out
    assert (d / "q0_s100.json").stat().st_mtime_ns == mtime
    s = json.loads((d.parent / "summary.json").read_text())[0]
    assert s["samples"] == 6 and s["missing"] == 0 and abs(s["accuracy"] - 4 / 6) < 1e-9
    assert s["per_question"]["q1"]["pass_rate"] == 0.0
    assert s["means"]["latent_steps"] == 16 and s["end_reasons"] == {"eos": 6}
    # Only the requested jobs are graded: a smaller rerun ignores the extra results on disk.
    assert run_eval.main([*base, "--limit", "1", "--samples", "1"]) == 0
    s = json.loads((d.parent / "summary.json").read_text())[0]
    assert s["samples"] == 1 and s["k"] == 1 and s["accuracy"] == 1.0


def test_failed_sample_is_missing_and_retried(tmp_path, capsys):
    base, d = _setup(tmp_path, ["Q0?", "FAIL Q1?", "Q2?"])
    assert run_eval.main(base) == 1
    assert not (d / "q1_s100.json").exists()
    assert not list(d.glob("*.tmp"))
    s = json.loads((d.parent / "summary.json").read_text())[0]
    assert s["samples"] == 3 and s["missing"] == 1 and abs(s["accuracy"] - 2 / 3) < 1e-9
    assert s["per_question"]["q1"]["samples"][0]["end_reason"] == "missing"
    capsys.readouterr()
    assert run_eval.main(base) == 1
    out = capsys.readouterr().out
    assert "2 done, 1 to run" in out and "examples/q1 seed=100" in out


def test_invalid_json_counts_as_incorrect(tmp_path):
    base, d = _setup(tmp_path, ["Q0?", "Q1?"])
    assert run_eval.main(base) == 0
    (d / "q0_s100.json").write_text("{not json")
    s = grade.grade(d.parent, tmp_path / "data", ["examples"])[0]
    assert s["samples"] == 2 and s["accuracy"] == 0.0
    assert s["end_reasons"] == {"invalid_json": 1, "eos": 1}


def test_resume_refuses_different_config(tmp_path):
    base, _ = _setup(tmp_path, ["Q0?"])
    assert run_eval.main(base) == 0
    with pytest.raises(SystemExit, match="different configuration"):
        run_eval.main([*base, "--extra-args=--temperature 0.5"])
