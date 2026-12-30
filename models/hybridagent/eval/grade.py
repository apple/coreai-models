# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Grade llm-runner --trace-json-output JSON outputs: avg@k accuracy plus trajectory statistics.

`last_boxed_only_string`, `_unbox`, `extract_answer` are vendored from
togethercomputer/HybridAgent (hybrid_agent/answer.py, commit 1b41ceb), under its MIT license:

    MIT License

    Copyright (c) 2026 The HybridAgent Authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
STAT_KEYS = (
    "text_tokens",
    "latent_steps",
    "latent_spans",
    "anchor_exits",
    "forced_exits",
    "python_calls",
    "search_calls",
    "tool_requests",
    "generation_steps",
    "wall_time_s",
    "decode_steps_per_s",
)


# --- vendored from hybrid_agent/answer.py (MIT) ---
def last_boxed_only_string(string: str) -> str:
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return ""
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return string[idx:]
    return string[idx : right_brace_idx + 1]


def _unbox(boxed: str) -> str:
    if boxed and boxed.startswith("\\boxed{") and boxed.endswith("}"):
        boxed = boxed[7:-1]
        if boxed and boxed.startswith("\\text{") and boxed.endswith("}"):
            boxed = boxed[6:-1]
    return boxed


def extract_answer(full_text: str) -> str:
    """Content of the last \\boxed{} inside the final <answer> block (fallback: whole text)."""
    text = full_text
    last_answer_end = text.rfind(ANSWER_CLOSE)
    temp_answer = None
    if last_answer_end != -1:
        last_answer_start = text[:last_answer_end].rfind(ANSWER_OPEN)
        if last_answer_start != -1:
            temp_answer = text[last_answer_start + len(ANSWER_OPEN) : last_answer_end]
    if temp_answer:
        boxed_answer = _unbox(last_boxed_only_string(temp_answer.strip()))
        return boxed_answer if boxed_answer else temp_answer
    return _unbox(last_boxed_only_string(text.strip()))


# --- end vendored ---


def normalize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\,", "").replace("{,}", "")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _to_number(s: str) -> Fraction | None:
    m = re.fullmatch(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        a, b = _to_number(m.group(1)), _to_number(m.group(2))
        return a / b if a is not None and b else None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _split_tuple(s: str) -> tuple[str, list[str], str] | None:
    """(open bracket, elements, close bracket); brackets are '' for a bare comma list."""
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        return s[0], s[1:-1].split(","), s[-1]
    if "," not in s:
        return None
    return "", s.split(","), ""


def is_correct(pred: str, gold: str) -> bool:
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True
    pt, gt = _split_tuple(p), _split_tuple(g)
    if pt is not None and gt is not None and len(pt[1]) == len(gt[1]):
        # A bare comma list matches either bracket kind; otherwise open/closed must agree.
        if pt[0] and gt[0] and (pt[0], pt[2]) != (gt[0], gt[2]):
            return False
        return all(is_correct(a, b) for a, b in zip(pt[1], gt[1], strict=True))
    pn, gn = _to_number(p.replace(",", "")), _to_number(g.replace(",", ""))
    return pn is not None and pn == gn


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def result_path(bench_dir: Path, qid: str, seed: int) -> Path:
    return bench_dir / f"{qid}_s{seed}.json"


def found_seeds(bench_dir: Path) -> list[int]:
    """Seeds with a result file in ``bench_dir``: the expected samples when grading standalone."""
    seeds = {
        int(m.group(1))
        for p in bench_dir.glob("*.json")
        if (m := re.search(r"_s(\d+)\.json$", p.name))
    }
    return sorted(seeds)


def grade_benchmark(bench: str, questions: list[dict], bench_dir: Path, seeds: list[int]) -> dict:
    """Grade every (question, seed) pair: a missing result file (failed or timed-out sample) or an
    unparseable one counts as incorrect, so accuracy is correct / (questions * k)."""
    per_q = {}
    stats: dict[str, list[float]] = defaultdict(list)
    end_reasons: Counter = Counter()
    n_correct = missing = 0
    for q in questions:
        samples: list[dict] = []
        for seed in seeds:
            p = result_path(bench_dir, q["id"], seed)
            if not p.exists():
                missing += 1
                samples.append(
                    {"seed": seed, "pred": "", "correct": False, "end_reason": "missing"}
                )
                continue
            try:
                r = json.loads(p.read_text())
            except json.JSONDecodeError:
                r = {"output": "", "end_reason": "invalid_json"}
            pred = extract_answer(r.get("output", ""))
            ok = is_correct(pred, q["answer"])
            reason = str(r.get("end_reason", "unknown"))
            samples.append({"seed": seed, "pred": pred, "correct": ok, "end_reason": reason})
            n_correct += ok
            end_reasons[reason] += 1
            for key in STAT_KEYS:
                if isinstance(r.get(key), (int, float)):
                    stats[key].append(float(r[key]))
        per_q[q["id"]] = {
            "answer": q["answer"],
            "n": len(samples),
            "pass_rate": sum(s["correct"] for s in samples) / len(samples),
            "samples": samples,
        }
    n_total = len(questions) * len(seeds)
    return {
        "benchmark": bench,
        "questions": len(questions),
        "k": len(seeds),
        "samples": n_total,
        "missing": missing,
        "accuracy": n_correct / n_total if n_total else None,
        "per_question": per_q,
        "means": {k: sum(v) / len(v) for k, v in stats.items() if v},
        "end_reasons": dict(end_reasons),
    }


def markdown(summaries: list[dict]) -> str:
    cols = [
        "benchmark",
        "q",
        "k",
        "missing",
        "avg@k",
        "text_tok",
        "lat_steps",
        "lat_spans",
        "anchor/forced",
        "tools",
        "dec/s",
        "end_reasons",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summaries:
        m = s["means"]

        def f(key: str, digits: int = 1, m: dict = m) -> str:
            return f"{m[key]:.{digits}f}" if key in m else "-"

        acc = f"{100 * s['accuracy']:.1f}%" if s["accuracy"] is not None else "-"
        lines.append(
            "| "
            + " | ".join(
                [
                    s["benchmark"],
                    str(s["questions"]),
                    str(s["k"]),
                    str(s["missing"]),
                    acc,
                    f("text_tokens"),
                    f("latent_steps"),
                    f("latent_spans"),
                    f"{f('anchor_exits')}/{f('forced_exits')}",
                    f("tool_requests"),
                    f("decode_steps_per_s"),
                    ", ".join(f"{a}:{b}" for a, b in sorted(s["end_reasons"].items())),
                ]
            )
            + " |"
        )
    lines.append("")
    for s in summaries:
        lines.append(
            f"**{s['benchmark']}** per-question: "
            + ", ".join(
                f"{qid}={v['pass_rate']:.2f}({v['samples'][0]['pred'][:20]!r}/{v['answer']})"
                if v["n"] == 1
                else f"{qid}={v['pass_rate']:.2f}"
                for qid, v in s["per_question"].items()
            )
        )
    return "\n".join(lines)


def grade(
    results_dir: Path,
    data_dir: Path,
    benchmarks: list[str],
    seeds: list[int] | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Grade the first ``limit`` questions x ``seeds`` of each benchmark (default seeds: every
    seed found in that benchmark's results)."""
    summaries = []
    for b in benchmarks:
        bench_dir = results_dir / b
        bench_seeds = seeds if seeds is not None else found_seeds(bench_dir)
        if bench_seeds:
            qs = load_questions(data_dir / f"{b}.jsonl")[:limit]
            summaries.append(grade_benchmark(b, qs, bench_dir, bench_seeds))
    md = markdown(summaries)
    (results_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    (results_dir / "summary.md").write_text(md + "\n")
    print(md)
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir", type=Path, help="results/<bundle-name>-<hash>")
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    ap.add_argument("--benchmarks", default="examples")
    ap.add_argument(
        "--seeds", help="comma-separated expected seeds (default: every seed with a result)"
    )
    ap.add_argument("--limit", type=int, default=None, help="first N questions per benchmark")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    grade(args.results_dir, args.data_dir, args.benchmarks.split(","), seeds, args.limit)


if __name__ == "__main__":
    main()
