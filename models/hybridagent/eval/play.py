#!/usr/bin/env python3
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Ask HybridAgent a question (or a benchmark item) on a Core AI bundle and show the
latent trace.

    # list example items
    uv run python models/hybridagent/eval/play.py --bench examples --list
    # run example item q4, render latent pseudo-text
    uv run python models/hybridagent/eval/play.py --model exports/hybridagent-8b-4bit \\
        --bench examples --id q4
    # free-form question, per-step top-3 table + HTML trace
    uv run python models/hybridagent/eval/play.py --model exports/hybridagent-8b-4bit \\
        -q "How many trailing zeros does 100! have?" --steps --html

Runs are saved under models/hybridagent/eval/traces/<name>/ (run.json, latents.bin,
trace.html); <name> holds the item or question hash, seed, tool setting and bundle.
``--tools python`` (the default) enables the sandboxed Python tool, which runs
``LLM_RUNNER_PYTHON`` (default ``/usr/bin/python3``); ``--tools ''`` runs without it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
DATA = EVAL / "data"
TRACES = EVAL / "traces"
sys.path.insert(0, str(EVAL))
import grade  # noqa: E402
from run_eval import bundle_tag, default_bin  # noqa: E402


def load_bench(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run `uv run python {EVAL / 'prepare_data.py'}` first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("-q", "--question", help="free-form question")
    src.add_argument(
        "--bench", help="question file name (<name>.jsonl) in eval/data (e.g. examples)"
    )
    ap.add_argument("--id", help="item id within --bench (see --list)")
    ap.add_argument("--list", action="store_true", help="list --bench items and exit")
    ap.add_argument("--model", type=Path, help="Core AI bundle directory (metadata.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tools", default="python", help="llm-runner --tools list ('' for none)")
    ap.add_argument("--steps", action="store_true", help="per-step top-k readout table")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--html", action="store_true", help="also write trace.html and open it")
    ap.add_argument("--bin", type=Path, help="llm-runner binary (default: release build)")
    args = ap.parse_args()
    if args.question and (args.list or args.id):
        ap.error("--id/--list require --bench")

    answer = None
    if args.bench:
        items = load_bench(args.bench)
        if args.list:
            for it in items:
                question = it["question"][:110].replace("\n", " ")
                print(f"{it['id']:>4}  ans={it['answer']:<10} {question}")
            return
        if args.id is None:
            sys.exit("--id required with --bench (use --list)")
    if args.model is None:
        sys.exit("--model is required to run a question")
    if args.bench:
        match = [it for it in items if str(it["id"]) == args.id]
        if not match:
            sys.exit(f"no item {args.id} in {args.bench}")
        question, answer = match[0]["question"], match[0]["answer"]
        item = f"{args.bench}_{args.id}"
    else:
        question = args.question
        item = f"q{hashlib.sha1(question.encode()).hexdigest()[:8]}"
    tools = f"tools-{args.tools.replace(',', '-')}" if args.tools else "notools"
    out = TRACES / f"{item}_s{args.seed}_{tools}_{bundle_tag(args.model)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(question)
    runner = args.bin or Path(default_bin())
    if not runner.exists():
        sys.exit(f"{runner} missing: swift build -c release --product llm-runner")
    cmd = [
        str(runner),
        "--model",
        str(args.model),
        "--prompt-file",
        str(out / "prompt.txt"),
        "--seed",
        str(args.seed),
        "--trace-json-output",
        str(out / "run.json"),
        "--dump-latents",
        str(out / "latents.bin"),
    ]
    if args.tools:
        cmd += ["--tools", args.tools]
    print(
        f"question: {question}\n"
        + (f"expected: {answer}\n" if answer is not None else "")
        + f"running: {' '.join(cmd)}\n"
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    trace = [
        sys.executable,
        str(EVAL / "latent_trace.py"),
        "--json",
        str(out / "run.json"),
        "--model",
        str(args.model),
        "--top-k",
        str(args.top_k),
    ]
    if args.steps:
        trace.append("--steps")
    if args.html:
        trace += ["--html", str(out / "trace.html")]
    subprocess.run(trace, check=True)

    got = grade.extract_answer(json.loads((out / "run.json").read_text())["output"])
    print(f"\nanswer: {got!r}" + (f"   expected: {answer!r}" if answer is not None else ""))
    print(f"saved: {out}")
    if args.html:
        subprocess.run(["open", str(out / "trace.html")], check=False)


if __name__ == "__main__":
    main()
