# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Sequentially run llm-runner (latent reasoning) over benchmark questions x samples, then grade.

Layout: <results-root>/<bundle-name>-<path-hash>/<benchmark>/<id>_s<seed>.json, with
seed = base_seed + k. Resumable: the run's bundle path, tools and extra args are kept in
run_config.json, and a rerun with a different configuration is refused. Failed or timed-out
samples leave no result file; the grader counts them as incorrect and reports them as missing.
The runner gets ``--tools python``: the sandboxed Python tool runs ``LLM_RUNNER_PYTHON`` (default
``/usr/bin/python3``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grade  # noqa: E402

REPO = HERE.parents[2]
RUN_CONFIG = "run_config.json"


def default_bin() -> str:
    out = subprocess.run(
        ["swift", "build", "-c", "release", "--show-bin-path"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return str(Path(out) / "llm-runner")


def bundle_tag(model: Path) -> str:
    """Directory-safe bundle name, disambiguated by a short hash of its resolved path."""
    path = model.expanduser().resolve()
    return f"{path.name}-{hashlib.sha1(str(path).encode()).hexdigest()[:8]}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model", type=Path, required=True, help="bundle root (contains metadata.json)"
    )
    ap.add_argument("--bin", default=None, help="llm-runner path (or command for tests)")
    ap.add_argument("--benchmarks", default="examples")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N questions per benchmark")
    ap.add_argument("--timeout", type=float, default=3600, help="per-sample seconds")
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    ap.add_argument("--results-root", type=Path, default=HERE / "results")
    ap.add_argument("--extra-args", default="", help="extra runner args, space separated")
    args = ap.parse_args(argv)

    binary = args.bin or default_bin()
    model = args.model.expanduser().resolve()
    out_root = args.results_root / bundle_tag(model)
    config = {"model": str(model), "tools": "python", "extra_args": args.extra_args.split()}
    config_path = out_root / RUN_CONFIG
    if config_path.exists() and (old := json.loads(config_path.read_text())) != config:
        sys.exit(
            f"{out_root} holds results for a different configuration:\n  existing {old}\n"
            f"  requested {config}\nuse another --results-root or remove the directory"
        )
    out_root.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    benches = args.benchmarks.split(",")
    seeds = [args.base_seed + k for k in range(args.samples)]
    jobs = []
    for b in benches:
        qs = grade.load_questions(args.data_dir / f"{b}.jsonl")[: args.limit]
        for q in qs:
            for seed in seeds:
                jobs.append((b, q, seed, grade.result_path(out_root / b, q["id"], seed)))
    todo = [j for j in jobs if not j[3].exists()]
    print(
        f"{len(jobs)} samples, {len(jobs) - len(todo)} done, {len(todo)} to run -> {out_root}",
        flush=True,
    )

    t0 = time.time()
    failures = 0
    for i, (b, q, seed, out) in enumerate(todo):
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(q["question"])
            prompt_file = f.name
        tmp_out = out.with_suffix(".json.tmp")
        cmd = [
            *binary.split(),
            "--model",
            str(model),
            "--prompt-file",
            prompt_file,
            "--seed",
            str(seed),
            "--trace-json-output",
            str(tmp_out),
            "--tools",
            "python",
            *args.extra_args.split(),
        ]
        ts = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            if proc.returncode == 0 and tmp_out.exists():
                tmp_out.replace(out)
                status = "ok"
            else:
                failures += 1
                status = f"FAIL rc={proc.returncode}: {proc.stderr.strip()[-300:]}"
        except subprocess.TimeoutExpired:
            failures += 1
            status = "TIMEOUT"
        finally:
            Path(prompt_file).unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
        el = time.time() - t0
        eta = el / (i + 1) * (len(todo) - i - 1)
        print(
            f"[{i + 1}/{len(todo)}] {b}/{q['id']} seed={seed} "
            f"{time.time() - ts:.1f}s {status} "
            f"| elapsed {el / 60:.1f}m eta {eta / 60:.1f}m",
            flush=True,
        )

    # Grade exactly the requested jobs; failed samples show up as `missing` and count as wrong.
    grade.grade(out_root, args.data_dir, benches, seeds, args.limit)
    if failures:
        print(f"{failures} sample(s) failed; rerun to retry them", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
