# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Write the reference example questions as {"id","question","answer"} JSONL under data/."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: The five example questions of togethercomputer/HybridAgent (MIT), at the pinned commit.
EXAMPLES_URL = (
    "https://raw.githubusercontent.com/togethercomputer/HybridAgent/"
    "1b41ceb/examples/questions.jsonl"
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    ap.add_argument("--examples", help="local questions.jsonl (default: download EXAMPLES_URL)")
    args = ap.parse_args()
    rows = []
    if args.examples:
        text = Path(args.examples).read_text()
    else:
        with urllib.request.urlopen(EXAMPLES_URL, timeout=60) as resp:
            text = resp.read().decode()
    for line in text.splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"id": str(r["id"]), "question": r["question"], "answer": str(r["answer"])})
    write_jsonl(args.out_dir / "examples.jsonl", rows)


if __name__ == "__main__":
    main()
