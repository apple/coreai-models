#!/usr/bin/env python3
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Render a HybridAgent trajectory with its latent spans read out as pseudo-text.

Each latent vector the runner fed back (``llm-runner --dump-latents``)
is mapped to its nearest input-embedding token by cosine similarity, the same readout
as Together's ``hybrid_agent/readout.py`` (MIT). The k-th ``<latent>[N latent steps]</latent>``
marker in the runner's ``output`` is replaced by the k-th span's pseudo-text.

    uv run python models/hybridagent/eval/latent_trace.py --json run.json \\
        --model exports/hybridagent-8b-4bit [--top-k 3] [--html trace.html]

The embedding table is read (memory-mapped) from the HF checkpoint at ``HF_REVISION``,
the hub ``main`` revision the ``hybridagent-8b-agentic`` preset was exported from.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer  # type: ignore[import-untyped]

DIM = 4096
HF_MODEL_ID = "togethercomputer/HybridAgent-8B-Agentic"
HF_REVISION = "13a5c61b1880d7bcc2fac2e28d478809722beb8f"
MARKER = re.compile(r"<latent>\[(\d+) latent steps\]</latent>")

MAGENTA, DIM_ON, CYAN, YELLOW, RESET = "\033[35m", "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def load_bank(weights: Path) -> torch.Tensor:
    """Unit-norm fp32 input-embedding table [V, D]."""
    with safe_open(str(weights), "pt") as f:
        table = f.get_tensor("model.embed_tokens.weight").float()
    return torch.nn.functional.normalize(table, dim=-1)


def load_latents(path: Path) -> torch.Tensor:
    raw = np.fromfile(path, dtype="<f2")
    if raw.size % DIM:
        sys.exit(f"{path}: {raw.size} float16 values is not a multiple of {DIM}")
    return torch.from_numpy(raw.reshape(-1, DIM).astype(np.float32))


def readout(
    latents: torch.Tensor, bank: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k cosine similarities and token ids per latent vector."""
    z = torch.nn.functional.normalize(latents, dim=-1)
    values, ids = [], []
    for chunk in z.split(256):
        v, i = (chunk @ bank.T).topk(top_k, dim=-1)
        values.append(v)
        ids.append(i)
    return torch.cat(values), torch.cat(ids)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--json", required=True, type=Path, help="llm-runner --trace-json-output file")
    ap.add_argument(
        "--latents", type=Path, help="--dump-latents file (default: the JSON's latent_dump)"
    )
    ap.add_argument(
        "--model", required=True, type=Path, help="Core AI bundle (its tokenizer/ is used)"
    )
    ap.add_argument(
        "--weights", type=Path, help="model.safetensors (default: HF checkpoint, pinned revision)"
    )
    ap.add_argument(
        "--top-k", type=int, default=3, help="alternatives listed per step in --steps / --html"
    )
    ap.add_argument(
        "--steps", action="store_true", help="also print a per-step table (top-k tokens + cosine)"
    )
    ap.add_argument(
        "--html", type=Path, help="write an HTML trace with hover top-k per latent token"
    )
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    run = json.loads(args.json.read_text())
    dump = args.latents or (Path(run["latent_dump"]) if run.get("latent_dump") else None)
    if dump is None or not dump.exists():
        sys.exit("no latent dump: rerun llm-runner with --dump-latents <path>")
    span_steps = run.get("latent_span_steps") or [int(n) for n in MARKER.findall(run["output"])]
    span_exits = run.get("latent_span_exits") or ["?"] * len(span_steps)

    latents = load_latents(dump)
    if latents.shape[0] != sum(span_steps):
        sys.exit(f"dump has {latents.shape[0]} vectors but spans sum to {sum(span_steps)}")
    tok = Tokenizer.from_file(str(args.model / "tokenizer" / "tokenizer.json"))
    weights = args.weights or Path(
        hf_hub_download(HF_MODEL_ID, "model.safetensors", revision=HF_REVISION)
    )
    values, ids = readout(latents, load_bank(weights), max(1, args.top_k))
    pieces = [tok.decode([int(i)]) for i in ids[:, 0]]

    color = not args.no_color and sys.stdout.isatty()
    spans, offset = [], 0
    for n, exit_kind in zip(span_steps, span_exits, strict=True):
        spans.append({"steps": n, "exit": exit_kind, "rows": range(offset, offset + n)})
        offset += n

    out, k = [], 0

    def substitute(m: re.Match) -> str:
        nonlocal k
        span = spans[k]
        k += 1
        text = "".join(pieces[r] for r in span["rows"])
        if color:
            return f"{MAGENTA}<latent {span['steps']}·{span['exit']}>{text}</latent>{RESET}"
        return f"<latent {span['steps']}·{span['exit']}>{text}</latent>"

    out.append(MARKER.sub(substitute, run["output"]))
    print(out[0])

    cos_top1 = values[:, 0]
    print()
    hdr = f"{CYAN}summary{RESET}" if color else "summary"
    print(
        f"{hdr}: end={run.get('end_reason')} text_tokens={run.get('text_tokens')} "
        f"latent_steps={run.get('latent_steps')} spans={len(spans)} "
        f"anchor/forced={run.get('anchor_exits')}/{run.get('forced_exits')} "
        f"tools={run.get('tool_requests')} steps/s={run.get('decode_steps_per_s', 0):.1f}"
    )
    print(
        f"readout cosine to nearest token: mean {cos_top1.mean():.3f}, "
        f"min {cos_top1.min():.3f}, max {cos_top1.max():.3f}  (1.0 = exactly a token embedding)"
    )
    for s_i, span in enumerate(spans):
        rows = list(span["rows"])
        c = cos_top1[rows]
        print(
            f"  span {s_i}: {span['steps']:>3} steps, exit {span['exit']:<9} "
            f"cos mean {c.mean():.3f}, {len(set(int(ids[r, 0]) for r in rows))} distinct tokens"
        )

    if args.steps:
        print()
        for s_i, span in enumerate(spans):
            print(f"{YELLOW if color else ''}span {s_i}{RESET if color else ''}")
            for r in span["rows"]:
                alts = "  ".join(
                    f"{tok.decode([int(i)])!r} {v:.2f}"
                    for v, i in zip(values[r], ids[r], strict=True)
                )
                print(f"  {r - span['rows'].start:>3}  {alts}")

    if args.html:
        args.html.write_text(render_html(run, spans, values, ids, tok))
        print(f"\nwrote {args.html}")


def render_html(
    run: dict, spans: list[dict], values: torch.Tensor, ids: torch.Tensor, tok: Tokenizer
) -> str:
    k = 0

    def substitute(m: re.Match) -> str:
        nonlocal k
        span = spans[k]
        k += 1
        cells = []
        for r in span["rows"]:
            alts = " | ".join(
                f"{tok.decode([int(i)])!r} {v:.2f}" for v, i in zip(values[r], ids[r], strict=True)
            )
            cos = float(values[r, 0])
            cells.append(
                f'<span class="t" style="opacity:{0.35 + 0.65 * max(0.0, cos):.2f}" '
                f'title="{html.escape(alts)}">{html.escape(tok.decode([int(ids[r, 0])]))}</span>'
            )
        return (
            f'<span class="lat"><b>&lt;latent {span["steps"]}·{span["exit"]}&gt;</b>'
            f"{''.join(cells)}<b>&lt;/latent&gt;</b></span>"
        )

    parts, last = [], 0
    for m in MARKER.finditer(run["output"]):
        parts.append(html.escape(run["output"][last : m.start()]))
        parts.append(substitute(m))
        last = m.end()
    parts.append(html.escape(run["output"][last:]))
    return (
        "<!doctype html><meta charset=utf-8><title>HybridAgent latent trace</title>"
        "<style>body{font:14px/1.6 ui-monospace,Menlo,monospace;max-width:1000px;margin:24px auto;"
        "white-space:pre-wrap;background:#111;color:#ddd}.lat{background:#2a1838;color:#e6b3ff;"
        "border-radius:4px}.t:hover{background:#5a2d7a}b{color:#c39bd3}</style>"
        f"<p style='color:#888'>end={run.get('end_reason')} · "
        f"latent steps {run.get('latent_steps')} · "
        f"text tokens {run.get('text_tokens')} · hover a latent token for top-k alternatives; "
        "fainter = further from any token embedding</p>" + "".join(parts)
    )


if __name__ == "__main__":
    main()
