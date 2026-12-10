# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Stub llm-runner: writes a contract-shaped JSON answering 24; fails for prompts starting FAIL."""

import json
import sys
from pathlib import Path

a = sys.argv[1:]
out = Path(a[a.index("--trace-json-output") + 1])
seed = int(a[a.index("--seed") + 1])
q = Path(a[a.index("--prompt-file") + 1]).read_text()
assert "--hybrid-agent" not in a and "--model" in a
assert a[a.index("--tools") + 1] == "python"
if q.startswith("FAIL"):
    out.write_text("partial")  # a failed run must not leave this behind as a result
    sys.exit(1)
answer = "<answer>\\boxed{24}</answer>"
out.write_text(
    json.dumps(
        {
            "output": f"<think>{q}</think><latent>[16 latent steps]</latent>{answer}",
            "end_reason": "eos",
            "text_tokens": 10,
            "latent_steps": 16,
            "latent_spans": 1,
            "anchor_exits": 1,
            "forced_exits": 0,
            "python_calls": 0,
            "search_calls": 0,
            "tool_requests": 0,
            "generation_steps": 26,
            "wall_time_s": 0.1,
            "decode_steps_per_s": 260.0,
            "seed": seed,
        }
    )
)
