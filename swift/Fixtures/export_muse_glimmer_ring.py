# Copyright 2027 alexvresearch
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export a small, seeded Muse Glimmer ring bundle for SlidingRingPrefixCacheTests.

From the repository root, with project dependencies installed:
PYTHONPATH=python/src uv run --frozen python swift/Fixtures/export_muse_glimmer_ring.py /tmp/muse-glimmer-ring
Then run Swift tests with COREAI_TEST_RING_BUNDLE=/tmp/muse-glimmer-ring.
No model download is needed.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from coreai_models.export.bundle import _write_metadata
from coreai_models.export.macos import export_macos_model, _build_reference_inputs
from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM

torch.manual_seed(664)
torch.set_num_threads(4)
config = SimpleNamespace(
    hidden_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    intermediate_size=256,
    num_hidden_layers=8,
    vocab_size=1024,
    rms_norm_eps=1e-5,
    sliding_window=512,
    layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2,
    layer_rope_theta=[500000.0] * 8,
    qk_scale_factor=1.0,
    max_position_embeddings=8192,
)
options = SimpleNamespace(
    max_context_length=config.max_position_embeddings,
    compute_precision="float16",
    include_debug_info=False,
)
if len(sys.argv) != 2:
    raise SystemExit("pass an output directory")
out = Path(sys.argv[1]).resolve()
model = MuseGlimmerForCausalLM(config).eval().requires_grad_(False).half()
assert all(torch.isfinite(p).all() for p in model.parameters())
reference, dyn = _build_reference_inputs(
    model, config, torch.float16, config.max_position_embeddings
)
print({k: tuple(v.shape) for k, v in reference.items()})
print(dyn)
assert reference["sliding_k_cache"].shape == (6, 1, 2, 512, 32)
assert reference["global_k_cache"].shape[0] == 2
assert dyn["global_k_cache"][3].max == 8192
with torch.no_grad():
    check = model(**reference)
    assert check.shape == (1, reference["input_ids"].size(1), 1024)
    assert torch.isfinite(check).all() and check.std() > 0
    print("logits std", check.std().item())
program = export_macos_model(model, config, options)
out.mkdir(parents=True, exist_ok=True)
program.save_asset(out / "glimmer.aimodel")
_write_metadata(out, "seeded-muse-glimmer", config, "none", "glimmer")
file = out / "metadata.json"
doc = json.loads(file.read_text())
doc["language"]["embedded_tokenizer"] = False
file.write_text(json.dumps(doc, indent=2) + "\n")
print(file.read_text())
