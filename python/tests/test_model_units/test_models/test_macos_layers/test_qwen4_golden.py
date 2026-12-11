# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Golden logits: the macOS Qwen4 against the transformers ``qwen4_moe`` reference.

``data/qwen4_tiny_golden.safetensors`` holds the reference's float32 logits for
``GOLDEN_INPUT_IDS`` on the tiny checkpoint that ``make_qwen4_golden.build_golden_checkpoint``
writes, with that checkpoint's digest and the reference's versions. How it is made is in
``make_qwen4_golden.py``. The checkpoint is loaded with the loader the export uses, so the
layout is checked against the reference's rather than a hand-written inverse.
"""

import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM

from .._tiny_qwen4 import HF_STATE_DICT_PREFIX, tiny_qwen4_config
from ..make_qwen4_golden import (
    FIXTURE,
    GOLDEN_INPUT_IDS,
    build_golden_checkpoint,
    checkpoint_sha256,
)

#: Eager float32 against the reference's float32 logits.
ATOL = 1e-4
RTOL = 1e-4


def _fixture() -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    assert FIXTURE.is_file(), f"{FIXTURE} is missing; see make_qwen4_golden.py"
    with safe_open(str(FIXTURE), "pt") as f:
        names = f.keys()
        return dict(f.metadata()), {name: f.get_tensor(name) for name in names}


def test_checkpoint_is_the_one_the_fixture_was_computed_from(tmp_path):
    meta, _ = _fixture()
    build_golden_checkpoint(tmp_path / "checkpoint", seed=int(meta["seed"]))
    tensors = load_file(str(tmp_path / "checkpoint" / "model.safetensors"))
    assert checkpoint_sha256(tensors) == meta["checkpoint_sha256"]


def test_ngram_constants_match_the_reference():
    """The hash constants the loader derives equal the reference's (its buffers, which the
    reference derives from the config and which the checkpoint does not carry)."""
    meta, _ = _fixture()
    emb = Qwen4ForCausalLM(tiny_qwen4_config(), model_device="meta").ngram_embedding()
    assert emb.multipliers == json.loads(meta["reference_ngram_layer_multipliers"])
    assert emb.head_vocab_sizes == json.loads(meta["reference_ngram_head_vocab_sizes"])


def test_eager_logits_match_the_reference(tmp_path):
    meta, tensors = _fixture()
    checkpoint = tmp_path / "checkpoint"
    build_golden_checkpoint(checkpoint, seed=int(meta["seed"]))
    model = Qwen4ForCausalLM.from_hf_memory_efficient(
        str(checkpoint),
        mmap_path=str(tmp_path / "layers"),
        target_dtype=torch.float32,
        hf_state_dict_prefix=HF_STATE_DICT_PREFIX,
        hf_config_attr="text_config",
    )
    model.eval()
    ids = tensors["input_ids"]
    assert ids.tolist() == GOLDEN_INPUT_IDS
    rows = []
    with torch.no_grad():
        for row in ids:
            state = model.new_eager_state(
                dtype=torch.float32, device="cpu", max_seq_len=ids.shape[1]
            )
            rows.append(model.eager_step(row[None], state)[0])
    torch.testing.assert_close(torch.stack(rows), tensors["logits"], atol=ATOL, rtol=RTOL)
