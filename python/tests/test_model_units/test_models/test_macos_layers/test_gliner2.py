# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the GLiNER2 classification model (``coreai_models.models.macos.gliner2``).

The encoder is compared with Hugging Face's ``DebertaV2Model`` on tiny random configs (with and
without log-bucketed positions, with right padding), and the classifier with that encoder plus a
reference GLiNER2 head applied at the label positions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import DebertaV2Config, DebertaV2Model
from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position

from coreai_models.models.macos.gliner2 import (
    DebertaV2Encoder,
    DebertaV2EncoderConfig,
    GLiNER2Classifier,
    GLiNER2Config,
    load_gliner2_classifier,
    relative_index,
    skew,
)

VOCAB = 64


def _hf_config(position_buckets: int = 8, max_relative_positions: int = 16) -> DebertaV2Config:
    """A tiny DeBERTa-v3-style config; buckets of 8 put most offsets of a 20-token row in the
    log range."""
    return DebertaV2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        position_buckets=position_buckets,
        max_relative_positions=max_relative_positions,
        pos_att_type=["p2c", "c2p"],
        share_att_key=True,
        norm_rel_ebd="layer_norm",
        position_biased_input=False,
        type_vocab_size=0,
        layer_norm_eps=1e-7,
        hidden_act="gelu",
        pad_token_id=0,
    )


def _hf_encoder(config: DebertaV2Config) -> DebertaV2Model:
    torch.manual_seed(0)
    model = DebertaV2Model(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.1)
    return model


def _ours(hf: DebertaV2Model) -> DebertaV2Encoder:
    encoder = DebertaV2Encoder(DebertaV2EncoderConfig.from_dict(hf.config.to_dict())).eval()
    encoder.load_state_dict(hf.state_dict(), strict=False)
    return encoder


def _rows(length: int, real: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, VOCAB, (len(real), length), generator=generator)
    mask = torch.zeros(len(real), length, dtype=torch.int32)
    for row, n in enumerate(real):
        mask[row, :n] = 1
    return ids.to(torch.int32), mask


@pytest.mark.parametrize(
    ("buckets", "max_relative", "length"),
    [(8, 16, 20), (256, -1, 24), (-1, 6, 12), (8, 16, 2)],
    ids=["log-buckets", "v3-defaults", "no-buckets", "two-tokens"],
)
def test_encoder_matches_hugging_face(buckets, max_relative, length):
    """Real tokens match Hugging Face on right-padded rows, before and after folding."""
    hf = _hf_encoder(_hf_config(buckets, max_relative))
    ours = _ours(hf)
    ids, mask = _rows(length, (length, max(1, length - 3)))
    real = mask.bool()
    with torch.no_grad():
        want = hf(input_ids=ids.long(), attention_mask=mask).last_hidden_state
        got = ours(ids, mask)
        ours.fold_relative_projections()
        folded = ours(ids, mask)
    torch.testing.assert_close(got[real], want[real], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(folded[real], want[real], atol=1e-5, rtol=1e-5)


def test_padding_does_not_change_real_tokens():
    """A row padded to a longer length gives the same states for its real tokens."""
    ours = _ours(_hf_encoder(_hf_config()))
    ids, mask = _rows(24, (17,))
    with torch.no_grad():
        short = ours(ids[:, :17], mask[:, :17])
        padded = ours(ids, mask)
    torch.testing.assert_close(padded[:, :17], short, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("length", [2, 5, 40])
def test_relative_index_matches_hugging_face_buckets(length):
    """``skew`` of the ``relative_index`` tables gives Hugging Face's c2p and p2c gather indices:
    row ``i`` attends key ``j`` through ``c2p[i, j]``, and key row ``j`` meets query ``i`` through
    ``p2c[j, i]``."""
    config = DebertaV2EncoderConfig.from_dict(_hf_config().to_dict())
    span = config.attention_span
    probe = torch.zeros(1, length, 1)
    relative = build_relative_position(probe, probe, bucket_size=8, max_position=16)[0]
    for flip, want in (
        (True, torch.clamp(relative + span, 0, 2 * span - 1)),
        (False, torch.clamp(-relative + span, 0, 2 * span - 1)),
    ):
        table = relative_index(length, config, flip=flip).expand(length, -1)
        assert torch.equal(skew(table.unsqueeze(0).float())[0].long(), want), flip


def test_skew_realigns_offsets():
    length = 6
    offsets = torch.arange(2 * length - 1).expand(3, length, -1).float()
    got = skew(offsets)
    i = torch.arange(length).reshape(-1, 1)
    j = torch.arange(length).reshape(1, -1)
    assert torch.equal(got[0].long(), j - i + length - 1)
    with pytest.raises(ValueError, match="2L - 1"):
        skew(torch.zeros(4, 4))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"share_att_key": False}, "share_att_key"),
        ({"pos_att_type": "c2p"}, "pos_att_type"),
        ({"position_biased_input": True}, "absolute position"),
        ({"conv_kernel_size": 3}, "convolution"),
        ({"hidden_act": "relu"}, "hidden_act"),
    ],
)
def test_encoder_config_rejects_unsupported_settings(override, message):
    with pytest.raises(ValueError, match=message):
        DebertaV2EncoderConfig.from_dict({**_hf_config().to_dict(), **override})


def _reference_head(hidden_size: int) -> nn.Sequential:
    torch.manual_seed(2)
    head = nn.Sequential(
        nn.Linear(hidden_size, 2 * hidden_size), nn.ReLU(), nn.Linear(2 * hidden_size, 1)
    )
    with torch.no_grad():
        for param in head.parameters():
            param.normal_(std=0.2)
    return head


def _snapshot(root: Path, hf: DebertaV2Model, head: nn.Sequential) -> Path:
    """A GLiNER2-style snapshot: ``config.json`` with ``encoder_config`` and a checkpoint with
    ``encoder.*``, ``classifier.*`` and an unused span head."""
    root.mkdir(parents=True, exist_ok=True)
    encoder_config = {**hf.config.to_dict(), "model_type": "deberta-v2"}
    config = {
        "model_type": "gliner2",
        "architecture": "span",
        "token_pooling": "first",
        "encoder_config": encoder_config,
    }
    (root / "config.json").write_text(json.dumps(config))
    tensors = {f"encoder.{k}": v for k, v in hf.state_dict().items() if "position_ids" not in k}
    tensors |= {f"classifier.{k}": v for k, v in head.state_dict().items()}
    tensors["span_rep.out_project.weight"] = torch.zeros(2, 2)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(root / "model.safetensors"))
    return root


def test_classifier_matches_reference_head(tmp_path):
    """Loaded from a snapshot, the classifier returns the reference head's logit at each label
    position of each row, in float32."""
    hf = _hf_encoder(_hf_config())
    head = _reference_head(32)
    model = load_gliner2_classifier(_snapshot(tmp_path, hf, head))
    ids, mask = _rows(20, (20, 14))
    positions = torch.tensor([[1, 5, 9], [2, 3, 13]], dtype=torch.int32)
    with torch.no_grad():
        hidden = hf(input_ids=ids.long(), attention_mask=mask).last_hidden_state
        want = torch.stack(
            [head(hidden[row, positions[row].long()]).squeeze(-1) for row in range(2)]
        )
        got = model(ids, mask, positions)
    assert got.dtype == torch.float32 and got.shape == (2, 3)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_float16_encoder_keeps_a_float32_head(tmp_path):
    """The float16 encoder feeds a float32 head and stays within 1e-2 of float32 logits, on a
    full row and on a right-padded row whose masked keys get float16's most negative bias."""
    hf = _hf_encoder(_hf_config())
    snapshot = _snapshot(tmp_path, hf, _reference_head(32))
    model = load_gliner2_classifier(snapshot, dtype=torch.float16)
    reference = load_gliner2_classifier(snapshot)
    assert model.encoder.embeddings.word_embeddings.weight.dtype == torch.float16
    assert model.encoder.encoder.layer[0].attention.self.pos_key.dtype == torch.float16
    assert model.classifier[0].weight.dtype == torch.float32
    ids, mask = _rows(20, (20, 13))
    positions = torch.tensor([[0, 4, 11, 19], [0, 4, 9, 12]], dtype=torch.int32)
    with torch.no_grad():
        logits = model(ids, mask, positions)
        want = reference(ids, mask, positions)
        padded = model(ids[1:, :13], mask[1:, :13], positions[1:])
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, want, atol=1e-2, rtol=1e-2)
    # The padded row's labels match the same row without padding.
    torch.testing.assert_close(logits[1:], padded, atol=1e-2, rtol=1e-2)


def test_config_rejects_other_checkpoints(tmp_path):
    hf = _hf_encoder(_hf_config())
    snapshot = _snapshot(tmp_path, hf, _reference_head(32))
    config = json.loads((snapshot / "config.json").read_text())
    (snapshot / "config.json").write_text(json.dumps({**config, "token_pooling": "mean"}))
    with pytest.raises(ValueError, match="token_pooling"):
        GLiNER2Config.from_pretrained(snapshot)


def test_missing_weights_are_reported(tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    hf = _hf_encoder(_hf_config())
    _snapshot(snapshot, hf, _reference_head(32))
    save_file(
        {"encoder.embeddings.word_embeddings.weight": torch.zeros(VOCAB, 32)},
        str(snapshot / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="lacks"):
        load_gliner2_classifier(snapshot)


def test_classifier_module_names_match_the_checkpoint():
    """State-dict keys are the GLiNER2 checkpoint's ``encoder.*`` and ``classifier.*`` keys."""
    config = GLiNER2Config(encoder=DebertaV2EncoderConfig.from_dict(_hf_config().to_dict()))
    keys = set(GLiNER2Classifier(config).state_dict())
    hf_keys = {f"encoder.{k}" for k in DebertaV2Model(_hf_config()).state_dict()}
    hf_keys = {k for k in hf_keys if "position_ids" not in k}
    head = {"classifier.0.weight", "classifier.0.bias", "classifier.2.weight", "classifier.2.bias"}
    assert keys == hf_keys | head
