# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Neural Engine GLiNER2 classifier (``models/ios/gliner2.py``) vs the macOS float32 model.

The macOS model is checked against Hugging Face's ``DebertaV2Model`` in
``test_macos_layers/test_gliner2.py``; here the iOS rewrite is compared with it on tiny random
configs, in float32 (only the GELU approximation differs) and float16. The last test runs the
real checkpoint in float16 on full 512-token rows when it is in the local Hugging Face cache.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import coreai_models.models.ios.gliner2 as ios_gliner2
from coreai_models.models.ios.gliner2 import (
    GLiNER2ClassifierForNeuralEngine,
    from_macos,
    relative_scores,
    skew_block_rows,
    skew_rows,
)
from coreai_models.models.macos.gliner2 import (
    DebertaV2EncoderConfig,
    GLiNER2Classifier,
    GLiNER2Config,
    skew,
)

VOCAB = 64
SLOTS = 6


def _config(buckets: int = 8, max_relative: int = 16, max_length: int = 32) -> GLiNER2Config:
    return GLiNER2Config(
        DebertaV2EncoderConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=max_length,
            position_buckets=buckets,
            max_relative_positions=max_relative,
        )
    )


def _macos(config: GLiNER2Config, seed: int = 0) -> GLiNER2Classifier:
    torch.manual_seed(seed)
    model = GLiNER2Classifier(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.1)
    return model


def _inputs(length: int, real: int, seed: int = 1) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (1, length), generator=generator, dtype=torch.int32)
    mask = torch.zeros(1, length, dtype=torch.int32)
    mask[0, :real] = 1
    positions = torch.randint(0, real, (1, SLOTS), generator=generator, dtype=torch.int32)
    positions[0, 0] = real - 1  # the last real token
    return ids, mask, positions


@pytest.mark.parametrize(
    ("buckets", "max_relative", "length", "real"),
    [(8, 16, 20, 17), (256, -1, 24, 24), (-1, 6, 12, 9), (8, 16, 2, 2)],
    ids=["log-buckets", "v3-defaults", "no-buckets", "two-tokens"],
)
def test_matches_macos(buckets, max_relative, length, real):
    """float32 within the GELU approximation's error, float16 within 1e-2."""
    mac = _macos(_config(buckets, max_relative))
    args = _inputs(length, real)
    with torch.no_grad():
        want = mac(*args)
        got32 = from_macos(mac, torch.float32)(*args)
        got16 = from_macos(mac, torch.float16)(*args)
    assert got16.dtype == got32.dtype == torch.float32
    torch.testing.assert_close(got32, want, atol=5e-4, rtol=0)
    torch.testing.assert_close(got16, want, atol=1e-2, rtol=0)


def test_blocked_realignment_matches(monkeypatch):
    """Rows realigned in (uneven) blocks give the same logits as one block."""
    mac = _macos(_config())
    ios = from_macos(mac, torch.float32)
    args = _inputs(23, 20)
    with torch.no_grad():
        whole = ios(*args)
        monkeypatch.setattr(ios_gliner2, "SKEW_BLOCK_ELEMENTS", 23 * 30)
        assert skew_block_rows(23) == 11  # blocks of 11, 11 and 1 rows
        blocked = ios(*args)
    torch.testing.assert_close(blocked, whole, atol=1e-6, rtol=0)


@pytest.mark.parametrize("limit", [10_000, 40, 1])
def test_relative_scores_definition(monkeypatch, limit):
    """``out[i, j] = x[i] . table[max_length - 1 + j - i]`` for every block size."""
    monkeypatch.setattr(ios_gliner2, "SKEW_BLOCK_ELEMENTS", limit)
    torch.manual_seed(0)
    length, max_length, heads, dim = 9, 12, 2, 3
    x = torch.randn(1, heads, length, dim)
    table = torch.randn(heads, dim, 2 * max_length - 1)
    got = relative_scores(x, table, max_length)
    i = torch.arange(length)[:, None]
    j = torch.arange(length)[None, :]
    columns = table[:, :, max_length - 1 + j - i]  # [heads, dim, L, L]
    want = torch.einsum("bhid,hdij->bhij", x, columns)
    torch.testing.assert_close(got, want)


def test_skew_rows_is_the_macos_skew_for_a_full_block():
    scores = torch.randn(2, 3, 7, 13)
    torch.testing.assert_close(skew_rows(scores, 7), skew(scores))


def test_skew_block_rows_fits_the_limit():
    """128 tokens stay one block; longer rows halve the block until it fits."""
    assert skew_block_rows(128) == 128
    for length in (256, 512):
        rows = skew_block_rows(length)
        assert rows < length and rows * (length + rows - 1) <= ios_gliner2.SKEW_BLOCK_ELEMENTS


def test_padding_does_not_change_real_tokens():
    """What padded positions hold does not change the logits of real labels."""
    ios = from_macos(_macos(_config()), torch.float32)
    ids, mask, positions = _inputs(24, 15)
    noisy = ids.clone()
    noisy[0, 15:] = torch.randint(1, VOCAB, (9,), dtype=torch.int32)
    with torch.no_grad():
        torch.testing.assert_close(ios(noisy, mask, positions), ios(ids, mask, positions))


def test_label_selection_is_a_gather():
    """The one-hot head equals the macOS model's gather of the states at the positions
    (duplicates included), and different positions give different logits."""
    mac = _macos(_config())
    ios = from_macos(mac, torch.float32)
    ids, mask, _ = _inputs(16, 16)
    positions = torch.tensor([[0, 15, 3, 3, 0, 7]], dtype=torch.int32)
    with torch.no_grad():
        got = ios(ids, mask, positions)
        want = mac(ids, mask, positions)
        again = ios(ids, mask, positions.flip(-1)).flip(-1)
    torch.testing.assert_close(got, want, atol=5e-4, rtol=0)
    torch.testing.assert_close(got, again)
    torch.testing.assert_close(got[0, 2], got[0, 3])
    for a, b in ((0, 1), (0, 2), (1, 5), (2, 5)):
        assert not torch.allclose(got[0, a], got[0, b], atol=1e-3), (a, b)


def test_from_macos_leaves_the_macos_model_unchanged():
    mac = _macos(_config())
    mac.encoder.to(torch.float16)
    mac.encoder.fold_relative_projections()
    before = {k: v.clone() for k, v in mac.state_dict().items()}
    folded = mac.encoder.encoder.layer[0].attention.self.pos_key.clone()
    from_macos(mac)
    after = mac.state_dict()
    assert all(
        torch.equal(before[k], after[k]) and before[k].dtype == after[k].dtype for k in before
    )
    assert torch.equal(mac.encoder.encoder.layer[0].attention.self.pos_key, folded)


@pytest.mark.parametrize("change", ["drop", "add"])
def test_from_macos_refuses_missing_and_unexpected_weights(monkeypatch, change):
    """Every parameter and buffer but the attention scales comes from the macOS model."""
    layer_norm = ios_gliner2._layer_norm

    def broken(norm):
        tensors = layer_norm(norm)
        if change == "drop":
            del tensors["bias"]
        else:
            tensors["extra"] = tensors["bias"]
        return tensors

    monkeypatch.setattr(ios_gliner2, "_layer_norm", broken)
    match = "lacks .*embedding_norm.bias" if change == "drop" else "unexpected .*norm.extra"
    with pytest.raises(RuntimeError, match=match):
        from_macos(_macos(_config()))


def test_from_macos_keeps_the_attention_scales():
    ios = from_macos(_macos(_config()), torch.float32)
    fresh = GLiNER2ClassifierForNeuralEngine(_config())
    scales = {k: v for k, v in ios.state_dict().items() if k.endswith(".sdpa._scale")}
    assert len(scales) == 2
    for key, value in scales.items():
        torch.testing.assert_close(value, fresh.state_dict()[key].float())


def test_large_activations_stay_finite_in_float16():
    """Hidden states far beyond float16's squaring range (|x| > 256) still normalize."""
    mac = _macos(_config())
    with torch.no_grad():
        for layer in mac.encoder.encoder.layer:
            layer.output.dense.bias[::7] += 3000.0
    args = _inputs(16, 12)
    with torch.no_grad():
        want = mac(*args)
        got = from_macos(mac, torch.float16)(*args)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, atol=5e-2, rtol=0)


def test_rejects_rows_longer_than_the_position_limit():
    ios = GLiNER2ClassifierForNeuralEngine(_config(max_length=8)).eval()
    with pytest.raises(ValueError, match="max_position_embeddings"):
        ios(*_inputs(9, 9))


def test_linears_are_1x1_convolutions():
    ios = GLiNER2ClassifierForNeuralEngine(_config())
    assert not any(isinstance(m, nn.Linear) for m in ios.modules())
    convs = [m for m in ios.modules() if isinstance(m, nn.Conv2d)]
    assert convs and all(m.kernel_size == (1, 1) for m in convs)


def test_real_checkpoint_full_length_rows_match_recorded_gliner2_outputs():
    """512-token rows through the float16 model: finite logits, the ``gliner2`` package's top and
    selected labels, and probabilities within 5e-3 of its float32 ones (measured 2.1e-3; the
    tolerance is justified in ``test_decision_gliner2.py``)."""
    from coreai_models.models.ios.gliner2 import load_gliner2_classifier_for_neural_engine
    from tests.test_model_units.test_export._gliner2_full_length import (
        cached_snapshot,
        check_full_length,
    )

    snapshot = cached_snapshot()
    model = load_gliner2_classifier_for_neural_engine(snapshot, torch.float16)
    check_full_length(model, snapshot, 5e-3)
