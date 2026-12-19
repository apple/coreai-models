# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``fractional_q4`` import, eager: unpacking, the dequantization formula, the Core AI buffers and
the Muse Glimmer loader, against the published spec, on synthetic tensors."""

from __future__ import annotations

import pytest
import torch

from coreai_models.primitives.macos.fractional_q4 import (
    FRACTIONAL_Q4_GROUP_SIZE,
    FractionalQ4Embedding,
    FractionalQ4Linear,
    dequantize_fractional_q4,
    fractional_q4_buffers,
    unpack_fractional_q4,
)

from .._tiny_muse_glimmer_int4 import (
    dense_reference_model,
    load_int4_model,
    pack_nibbles,
    quantize_fractional_q4,
    run_eager,
    save_tiny_int4_checkpoint,
    spec_unpack,
    tiny_text_config,
)


def _weight(rows: int = 8, cols: int = 512, seed: int = 0) -> torch.Tensor:
    weight = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.05
    weight[0, :256] = 0.0  # span == 0 at zero
    weight[1, 256:] = -0.03  # span == 0 at a constant
    weight[2, :256] = weight[2, :256].abs() + 1.0  # all positive: a large fractional offset
    return weight


def _linear(packed, scale, offset, dtype, block_size=FRACTIONAL_Q4_GROUP_SIZE):
    rows, cols = packed.shape[0], 2 * packed.shape[1]
    layer = FractionalQ4Linear(cols, rows, block_size=block_size, dtype=dtype)
    codes, block_scale, minval = fractional_q4_buffers(packed, scale, offset, dtype, block_size)
    layer.load_state_dict({"quantized_data": codes, "scale": block_scale, "minval": minval})
    return layer


def _float16_bound(packed, scale, offset) -> torch.Tensor:
    """How far float16 ``scale * q + minval`` may sit from the trained bfloat16 weight: three
    float16 roundings (product, ``minval``, sum) plus the bfloat16 rounding of the reference."""
    trained = dequantize_fractional_q4(packed, scale, offset).float()
    minval = (offset.float() * scale.float()).repeat_interleave(FRACTIONAL_Q4_GROUP_SIZE, dim=1)
    return 2.0**-10 * minval.abs() + 2.0**-8 * trained.abs() + 2.0**-24


def test_unpack_follows_the_published_nibble_order():
    assert unpack_fractional_q4(torch.tensor([[0xA3]], dtype=torch.uint8)).tolist() == [[3, 10]]
    q = torch.randint(0, 16, (5, 512), dtype=torch.uint8)
    packed = pack_nibbles(q)
    assert torch.equal(unpack_fractional_q4(packed), q)
    assert torch.equal(unpack_fractional_q4(packed), spec_unpack(packed))


def test_dequantize_is_the_spec_formula():
    weight = _weight()
    packed, scale, offset = quantize_fractional_q4(weight)
    rows, cols = weight.shape
    q = spec_unpack(packed).float().view(rows, cols // 256, 256)
    spec = ((q + offset.float()[..., None]) * scale.float()[..., None]).view(rows, cols)
    assert torch.equal(dequantize_fractional_q4(packed, scale, offset), spec.to(torch.bfloat16))
    assert torch.equal(dequantize_fractional_q4(packed, scale, offset, torch.float32), spec)
    # span == 0 at zero: scale 2^-24, offset 0, exact zeros.
    assert scale[0, 0].item() == 2.0**-24 and offset[0, 0].item() == 0.0
    assert torch.equal(spec[0, :256], torch.zeros(256))
    # span == 0 at a constant: every code 0, the constant carried by the offset
    # (fp16(low / fp16 scale), about -15 here: the fp16 scale is not exactly 0.03 / 15).
    expected_offset = (torch.tensor(-0.03) / scale[1, 1].float()).half()
    assert offset[1, 1].item() == expected_offset.item()
    assert torch.equal(spec_unpack(packed)[1, 256:], torch.zeros(256, dtype=torch.uint8))
    torch.testing.assert_close(spec[1, 256:], torch.full((256,), -0.03), rtol=1e-3, atol=0)


def test_float32_buffers_carry_the_codes_and_an_exact_minval():
    packed, scale, offset = quantize_fractional_q4(_weight())
    codes, block_scale, minval = fractional_q4_buffers(packed, scale, offset, torch.float32)
    assert torch.equal(codes, unpack_fractional_q4(packed))
    assert torch.equal(block_scale, scale.float())
    assert torch.equal(minval, offset.float() * scale.float())
    weight = _linear(packed, scale, offset, torch.float32).dequantized_weight()
    exact = dequantize_fractional_q4(packed, scale, offset, torch.float32)
    torch.testing.assert_close(weight, exact, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("block_size", [128, 64, 32])
def test_sub_blocks_dequantize_identically(dtype, block_size):
    packed, scale, offset = quantize_fractional_q4(_weight())
    whole = _linear(packed, scale, offset, dtype).dequantized_weight()
    split = _linear(packed, scale, offset, dtype, block_size).dequantized_weight()
    assert torch.equal(split, whole)


def test_float16_weights_stay_close_to_the_trained_weights():
    """Within float16 rounding everywhere, and within a twentieth of a quantization step where
    the group straddles zero (re-quantizing would move a weight by up to half a step)."""
    packed, scale, offset = quantize_fractional_q4(_weight(rows=64, cols=1024))
    weight = _linear(packed, scale, offset, torch.float16).dequantized_weight().float()
    trained = dequantize_fractional_q4(packed, scale, offset).float()
    assert ((weight - trained).abs() <= _float16_bound(packed, scale, offset)).all()
    step = scale.float().repeat_interleave(FRACTIONAL_Q4_GROUP_SIZE, dim=1)
    assert ((weight - trained).abs()[3:] <= 0.05 * step[3:]).all()


def test_embedding_gathers_dequantized_rows():
    packed, scale, offset = quantize_fractional_q4(_weight())
    codes, block_scale, minval = fractional_q4_buffers(packed, scale, offset, torch.float32)
    embedding = FractionalQ4Embedding(8, 512, dtype=torch.float32)
    embedding.load_state_dict({"quantized_data": codes, "scale": block_scale, "minval": minval})
    ids = torch.tensor([[3, 0, 7]], dtype=torch.int32)
    assert torch.equal(embedding(ids), embedding.dequantized_weight()[ids.long()])


def test_buffers_refuse_what_cannot_be_exported_exactly():
    packed, scale, offset = quantize_fractional_q4(_weight())
    with pytest.raises(ValueError, match="float16 or float32"):
        fractional_q4_buffers(packed, scale, offset, torch.bfloat16)
    with pytest.raises(ValueError, match="block_size must divide"):
        fractional_q4_buffers(packed, scale, offset, torch.float16, block_size=48)
    with pytest.raises(ValueError, match="weight_scale must be float16"):
        fractional_q4_buffers(packed, scale[:, :1], offset, torch.float16)
    with pytest.raises(ValueError, match="multiple of the 256-weight group"):
        fractional_q4_buffers(packed[:, :100], scale[:, :1], offset[:, :1], torch.float16)


def test_loader_imports_the_stored_codes(tmp_path, monkeypatch):
    tensors = save_tiny_int4_checkpoint(tmp_path)
    model = load_int4_model(tmp_path, monkeypatch, torch.float32)
    imported = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (FractionalQ4Linear, FractionalQ4Embedding))
    }
    assert len(imported) == 2 + 8 * tiny_text_config()["num_hidden_layers"]
    assert not [
        n for n, m in model.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Embedding))
    ]
    for name, module in imported.items():
        key = name.replace("model.", "model.language_model.", 1) if name != "lm_head" else name
        assert torch.equal(pack_nibbles(module.quantized_data), tensors[f"{key}.weight_packed"])
        scale, offset = tensors[f"{key}.weight_scale"], tensors[f"{key}.weight_offset"]
        assert torch.equal(module.scale, scale.float())
        assert torch.equal(module.minval, offset.float() * scale.float())
    assert not any("vision" in name for name in model.state_dict())


def test_int4_model_matches_the_float32_dense_model(tmp_path, monkeypatch):
    """float32 import against plain float32 Linear weights holding the exact products, over
    three prefill chunks past the 32-token sliding window and one decode step."""
    tensors = save_tiny_int4_checkpoint(tmp_path)
    text = tiny_text_config()
    window = text["sliding_window"]
    ids = torch.randint(
        1,
        text["vocab_size"],
        (1, 3 * window + 1),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(0),
    )
    imported = run_eager(
        load_int4_model(tmp_path, monkeypatch, torch.float32), ids, torch.float32, window
    )
    dense = run_eager(
        dense_reference_model(tensors, text, torch.float32), ids, torch.float32, window
    )
    assert torch.isfinite(imported).all()
    torch.testing.assert_close(imported, dense, rtol=1e-4, atol=1e-4)
