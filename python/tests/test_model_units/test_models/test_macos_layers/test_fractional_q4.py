# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``fractional_q4`` import, eager: unpacking, dequantization and the Core AI buffers against the
published spec, and the Muse Glimmer loader against a dense model over a window-wrapping prompt."""

from __future__ import annotations

import pytest
import torch

from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.primitives.macos.fractional_q4 import (
    FRACTIONAL_Q4_GROUP_SIZE,
    FractionalQ4Embedding,
    FractionalQ4Linear,
    fractional_q4_buffers,
    unpack_fractional_q4,
)

from .._tiny_muse_glimmer import (
    dense_reference_model,
    dequantize_fractional_q4,
    load_int4_model,
    muse_caches,
    pack_nibbles,
    quantize_fractional_q4,
    run_schedule_eager,
    save_tiny_int4_checkpoint,
    spec_unpack,
    swift_schedule,
    tiny_int4_config,
    use_local_checkpoints,
)


def _weight(rows: int = 8, cols: int = 512) -> torch.Tensor:
    weight = torch.randn(rows, cols, generator=torch.Generator().manual_seed(0)) * 0.05
    weight[0, :256] = 0.0  # span == 0 at zero
    weight[1, 256:] = -0.03  # span == 0 at a constant
    weight[2, :256] = weight[2, :256].abs() + 1.0  # all positive: a large fractional offset
    return weight


def test_unpack_follows_the_published_nibble_order():
    assert unpack_fractional_q4(torch.tensor([[0xA3]], dtype=torch.uint8)).tolist() == [[3, 10]]
    q = torch.randint(0, 16, (5, 512), dtype=torch.uint8)
    assert torch.equal(unpack_fractional_q4(pack_nibbles(q)), q)


def test_dequantize_is_the_spec_formula():
    """``(q + offset) * scale``, one scale and offset per 256 weights along K."""
    weight = _weight()
    packed, scale, offset = quantize_fractional_q4(weight)
    rows, cols = weight.shape
    q = spec_unpack(packed).float().view(rows, cols // 256, 256)
    spec = ((q + offset.float()[..., None]) * scale.float()[..., None]).view(rows, cols)
    assert torch.equal(dequantize_fractional_q4(packed, scale, offset), spec.to(torch.bfloat16))
    assert torch.equal(dequantize_fractional_q4(packed, scale, offset, torch.float32), spec)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_buffers_dequantize_to_the_trained_weights(dtype):
    """float32 is exact; float16 is within three float16 roundings (product, minval, sum) of the
    trained bfloat16 weight."""
    packed, scale, offset = quantize_fractional_q4(_weight(rows=64, cols=1024))
    layer = FractionalQ4Linear(1024, 64, dtype=dtype)
    buffers = fractional_q4_buffers(packed, scale, offset, dtype)
    layer.load_state_dict(dict(zip(("quantized_data", "scale", "minval"), buffers, strict=True)))
    weight = layer.dequantized_weight().float()
    if dtype == torch.float32:
        exact = dequantize_fractional_q4(packed, scale, offset, torch.float32)
        torch.testing.assert_close(weight, exact, rtol=1e-6, atol=1e-7)
    else:
        trained = dequantize_fractional_q4(packed, scale, offset).float()
        minval = (offset.float() * scale.float()).repeat_interleave(FRACTIONAL_Q4_GROUP_SIZE, dim=1)
        bound = 2.0**-10 * minval.abs() + 2.0**-8 * trained.abs() + 2.0**-24
        assert ((weight - trained).abs() <= bound).all()


def test_buffers_refuse_a_malformed_module():
    packed, scale, offset = quantize_fractional_q4(_weight())
    with pytest.raises(ValueError, match="weight_scale must be float16"):
        fractional_q4_buffers(packed, scale[:, :1], offset, torch.float16)
    with pytest.raises(ValueError, match="multiple of the 256-weight group"):
        fractional_q4_buffers(packed[:, :100], scale[:, :1], offset[:, :1], torch.float16)


def test_buffers_accept_an_all_zero_scale_and_refuse_a_negative_one():
    packed, scale, offset = quantize_fractional_q4(_weight())
    _, zero_scale, zero_minval = fractional_q4_buffers(packed, scale * 0, offset, torch.float16)
    assert not zero_scale.any() and not zero_minval.any()  # (q + offset) * 0 dequantizes to 0
    with pytest.raises(ValueError, match="finite and non-negative"):
        fractional_q4_buffers(packed, -scale, offset, torch.float16)


def test_loader_imports_the_codes_and_matches_the_dense_model(tmp_path, monkeypatch):
    """The float32 import against plain Linear weights holding the exact products, over a prompt
    of 2 * window + 1 tokens (the 32-key ring wraps twice) and three decode steps after it."""
    config = tiny_int4_config()
    tensors = save_tiny_int4_checkpoint(tmp_path, config)
    model = load_int4_model(tmp_path, monkeypatch, torch.float32)
    imported = [
        m for m in model.modules() if isinstance(m, (FractionalQ4Linear, FractionalQ4Embedding))
    ]
    assert len(imported) == 2 + 8 * config.num_hidden_layers
    assert not any("vision" in name for name in model.state_dict())

    steps = swift_schedule([(2 * config.sliding_window + 1, 3)], ring=config.sliding_window)
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, config.vocab_size, (1, steps[-1].end), generator=generator).int()
    dense = dense_reference_model(tensors, config, torch.float32)
    got, want = (
        run_schedule_eager(
            m, ids, steps, muse_caches(m, config, config.max_position_embeddings, torch.float32)
        )
        for m in (model, dense)
    )
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_loader_maps_its_weights_from_mmap_path(tmp_path, monkeypatch):
    """With an mmap_path every loaded tensor is a view of a file the loader wrote there (an
    external, non-resizable storage), equal to the tensor a load without it gives."""
    config = tiny_int4_config()
    save_tiny_int4_checkpoint(tmp_path / "ckpt", config)
    use_local_checkpoints(monkeypatch)
    kwargs = {"target_dtype": torch.float32, "checkpoint_quantization": "fractional_q4"}
    in_ram = MuseGlimmerForCausalLM.from_hf_memory_efficient(str(tmp_path / "ckpt"), **kwargs)
    mapped = MuseGlimmerForCausalLM.from_hf_memory_efficient(
        str(tmp_path / "ckpt"), mmap_path=str(tmp_path / "mmap"), **kwargs
    )
    layers = config.num_hidden_layers
    assert sorted(f.name for f in (tmp_path / "mmap").iterdir()) == sorted(
        ["shared.safetensors"] + [f"layer_{i}.safetensors" for i in range(layers)]
    )
    expected = in_ram.state_dict()
    for name, tensor in mapped.state_dict().items():
        assert torch.equal(tensor, expected[name]), name
        if "qk_norm" not in name:  # not in the checkpoint: initialized to ones
            assert not tensor.untyped_storage().resizable(), name
