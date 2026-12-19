# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""``fractional_q4`` import, eager: unpacking, dequantization and the Core AI buffers against the
published spec, and the Muse Glimmer loader against a dense model past 2048 positions."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
from coreai_models.primitives.macos.fractional_q4 import (
    FRACTIONAL_Q4_GROUP_SIZE,
    FractionalQ4Embedding,
    FractionalQ4Linear,
    dequantize_fractional_q4,
    fractional_q4_buffers,
    unpack_fractional_q4,
)

from .._tiny_muse_glimmer import (
    PREFIX,
    dense_reference_model,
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
    trained bfloat16 weight. A 32-weight block repeats its group's scale and minval."""
    packed, scale, offset = quantize_fractional_q4(_weight(rows=64, cols=1024))
    weights = {}
    for block_size in (FRACTIONAL_Q4_GROUP_SIZE, 32):
        layer = FractionalQ4Linear(1024, 64, block_size=block_size, dtype=dtype)
        buffers = fractional_q4_buffers(packed, scale, offset, dtype, block_size)
        layer.load_state_dict(
            dict(zip(("quantized_data", "scale", "minval"), buffers, strict=True))
        )
        weights[block_size] = layer.dequantized_weight().float()
    assert torch.equal(weights[32], weights[FRACTIONAL_Q4_GROUP_SIZE])
    weight = weights[32]
    if dtype == torch.float32:
        exact = dequantize_fractional_q4(packed, scale, offset, torch.float32)
        torch.testing.assert_close(weight, exact, rtol=1e-6, atol=1e-7)
    else:
        trained = dequantize_fractional_q4(packed, scale, offset).float()
        minval = (offset.float() * scale.float()).repeat_interleave(FRACTIONAL_Q4_GROUP_SIZE, dim=1)
        bound = 2.0**-10 * minval.abs() + 2.0**-8 * trained.abs() + 2.0**-24
        assert ((weight - trained).abs() <= bound).all()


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


def test_loader_imports_the_codes_and_matches_the_dense_model(tmp_path, monkeypatch):
    """Long context: the float32 import against plain Linear weights holding the exact products,
    over 66 ring-aligned prefill chunks (the 32-key ring wraps 65 times) and a decode at 2112."""
    context = 4096
    config = tiny_int4_config(max_position_embeddings=context)
    tensors = save_tiny_int4_checkpoint(tmp_path, config)
    model = load_int4_model(tmp_path, monkeypatch, torch.float32)
    imported = [
        m for m in model.modules() if isinstance(m, (FractionalQ4Linear, FractionalQ4Embedding))
    ]
    assert len(imported) == 2 + 8 * config.num_hidden_layers
    assert not any("vision" in name for name in model.state_dict())

    window = config.sliding_window
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, config.vocab_size, (1, 66 * window + 1), generator=generator).int()
    steps = swift_schedule([(ids.shape[1], 0)], ring=window)
    dense = dense_reference_model(tensors, config, torch.float32)
    got, want = (
        run_schedule_eager(m, ids, steps, muse_caches(m, config, context, torch.float32))
        for m in (model, dense)
    )
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("quantized", [True, False], ids=["fractional_q4", "float"])
def test_loader_maps_its_weights_from_mmap_path(tmp_path, monkeypatch, quantized):
    """With an mmap_path every loaded tensor is a view of a file the loader wrote there (an
    external, non-resizable storage), equal to the tensor a load without it gives."""
    config = tiny_int4_config()
    tensors = save_tiny_int4_checkpoint(tmp_path / "ckpt", config, quantized=quantized)
    if not quantized:  # a float checkpoint: the dense weights under the checkpoint's names
        dense = dense_reference_model(tensors, config, torch.bfloat16)
        weights = {
            n.replace("model.", PREFIX, 1): p.detach().bfloat16()
            for n, p in dense.named_parameters()
            if "qk_norm" not in n
        }
        save_file(weights, str(tmp_path / "ckpt" / "model.safetensors"))
    use_local_checkpoints(monkeypatch)
    kwargs = {"target_dtype": torch.float32}
    if quantized:
        kwargs["checkpoint_quantization"] = "fractional_q4"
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
