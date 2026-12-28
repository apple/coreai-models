# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for loading a checkpoint through BaseForCausalLM.from_hf_memory_efficient."""

import ctypes
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

import coreai_models.models.base as base_module
from coreai_models.models.base import load_safetensors_mmap, write_safetensors_streaming
from coreai_models.models.macos.qwen3 import Qwen3ForCausalLM
from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM

from ._tiny_qwen4 import HF_STATE_DICT_PREFIX, save_tiny_qwen4_checkpoint

# Keys the loader must never read: the vision tower and the MTP head.
UNREAD_KEY_FRAGMENTS = ("visual", "mtp")


def _save_tiny_checkpoint(folder: Path) -> HFQwen3ForCausalLM:
    """Save a Qwen3 checkpoint of two small layers to *folder*."""
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    hf_model = HFQwen3ForCausalLM(config).to(torch.float32)
    hf_model.save_pretrained(folder, safe_serialization=True)
    return hf_model


class TestFromHfMemoryEfficient:
    """Test loading a checkpoint that is already on disk."""

    def test_local_checkpoint_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """A local checkpoint directory is read in place, with no Hub download."""
        hf_model = _save_tiny_checkpoint(tmp_path)
        monkeypatch.setattr(
            huggingface_hub,
            "snapshot_download",
            lambda *args, **kwargs: pytest.fail("snapshot_download was called"),
        )

        model = Qwen3ForCausalLM.from_hf_memory_efficient(
            str(tmp_path), max_context_length=64, target_dtype=torch.float32
        )

        torch.testing.assert_close(
            model.model.embed_tokens.weight, hf_model.model.embed_tokens.weight
        )

    def test_truncated_weights_raise(self, tmp_path: Path):
        """A truncated weight file raises instead of loading part of the model."""
        _save_tiny_checkpoint(tmp_path)
        weights = tmp_path / "model.safetensors"
        data = weights.read_bytes()
        weights.write_bytes(data[: len(data) // 2])  # keep the first half of the file

        with pytest.raises(SafetensorError):
            Qwen3ForCausalLM.from_hf_memory_efficient(str(tmp_path), max_context_length=64)

    def test_missing_layer_weights_raise(self, tmp_path: Path):
        """A checkpoint without one layer's weights raises instead of leaving them empty."""
        _save_tiny_checkpoint(tmp_path)
        weights = tmp_path / "model.safetensors"
        tensors = load_file(str(weights))
        # Drop every tensor of the second layer (`model.layers.1.*`) and save the rest back.
        kept = {name: tensor for name, tensor in tensors.items() if ".layers.1." not in name}
        save_file(kept, str(weights))

        with pytest.raises(RuntimeError, match="Parameters not loaded"):
            Qwen3ForCausalLM.from_hf_memory_efficient(str(tmp_path), max_context_length=64)


class TestLowMemoryLoad:
    """The streamed load of a published-layout Qwen4 checkpoint."""

    @staticmethod
    def _spy_on_loads(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[torch.Tensor]]:
        """Record every key the loader reads, and every tensor it hands back."""
        read_keys: list[str] = []
        returned: list[torch.Tensor] = []
        real_load = base_module.load_tensors_for_keys

        def spy(key_to_file, target_dtype, mmap_views=None):  # type: ignore[no-untyped-def]
            read_keys.extend(key_to_file)
            loaded = real_load(key_to_file, target_dtype, mmap_views=mmap_views)
            returned.extend(loaded.values())
            return loaded

        monkeypatch.setattr(base_module, "load_tensors_for_keys", spy)
        return read_keys, returned

    def test_stream_weights_state_dict_equal(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Stream-weights and default loads give equal tensors, and both equal the source model."""
        source = save_tiny_qwen4_checkpoint(tmp_path / "checkpoint")
        read_keys, returned = self._spy_on_loads(monkeypatch)
        load = {
            "target_dtype": torch.float32,
            "hf_state_dict_prefix": HF_STATE_DICT_PREFIX,
            "hf_config_attr": "text_config",
        }

        default = Qwen4ForCausalLM.from_hf_memory_efficient(
            str(tmp_path / "checkpoint"), mmap_path=str(tmp_path / "default"), **load
        )
        returned.clear()
        low = Qwen4ForCausalLM.from_hf_memory_efficient(
            str(tmp_path / "checkpoint"),
            mmap_path=str(tmp_path / "low"),
            stream_weights=True,
            **load,
        )

        # The vision tower and the MTP head are never read.
        for fragment in UNREAD_KEY_FRAGMENTS:
            assert not [key for key in read_keys if fragment in key]

        wanted = dict(source.named_parameters())
        got_default = dict(default.named_parameters())
        got_low = dict(low.named_parameters())
        assert set(got_low) == set(wanted) == set(got_default)
        for name, value in wanted.items():
            assert torch.equal(got_default[name], value), name
            assert torch.equal(got_low[name], value), name

        # A tensor the checkpoint holds unchanged is assigned as a view of the checkpoint's own
        # pages in stream-weights mode, and copied into a layer file otherwise.
        returned_ptrs = {tensor.untyped_storage().data_ptr() for tensor in returned}
        passthrough = next(
            name for name in wanted if name.startswith("model.layers.0.") and "norm" in name
        )
        assert low.get_parameter(passthrough).untyped_storage().data_ptr() in returned_ptrs
        assert default.get_parameter(passthrough).untyped_storage().data_ptr() not in returned_ptrs

    def test_stream_weights_spills_ngram_heads_only_once(self, tmp_path: Path):
        """Each n-gram head is written to a spill file, and not copied again into a layer file."""
        save_tiny_qwen4_checkpoint(tmp_path / "checkpoint")
        mmap_dir = tmp_path / "low"
        Qwen4ForCausalLM.from_hf_memory_efficient(
            str(tmp_path / "checkpoint"),
            mmap_path=str(mmap_dir),
            stream_weights=True,
            target_dtype=torch.float32,
            hf_state_dict_prefix=HF_STATE_DICT_PREFIX,
            hf_config_attr="text_config",
        )

        heads = sorted(mmap_dir.glob("layer_*_ngram_head_*.safetensors"))
        assert len(heads) == 16
        layer_files = [
            f for f in mmap_dir.glob("layer_*.safetensors") if "_ngram_head_" not in f.name
        ]
        # The n-gram layer's file (layer 1: `ple_layer_ids` is one-based) is the only layer file.
        assert [f.name for f in layer_files] == ["layer_1.safetensors"]
        layer_keys: list[str] = []
        for layer_file in layer_files:
            with safe_open(str(layer_file), "pt") as f:
                layer_keys += list(f.keys())
        assert not [key for key in layer_keys if "ngram_tables" in key]
        # The rest of the n-gram layer's PLE weights (its conv) stay in its layer file.
        assert layer_keys == ["ple.conv_weight"]

    def test_stream_weights_needs_mmap_path(self, tmp_path: Path):
        """Stream-weights loads stream into files, so without an mmap_path they are refused."""
        save_tiny_qwen4_checkpoint(tmp_path / "checkpoint")
        with pytest.raises(ValueError, match="mmap_path"):
            Qwen4ForCausalLM.from_hf_memory_efficient(
                str(tmp_path / "checkpoint"),
                stream_weights=True,
                target_dtype=torch.float32,
                hf_state_dict_prefix=HF_STATE_DICT_PREFIX,
                hf_config_attr="text_config",
            )


def test_streaming_safetensors_writer(tmp_path: Path):
    """The streamed file reads back like save_file's: same keys, shapes, dtypes and values."""
    generator = torch.Generator().manual_seed(0)
    tensors = {
        "f32": torch.randn(3, 5, generator=generator),
        "bf16": torch.randn(2, 4, 3, generator=generator).to(torch.bfloat16),
        "i64": torch.randint(-5, 5, (7,), generator=generator),
        "u8": torch.arange(11, dtype=torch.uint8),
        "transposed": torch.randn(6, 4, generator=generator).t(),
        "scalar": torch.tensor(2.5),
        "empty": torch.empty(0, 4),
        "bool": torch.tensor([True, False, True]),
    }
    streamed = tmp_path / "streamed.safetensors"
    write_safetensors_streaming(tensors, streamed)
    saved = tmp_path / "saved.safetensors"
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(saved))

    with safe_open(str(streamed), "pt") as got, safe_open(str(saved), "pt") as want:
        assert set(got.keys()) == set(want.keys())
        for key in want.keys():  # noqa: SIM118
            assert got.get_slice(key).get_shape() == want.get_slice(key).get_shape(), key
            assert got.get_slice(key).get_dtype() == want.get_slice(key).get_dtype(), key
            assert torch.equal(got.get_tensor(key), want.get_tensor(key)), key


def test_streaming_writer_joins_row_pieces(tmp_path: Path):
    """A sequence of row pieces is written as their concatenation, with no join in memory."""
    generator = torch.Generator().manual_seed(1)
    first = torch.randn(2, 3, generator=generator)
    second = torch.randn(5, 3, generator=generator)
    path = tmp_path / "pieces.safetensors"
    write_safetensors_streaming({"joined": [first, second]}, path)
    assert torch.equal(load_safetensors_mmap(path)["joined"], torch.cat([first, second]))

    with pytest.raises(ValueError, match="differ in dtype or shape"):
        write_safetensors_streaming(
            {"mixed": [torch.zeros(1), torch.zeros(1, dtype=torch.float16)]},
            tmp_path / "bad.safetensors",
        )


def _header_codes(path: Path) -> dict[str, str]:
    """The dtype code of each tensor in a safetensors file's header."""
    data = path.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + length])
    return {name: entry["dtype"] for name, entry in header.items() if name != "__metadata__"}


def test_streaming_writer_aligns_mixed_dtypes(tmp_path: Path):
    """Each tensor's data starts at a multiple of its element size, whatever order the dict has."""
    generator = torch.Generator().manual_seed(2)
    tensors = {
        "u8": torch.arange(3, dtype=torch.uint8),
        "f64": torch.randn(3, generator=generator, dtype=torch.float64),
        "bf16": torch.randn(5, generator=generator).to(torch.bfloat16),
        "i64": torch.arange(2, dtype=torch.int64),
        "f32": torch.randn(7, generator=generator),
        "bool": torch.tensor([True, False, True]),
    }
    path = tmp_path / "mixed.safetensors"
    write_safetensors_streaming(tensors, path)

    loaded = load_safetensors_mmap(path)
    for name, tensor in tensors.items():
        assert loaded[name].data_ptr() % tensor.element_size() == 0, name
        assert torch.equal(loaded[name], tensor), name


def test_streaming_writer_dtype_codes(tmp_path: Path):
    """The dtypes save_file accepts have their safetensors codes in the header."""
    tensors = {
        "u16": torch.tensor([1, 2, 3, 4]).to(torch.uint16),
        "u32": torch.tensor([1, 2, 3, 4]).to(torch.uint32),
        "u64": torch.tensor([1, 2, 3, 4]).to(torch.uint64),
        "c64": torch.ones(2, dtype=torch.complex64),
    }
    if hasattr(torch, "float8_e8m0fnu"):
        tensors["e8m0"] = torch.ones(4, dtype=torch.float8_e8m0fnu)
    path = tmp_path / "codes.safetensors"
    write_safetensors_streaming(tensors, path)

    codes = _header_codes(path)
    assert codes["u16"] == "U16"
    assert codes["u32"] == "U32"
    assert codes["u64"] == "U64"
    assert codes["c64"] == "C64"
    if "e8m0" in tensors:
        assert codes["e8m0"] == "F8_E8M0"
    loaded = load_safetensors_mmap(path)
    for name in ("u16", "u32", "u64", "c64"):
        assert torch.equal(loaded[name], tensors[name]), name


def test_save_and_mmap_writes_non_contiguous_views_contiguous(tmp_path: Path):
    """A stream-weights view the registry does not cover as contiguous is written contiguous."""
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"w": base}, str(tmp_path / "base.safetensors"))
    mapped = load_safetensors_mmap(tmp_path / "base.safetensors")["w"]
    registry = base_module.FileBackedTensors()
    registry.add(mapped)
    assert registry.covers(mapped)
    assert not registry.covers(mapped.t())

    module = torch.nn.Module()
    module.w = torch.nn.Parameter(torch.empty(4, 3), requires_grad=False)
    base_module._save_and_mmap_safetensors(
        module, {"w": mapped.t()}, str(tmp_path / "out.safetensors"), file_backed=registry
    )
    assert module.w.is_contiguous()
    assert torch.equal(module.w.detach(), base.t())


def test_default_load_saves_with_save_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Without stream_weights a layer is saved with save_file, as before the streaming writer."""
    save_tiny_qwen4_checkpoint(tmp_path / "checkpoint")

    def refuse(*args, **kwargs):
        raise AssertionError("the streaming writer ran in a default load")

    monkeypatch.setattr(base_module, "write_safetensors_streaming", refuse)
    Qwen4ForCausalLM.from_hf_memory_efficient(
        str(tmp_path / "checkpoint"),
        mmap_path=str(tmp_path / "default"),
        target_dtype=torch.float32,
        hf_state_dict_prefix=HF_STATE_DICT_PREFIX,
        hf_config_attr="text_config",
    )
    assert (tmp_path / "default" / "layer_0.safetensors").is_file()


_RUSAGE_INFO_V4 = 4
# struct rusage_info_v4: ri_uuid[16], then uint64 fields; ri_phys_footprint is the 8th of them.
_PHYS_FOOTPRINT_OFFSET = 16 + 7 * 8


def _phys_footprint() -> int:
    """This process's physical footprint in bytes, from proc_pid_rusage (macOS)."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_uint8 * 512)()
    if libproc.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, buffer) != 0:
        raise OSError("proc_pid_rusage failed")
    return ctypes.c_uint64.from_buffer(buffer, _PHYS_FOOTPRINT_OFFSET).value


@pytest.mark.memory
@pytest.mark.skipif(sys.platform != "darwin", reason="reads the macOS physical footprint")
def test_streaming_writer_footprint(tmp_path: Path):
    """Writing a 256 MB tensor adds under 32 MB of footprint at its peak."""
    tensor = torch.ones(64 * 2**20, dtype=torch.float32)  # 256 MB, resident before the measure
    before = _phys_footprint()
    peak = [before]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], _phys_footprint())
            time.sleep(0.005)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        write_safetensors_streaming({"w": tensor}, tmp_path / "big.safetensors")
    finally:
        stop.set()
        sampler.join()
    assert peak[0] - before < 32 * 2**20
