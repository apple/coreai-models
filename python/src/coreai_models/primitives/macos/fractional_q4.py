# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Import a ``fractional_q4`` checkpoint's quantization-aware-trained 4-bit weights unchanged.

A ``fractional_q4`` checkpoint (Muse Glimmer 1.5 INT4) stores each quantized module as
``<name>.weight_packed`` (uint8 ``[N, K/2]``, two 4-bit codes per byte, the even column in the
low nibble), ``<name>.weight_scale`` and ``<name>.weight_offset`` (float16 ``[N, K/256]``). The
trained weight is ``(q + offset) * scale`` in float32, rounded to bfloat16.

Core AI's ``blockwise_shift_scale`` computes ``scale * (q - zero_point) + minval`` with an
integer ``zero_point``, so the fractional offset is carried after scaling instead:
``zero_point = 0`` and ``minval = offset * scale`` (coreai-opt's ``minval`` formulation). The
codes are the stored ones and are never rounded again. In float32 the buffers are exact (each is
a product of two float16 values), so the import matches ``(q + offset) * scale`` to float32
rounding. In float16 the ``minval`` product and the final sum each round, so a weight can differ
from ``(q + offset) * scale`` by a few float16 ulps of the larger of ``scale * q`` and ``minval``.
That is a small fraction of one quantization step, but more than one float16 rounding per weight.
"""

import torch
import torch.nn as nn

# Also registers `torch.ops.coreai.constexpr_blockwise_shift_scale`. The packing is the one
# Gemma's QAT checkpoints use too: low-order bits first.
from coreai_models.primitives.ios.quantization import unpack_unsigned_subbyte

#: ``quantization_config.quant_method`` of the checkpoints this module reads.
FRACTIONAL_Q4 = "fractional_q4"

# ``torch.uint4`` exists in the torch this runs on, but the torch stubs mypy reads lack it.
_UINT4: torch.dtype = torch.uint4  # type: ignore[attr-defined]

#: Weights per stored scale and offset.
FRACTIONAL_Q4_GROUP_SIZE = 256

#: Block size of the exported constants. A divisor of the group size repeats each group's scale
#: and offset across its sub-blocks, which dequantizes to the same values.
FRACTIONAL_Q4_EXPORT_BLOCK_SIZE = 256

_PACKED, _SCALE, _OFFSET = ".weight_packed", ".weight_scale", ".weight_offset"
_SUFFIXES = (_PACKED, _SCALE, _OFFSET)

#: Compute dtypes the constants export in: the float16 scales are exact in both.
_EXPORT_DTYPES = (torch.float16, torch.float32)


def is_fractional_q4_key(key: str) -> bool:
    """Whether checkpoint tensor ``key`` is one of a quantized module's three tensors."""
    return key.endswith(_SUFFIXES)


def unpack_fractional_q4(packed: torch.Tensor) -> torch.Tensor:
    """The uint8 codes ``[N, K]`` (0..15) of ``packed`` ``[N, K/2]``.

    Raises:
        ValueError: if ``packed`` is not a 2-D uint8 tensor.
    """
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError(
            f"weight_packed must be a 2-D uint8 tensor, got {packed.dtype} {tuple(packed.shape)}"
        )
    return unpack_unsigned_subbyte(packed, 4, 2 * packed.shape[1])


def _check_group_tensors(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> int:
    """Validate one module's three tensors and return its input width ``K``."""
    rows, in_features = packed.shape[0], 2 * packed.shape[1]
    if in_features % FRACTIONAL_Q4_GROUP_SIZE:
        raise ValueError(
            f"input width {in_features} is not a multiple of the "
            f"{FRACTIONAL_Q4_GROUP_SIZE}-weight group"
        )
    groups = in_features // FRACTIONAL_Q4_GROUP_SIZE
    for name, tensor in (("weight_scale", scale), ("weight_offset", offset)):
        if tensor.dtype != torch.float16 or tuple(tensor.shape) != (rows, groups):
            raise ValueError(
                f"{name} must be float16 [{rows}, {groups}], got {tensor.dtype} "
                f"{tuple(tensor.shape)}"
            )
    if not (torch.isfinite(scale).all() and (scale > 0).all() and torch.isfinite(offset).all()):
        raise ValueError("weight_scale must be finite and positive, and weight_offset finite")
    return in_features


def dequantize_fractional_q4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """The weights ``[N, K]`` as the checkpoint defines them: ``(q + offset) * scale`` in float32,
    cast to ``dtype``. bfloat16, the default, is the trained values bit for bit; float32 is the
    product before that rounding."""
    codes = unpack_fractional_q4(packed)
    in_features = _check_group_tensors(packed, scale, offset)
    rows = packed.shape[0]
    q = codes.float().view(rows, -1, FRACTIONAL_Q4_GROUP_SIZE)
    weight = (q + offset.float()[..., None]) * scale.float()[..., None]
    return weight.view(rows, in_features).to(dtype)


def fractional_q4_buffers(
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = FRACTIONAL_Q4_EXPORT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(quantized_data, scale, minval)`` buffers of a ``FractionalQ4Linear`` or
    ``FractionalQ4Embedding`` for one module's checkpoint tensors.

    ``quantized_data`` is the stored codes, one per uint8. ``scale`` and ``minval``
    (``offset * scale``) are ``[N, K / block_size]`` in ``dtype``; a ``block_size`` below the
    group size repeats each group's values across its sub-blocks.

    Raises:
        ValueError: for a malformed module, a ``dtype`` other than float16 or float32, or a
            ``block_size`` that does not divide the group size.
    """
    if dtype not in _EXPORT_DTYPES:
        raise ValueError(
            f"fractional_q4 weights export in float16 or float32, not {dtype}: the float16 "
            "scales are not exact in it."
        )
    if block_size <= 0 or FRACTIONAL_Q4_GROUP_SIZE % block_size:
        raise ValueError(f"block_size must divide {FRACTIONAL_Q4_GROUP_SIZE}, got {block_size}")
    codes = unpack_fractional_q4(packed)
    _check_group_tensors(packed, scale, offset)
    minval = (offset.float() * scale.float()).to(dtype)
    scale = scale.to(dtype)
    repeats = FRACTIONAL_Q4_GROUP_SIZE // block_size
    if repeats > 1:
        scale = scale.repeat_interleave(repeats, dim=1)
        minval = minval.repeat_interleave(repeats, dim=1)
    return codes, scale.contiguous(), minval.contiguous()


class _FractionalQ4Weight(nn.Module):
    """A ``[rows, cols]`` weight held as a 4-bit Core AI constant: the stored codes, a per-block
    scale and a per-block ``minval``, dequantized by ``coreai.blockwise_shift_scale``.

    The buffers are persistent and reach the op unsliced, which is what lets the converter pack
    ``quantized_data`` into a real 4-bit constant (``coreai_torch``'s ``inject_subbyte_tensors``).
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if dtype not in _EXPORT_DTYPES:
            raise ValueError(f"fractional_q4 weights export in float16 or float32, not {dtype}")
        if block_size <= 0 or cols % block_size:
            raise ValueError(f"{cols} columns are not a multiple of block_size {block_size}")
        blocks = cols // block_size
        self.register_buffer(
            "quantized_data", torch.zeros(rows, cols, dtype=torch.uint8, device=device)
        )
        self.register_buffer("scale", torch.ones(rows, blocks, dtype=dtype, device=device))
        self.register_buffer("minval", torch.zeros(rows, blocks, dtype=dtype, device=device))

    def dequantized_weight(self) -> torch.Tensor:
        """``scale * q + minval``, in the buffers' dtype."""
        weight: torch.Tensor = torch.ops.coreai.constexpr_blockwise_shift_scale(
            self.quantized_data, self.scale, None, self.minval, _UINT4, None
        )
        return weight


class FractionalQ4Linear(_FractionalQ4Weight):
    """Drop-in for a bias-free ``nn.Linear`` (see ``_FractionalQ4Weight``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = FRACTIONAL_Q4_EXPORT_BLOCK_SIZE,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            out_features, in_features, block_size=block_size, dtype=dtype, device=device
        )
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.dequantized_weight())


class FractionalQ4Embedding(_FractionalQ4Weight):
    """Drop-in for an ``nn.Embedding`` (see ``_FractionalQ4Weight``)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        block_size: int = FRACTIONAL_Q4_EXPORT_BLOCK_SIZE,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            num_embeddings, embedding_dim, block_size=block_size, dtype=dtype, device=device
        )
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(input_ids, self.dequantized_weight())


def replace_with_fractional_q4(
    model: nn.Module,
    names: list[str],
    dtype: torch.dtype,
    block_size: int = FRACTIONAL_Q4_EXPORT_BLOCK_SIZE,
) -> None:
    """Swap each named bias-free ``nn.Linear`` / ``nn.Embedding`` of ``model`` for its 4-bit
    counterpart, with empty buffers on the meta device for ``load_state_dict(assign=True)``.

    Raises:
        TypeError: if a named module is neither.
    """
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        old = getattr(parent, child)
        if isinstance(old, nn.Linear) and old.bias is None:
            new: nn.Module = FractionalQ4Linear(
                old.in_features,
                old.out_features,
                block_size=block_size,
                dtype=dtype,
                device="meta",
            )
        elif isinstance(old, nn.Embedding):
            new = FractionalQ4Embedding(
                old.num_embeddings,
                old.embedding_dim,
                block_size=block_size,
                dtype=dtype,
                device="meta",
            )
        else:
            raise TypeError(
                f"{name}: expected a bias-free nn.Linear or an nn.Embedding, got "
                f"{type(old).__name__}"
            )
        setattr(parent, child, new)


def fractional_q4_state_dict(
    tensors: dict[str, torch.Tensor],
    dtype: torch.dtype,
    block_size: int = FRACTIONAL_Q4_EXPORT_BLOCK_SIZE,
) -> dict[str, torch.Tensor]:
    """The buffers of every packed module in ``tensors`` (checkpoint name -> uncast tensor).

    Each module's three tensors become ``<name>.quantized_data`` / ``.scale`` / ``.minval``, as
    ``fractional_q4_buffers`` returns them. Reads no files: the caller loads the tensors.

    Raises:
        ValueError: if a module lacks one of its three tensors, or they are malformed.
    """
    modules = {key[: -len(s)] for key in tensors for s in _SUFFIXES if key.endswith(s)}
    buffers: dict[str, torch.Tensor] = {}
    for module in sorted(modules):
        missing = [module + s for s in _SUFFIXES if module + s not in tensors]
        if missing:
            raise ValueError(f"{module}: the checkpoint has no {', '.join(missing)}")
        codes, scale, minval = fractional_q4_buffers(
            tensors[module + _PACKED],
            tensors[module + _SCALE],
            tensors[module + _OFFSET],
            dtype,
            block_size,
        )
        buffers[f"{module}.quantized_data"] = codes
        buffers[f"{module}.scale"] = scale
        buffers[f"{module}.minval"] = minval
    return buffers
