# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
Quantization utilities for iOS export

Provides per-tensor quantization for embeddings and weights to achieve
better compression than global quantization.
"""

import logging

# Registers `torch.ops.coreai.constexpr_blockwise_shift_scale` and `torch.ops.coreai.lut_to_dense`
# (see the native quantized weights section below).
import coreai_torch._compression.custom_layers  # noqa: F401
import torch
from torch import nn

logger = logging.getLogger(__name__)


def quantize_per_tensor(
    tensor: torch.Tensor,
    nbits=8,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes a tensor to int8 format.

    Params:
        tensor: tensor to quantize
        nbits: Number of bits to use for the quantized element type, currently only support nbits=8
        symmetric: When `True`, the zero-point is fixed at 0 (Default: `True`)
        returns: The quantized tensor, scale, and zero point
    """
    assert nbits == 8, f"Currently only supports quantizing to 8 bits, received nbits={nbits}"
    dtype_min = -(2 ** (nbits - 1))
    dtype_max = 2 ** (nbits - 1) - 1

    # Determine which axes to reduce (all except the axis we're quantizing along)

    if symmetric:
        # Symmetric quantization: scale based on max absolute value
        abs_tensor = torch.abs(tensor)

        # Compute max along all axes except the quantization axis
        scale_tensor = abs_tensor.max()

        # Avoid division by zero
        scale_tensor = torch.clamp(scale_tensor, min=1e-6)

        # Scale = max_abs / max_quant_value
        scale = scale_tensor / dtype_max

        # Zero point is always 0 for symmetric quantization
        zero_point = torch.zeros_like(scale, dtype=torch.int8)
    else:
        # Asymmetric quantization
        max_tensor = tensor.max()
        min_tensor = tensor.min()

        # Scale = (max - min) / (dtype_max - dtype_min)
        scale = (max_tensor - min_tensor) / (dtype_max - dtype_min)
        scale = torch.clamp(scale, min=1e-6)

        # Zero point = round(dtype_min - min / scale)
        zero_point = torch.clamp(
            torch.round(dtype_min - min_tensor / scale), dtype_min, dtype_max
        ).to(torch.int8)

    # Quantize: Q = clamp(round(x / scale + zero_point), dtype_min, dtype_max)
    quantized = torch.clamp(torch.round(tensor / scale + zero_point), dtype_min, dtype_max).to(
        torch.int8
    )

    return quantized, scale.squeeze(), zero_point.squeeze()


@torch.library.custom_op("coreai::dequantize_per_tensor", mutates_args=[])
def dequantize_per_tensor(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Dequantize a per-tensor quantized tensor.

    Args:
        quantized: INT8 quantized tensor
        scale: Per-tensor scale factor
        zero_point: Per-tensor zero point (optional, for asymmetric)
        target_dtype: Target dtype for dequantized tensor

    Returns:
        Dequantized tensor in target_dtype
    """
    # Convert to float
    dequantized = quantized.to(torch.float32)

    # Subtract zero point if asymmetric
    if zero_point is not None:
        dequantized = dequantized - zero_point.to(torch.float32)

    # Scale
    dequantized = dequantized * scale

    return dequantized.to(target_dtype)


@dequantize_per_tensor.register_fake
def dequantize_per_tensor_meta(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor = None,
    target_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    return torch.zeros_like(quantized).to(target_dtype)


# ---------------------------------------------------------------------------
# CoreAI-native quantized weights (bit-exact passthrough of a pre-quantized
# checkpoint, e.g. Gemma4's "-qat-mobile-transformers" variants)
#
# Experimental: everything from here to the end of the module is used only by the Gemma 4 QAT
# export, and its API may change. The per-tensor helpers above are the stable part of this
# module that the other iOS models use.
# ---------------------------------------------------------------------------

# `torch.ops.coreai.constexpr_blockwise_shift_scale`, registered by the `custom_layers` import
# above, lowers directly to the native `coreai.blockwise_shift_scale` op -- CoreAI's own
# per-channel/per-block affine quantized weight representation. Unlike this module's
# `quantize_per_tensor`/`dequantize_per_tensor` (per-tensor INT8 only), it supports per-block
# scale of any rank and INT2/INT4/INT8 data, and the exported graph carries sub-byte (2/4-bit)
# data as a genuinely packed constant rather than a widened container -- see
# `coreai_models.models.ios.gemma4_text` for the export-time promotion that makes that packing
# happen.
_NBITS_TO_TORCH_DTYPE: dict[int, torch.dtype] = {2: torch.int2, 4: torch.int4, 8: torch.int8}

#: Bit widths of a CoreAI-native quantized tensor: the widths ``dequantize_native`` and
#: ``unpack_signed_subbyte`` / ``unpack_unsigned_subbyte`` accept.
NATIVE_NBITS: tuple[int, ...] = tuple(sorted(_NBITS_TO_TORCH_DTYPE))


def dequantize_native(
    quantized_data: torch.Tensor,
    scale: torch.Tensor,
    nbits: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a symmetric, per-block-scaled CoreAI-native quantized tensor.

    ``quantized_data`` holds one signed logical value per element (unpacked -- see
    ``unpack_signed_subbyte``); ``scale`` must have the same rank as ``quantized_data``
    and each of its dimensions must divide the corresponding one of ``quantized_data``
    (CoreAI's blockwise convention: a whole dimension is one block when ``scale``'s size
    there is 1). No zero-point: Gemma4's QAT weights are all symmetric. ``nbits`` must be 2, 4
    or 8.
    """
    if nbits not in _NBITS_TO_TORCH_DTYPE:
        raise ValueError(f"nbits must be one of {sorted(_NBITS_TO_TORCH_DTYPE)}, got {nbits}")
    return torch.ops.coreai.constexpr_blockwise_shift_scale(
        quantized_data, scale, None, None, _NBITS_TO_TORCH_DTYPE[nbits], target_dtype
    )


def _unpack_subbyte(
    packed: torch.Tensor, nbits: int, unpacked_width: int, *, signed: bool
) -> torch.Tensor:
    """Unpack a Gemma-QAT packed-uint8 tensor to one value per element.

    The packing is ``transformers.integrations.gemma_quant``'s: ``8 // nbits`` values per byte,
    low-order bits first, each an unsigned field. ``signed`` subtracts ``2**(nbits-1)`` from each
    field (the checkpoint stores signed values offset by that much); otherwise the raw field is
    returned. ``nbits`` must be 2, 4 or 8; 8 is already one byte per element.
    """
    if nbits not in _NBITS_TO_TORCH_DTYPE:
        raise ValueError(f"nbits must be one of {sorted(_NBITS_TO_TORCH_DTYPE)}, got {nbits}")
    if nbits == 8:
        return packed.to(torch.int8 if signed else torch.uint8)[..., :unpacked_width]
    mask = (1 << nbits) - 1
    bias = 1 << (nbits - 1) if signed else 0
    packed_u8 = packed.to(torch.uint8)
    dtype = torch.int8 if signed else torch.uint8
    parts = [((packed_u8 >> (nbits * i)) & mask).to(dtype) - bias for i in range(8 // nbits)]
    unpacked = torch.stack(parts, dim=-1).reshape(*packed_u8.shape[:-1], -1)
    return unpacked[..., :unpacked_width]


def unpack_signed_subbyte(packed: torch.Tensor, nbits: int, unpacked_width: int) -> torch.Tensor:
    """Unpack a Gemma-QAT packed-uint8 tensor to one signed int8-container value per element.

    ``nbits`` is 2, 4 or 8. Each field holds the signed value plus ``2**(nbits-1)`` (e.g.
    nbits=4: unsigned [0, 15] -> signed [-8, 7]); 8 bits is already one signed byte per element.
    Unpacking (rather than reusing the packed bytes as-is) is required because CoreAI's own
    native sub-byte packing convention (applied downstream by ``IntxTensor.from_unpacked``) is
    plain two's complement, not Gemma's offset encoding -- the two conventions store the same
    logical value in different bit patterns.
    """
    return _unpack_subbyte(packed, nbits, unpacked_width, signed=True)


def unpack_unsigned_subbyte(packed: torch.Tensor, nbits: int, unpacked_width: int) -> torch.Tensor:
    """Unpack a Gemma-QAT packed-uint8 tensor to one unsigned LUT-index value per element
    (range ``[0, 2**nbits)``), for the palettization (``lut_to_dense``) path.

    ``nbits`` is 2, 4 or 8. Same packing as ``unpack_signed_subbyte``, without the offset:
    CoreAI's native palettization op consumes raw unsigned indices into a LUT.
    """
    return _unpack_subbyte(packed, nbits, unpacked_width, signed=False)


def dequantize_native_dense(
    dense_data: torch.Tensor, scale: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    """Apply a per-block/per-channel scale to an already-dense (not packed) tensor via
    CoreAI's native ``blockwise_shift_scale``.

    Unlike ``dequantize_native``, ``dense_data`` is a computed intermediate (e.g. the
    output of a LUT decode via ``coreai.lut_to_dense``), not a stored sub-byte constant --
    the density savings there come from the LUT *indices* being packed, not from this
    tensor -- so no ``input_dtype`` sub-byte declaration is needed or wanted here.
    """
    return torch.ops.coreai.constexpr_blockwise_shift_scale(
        dense_data, scale, None, None, None, target_dtype
    )


# ---------------------------------------------------------------------------
# Per-output-channel palettization (one look-up table per weight row)
# ---------------------------------------------------------------------------


def kmeans_palettize_rows(
    weight: torch.Tensor, nbits: int = 4, iterations: int = 16, chunk_rows: int = 2048
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster each row of ``weight`` into ``2**nbits`` values (1-D k-means per row).

    Args:
        weight: ``[rows, columns]`` float weights.
        nbits: Index width; the look-up table of each row has ``2**nbits`` entries.
        iterations: Lloyd iterations, started from the row's evenly spaced quantiles.
        chunk_rows: Rows clustered at a time (bounds the temporaries).

    Returns:
        ``(indices, lut)``: ``indices`` is uint8 ``[rows, columns]``, ``lut`` is float16
        ``[rows, 2**nbits]``, sorted ascending per row. ``lut.gather(1, indices)`` is the
        palettized weight.
    """
    levels = 1 << nbits
    rows, columns = weight.shape
    indices = torch.empty(rows, columns, dtype=torch.uint8)
    lut = torch.empty(rows, levels, dtype=torch.float16)
    probes = (torch.arange(levels, dtype=torch.float32) + 0.5) / levels
    for start in range(0, rows, chunk_rows):
        w = weight[start : start + chunk_rows].to(torch.float32)
        centers = torch.quantile(w, probes, dim=1).T.contiguous()  # [r, levels]
        for _ in range(iterations):
            assign = _nearest_center(w, centers)
            sums = torch.zeros_like(centers).scatter_add_(1, assign, w)
            counts = torch.zeros_like(centers).scatter_add_(1, assign, torch.ones_like(w))
            centers = torch.where(counts > 0, sums / counts.clamp(min=1), centers)
            centers = centers.sort(dim=1).values
        centers = centers.to(torch.float16)
        lut[start : start + chunk_rows] = centers
        indices[start : start + chunk_rows] = _nearest_center(w, centers.to(torch.float32)).to(
            torch.uint8
        )
    return indices, lut


def _nearest_center(w: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Index of the nearest of each row's sorted ``centers`` for every element of ``w``."""
    midpoints = (centers[:, 1:] + centers[:, :-1]) / 2
    return torch.searchsorted(midpoints.contiguous(), w.contiguous())


def _palettized_weight(module: nn.Module) -> torch.Tensor:
    """``lut_to_dense`` of ``module``'s buffers; cached in eager mode, recomputed when traced.

    The cache key holds the buffers' version counters, so an in-place write (``load_state_dict``,
    ``copy_``) recomputes the weight. Inference-mode buffers have no version counter and are not
    cached.
    """
    lut, indices = module.lut, module.indices
    if (
        torch.compiler.is_compiling()
        or torch.compiler.is_exporting()
        or torch.is_inference(lut)
        or torch.is_inference(indices)
    ):
        return torch.ops.coreai.lut_to_dense(indices, lut, 0)
    key = (lut.dtype, lut.data_ptr(), indices.data_ptr(), lut._version, indices._version)
    cached = getattr(module, "_dense_cache", None)
    if cached is None or cached[0] != key:
        cached = (key, torch.ops.coreai.lut_to_dense(indices, lut, 0))
        module._dense_cache = cached
    return cached[1]


class PalettizedConv1x1(nn.Module):
    """A bias-free 1x1 convolution whose weight is a per-row look-up table and indices.

    Lowers to Core AI's ``lut_to_dense``, which the Neural Engine keeps compressed: 4-bit
    indices take a quarter of the float16 weight's space. The buffer names must contain
    ``indices`` and ``lut`` for the converter to pack the indices to their bit width.
    """

    def __init__(self, in_channels: int, out_channels: int, nbits: int = 4) -> None:
        super().__init__()
        self.register_buffer(
            "indices", torch.zeros(out_channels, in_channels, 1, 1, dtype=torch.uint8)
        )
        self.register_buffer(
            "lut", torch.zeros(out_channels, 1, 1, 1, 1 << nbits, 1, dtype=torch.float16)
        )

    @classmethod
    def from_weight(cls, weight: torch.Tensor, nbits: int = 4) -> "PalettizedConv1x1":
        """Palettize an ``[out, in, 1, 1]`` or ``[out, in]`` weight (``kmeans_palettize_rows``)."""
        out_channels, in_channels = weight.shape[:2]
        module = cls(in_channels, out_channels, nbits)
        indices, lut = kmeans_palettize_rows(weight.reshape(out_channels, in_channels), nbits)
        module.indices.copy_(indices.reshape(out_channels, in_channels, 1, 1))
        module.lut.copy_(lut.reshape(out_channels, 1, 1, 1, -1, 1))
        return module

    def weight(self) -> torch.Tensor:
        return _palettized_weight(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.conv2d(x, self.weight().to(x.dtype))


class PalettizedLinear(nn.Module):
    """``nn.Linear`` (no bias) counterpart of ``PalettizedConv1x1``."""

    def __init__(self, in_features: int, out_features: int, nbits: int = 4) -> None:
        super().__init__()
        self.register_buffer("indices", torch.zeros(out_features, in_features, dtype=torch.uint8))
        self.register_buffer(
            "lut", torch.zeros(out_features, 1, 1 << nbits, 1, dtype=torch.float16)
        )

    @classmethod
    def from_weight(cls, weight: torch.Tensor, nbits: int = 4) -> "PalettizedLinear":
        out_features, in_features = weight.shape
        module = cls(in_features, out_features, nbits)
        indices, lut = kmeans_palettize_rows(weight, nbits)
        module.indices.copy_(indices)
        module.lut.copy_(lut.reshape(out_features, 1, -1, 1))
        return module

    def weight(self) -> torch.Tensor:
        return _palettized_weight(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight().to(x.dtype))


class BlockedPalettizedLinear(nn.Module):
    """A ``PalettizedLinear`` split into blocks of output rows, outputs concatenated.

    One ``lut_to_dense`` over a very large weight (an LM head over a 150k vocabulary) exceeds
    the Neural Engine's per-op size limit, which moves the whole program to the GPU; blocks of
    ``block_rows`` rows each stay under it. Each block keeps its own unsliced buffers so the
    converter packs its indices.
    """

    def __init__(self, blocks: list[PalettizedLinear]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, nbits: int = 4, block_rows: int = 8192
    ) -> "BlockedPalettizedLinear":
        blocks = [
            PalettizedLinear.from_weight(weight[start : start + block_rows], nbits)
            for start in range(0, weight.shape[0], block_rows)
        ]
        return cls(blocks)

    def weight(self) -> torch.Tensor:
        return torch.cat([block.weight() for block in self.blocks], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([block(x) for block in self.blocks], dim=-1)
