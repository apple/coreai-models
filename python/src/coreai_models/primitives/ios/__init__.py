# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA
from coreai_models.primitives.ios.cache import KVCacheHandler
from coreai_models.primitives.ios.embedding import (
    GatherEmbeddings,
    LoadEmbeddings,
)
from coreai_models.primitives.ios.gelu import GELUReauthored, gelu_ane
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored, MaxAbsLayerNorm
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.moe import CapacityMoE, HostRoutedMoE, build_dispatch_tables
from coreai_models.primitives.ios.quantization import (
    dequantize_per_tensor,
    quantize_per_tensor,
)
from coreai_models.primitives.ios.rms_norm import RMSNorm
from coreai_models.primitives.ios.rope import RoPECache
from coreai_models.primitives.ios.sdpa import SDPA

__all__ = [
    "BidirectionalSDPA",
    "CapacityMoE",
    "GELUReauthored",
    "GatherEmbeddings",
    "HostRoutedMoE",
    "KVCacheHandler",
    "LayerNormReauthored",
    "LoadEmbeddings",
    "MaxAbsLayerNorm",
    "MLP",
    "RMSNorm",
    "RoPECache",
    "SDPA",
    "build_dispatch_tables",
    "dequantize_per_tensor",
    "gelu_ane",
    "quantize_per_tensor",
]
