# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""macOS decoder and token-embedding assets, in the macOS VLM input names
(``coreai.vlm.export``): ``inputs_embeds`` with stateful ``k_cache``/``v_cache``, and an
``embed.aimodel`` from ``input_ids`` to ``embeddings``."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from coreai_models.export.macos import export_to_coreai
from coreai_models.export.metadata import build_aimodel_metadata
from coreai_models.models.macos.paddleocr_vl import PaddleOCRVLDecoderForMacOS
from coreai_models.primitives.macos.cache import KVCache

from . import compression

REFERENCE_QUERY_LEN = 8


def decoder_reference_inputs(config, max_context: int) -> dict[str, torch.Tensor]:
    q = REFERENCE_QUERY_LEN
    key, value = KVCache.create_cache_tensors(config, dtype=torch.float16, seq_len=max_context)
    return {
        "inputs_embeds": torch.zeros(1, q, config.hidden_size, dtype=torch.float16),
        "rope_cos": torch.ones(1, q, config.head_dim, dtype=torch.float16),
        "rope_sin": torch.zeros(1, q, config.head_dim, dtype=torch.float16),
        "position_ids": torch.arange(2 * q, dtype=torch.int32).unsqueeze(0),
        "k_cache": key,
        "v_cache": value,
    }


def export_mac_decoder(
    decoder: PaddleOCRVLDecoderForMacOS,
    output: Path,
    *,
    max_context: int,
    hf_model_id: str,
    include_debug_info: bool,
) -> None:
    query = torch.export.Dim("query_length", max=max_context - 1)
    sequence = torch.export.Dim("sequence_length", max=max_context)
    program = export_to_coreai(
        decoder,
        decoder_reference_inputs(decoder.config, max_context),
        dynamic_shapes={
            "inputs_embeds": {1: query},
            "rope_cos": {1: query},
            "rope_sin": {1: query},
            "position_ids": {1: sequence},
            "k_cache": None,
            "v_cache": None,
        },
        input_names=("inputs_embeds", "rope_cos", "rope_sin", "position_ids"),
        output_names=("logits",),
        state_names=("k_cache", "v_cache"),
        include_debug_info=include_debug_info,
    )
    program.save_asset(output, build_aimodel_metadata(hf_model_id))


class TokenEmbedding(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding.from_pretrained(weight, freeze=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


def export_embedding(
    weight: torch.Tensor,
    output: Path,
    *,
    bits: int,
    max_context: int,
    hf_model_id: str,
    include_debug_info: bool,
) -> None:
    """Export the token lookup; compressed presets store the table as INT8."""
    module: nn.Module = TokenEmbedding(weight.to(torch.float16)).eval()
    input_ids = torch.zeros(1, 4, dtype=torch.int32)
    if bits:
        module = compression.quantize_weights(module, (input_ids,), bits=8)
    program = export_to_coreai(
        module,
        {"input_ids": input_ids},
        dynamic_shapes={"input_ids": {1: torch.export.Dim("token_count", max=max_context - 1)}},
        input_names=("input_ids",),
        output_names=("embeddings",),
        include_debug_info=include_debug_info,
    )
    program.save_asset(output, build_aimodel_metadata(hf_model_id))
