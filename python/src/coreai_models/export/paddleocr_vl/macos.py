import torch

from coreai_models.export.macos import export_to_coreai
from coreai_models.models.macos.paddleocr_vl import MacDecoder
from coreai_models.primitives.macos.cache import KVCache

from .config import DECODER_CACHE_LENGTHS


def export_mac_decoder(decoder, config, output_path, *, include_debug_info=False):
    capacity = max(DECODER_CACHE_LENGTHS)
    q = 8
    key, value = KVCache.create_cache_tensors(config, dtype=torch.float16, seq_len=capacity)
    inputs = {
        "transformer_input": torch.zeros(1, q, 1, int(config.hidden_size), dtype=torch.float16),
        "rope_cos": torch.ones(1, 1, q, int(config.head_dim), dtype=torch.float16),
        "rope_sin": torch.zeros(1, 1, q, int(config.head_dim), dtype=torch.float16),
        "position_ids": torch.arange(2 * q, dtype=torch.int32).unsqueeze(0),
        "key_cache": key,
        "value_cache": value,
    }
    query = torch.export.Dim("query_length", max=capacity - 1)
    seq = torch.export.Dim("sequence_length", max=capacity)
    shapes = dict(
        transformer_input={1: query},
        rope_cos={2: query},
        rope_sin={2: query},
        position_ids={1: seq},
        key_cache=None,
        value_cache=None,
    )
    model = MacDecoder(decoder).eval()
    program = export_to_coreai(
        model,
        inputs,
        dynamic_shapes=shapes,
        output_names=("logits",),
        include_debug_info=include_debug_info,
        state_names=("key_cache", "value_cache"),
    )
    return program.save_asset(output_path)
