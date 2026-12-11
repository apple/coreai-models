import torch

from coreai_models.models.paddleocr_vl import DTYPE

from .config import BUCKETS, DECODER_REFERENCE_CACHE, DECODER_REFERENCE_Q, MAX_CONTEXT


def make_projector_norm_bucket_inputs():
    result = {}

    torch.manual_seed(2345)

    for n in BUCKETS:
        hidden = torch.randn(
            1,
            n,
            1152,
            dtype=DTYPE,
        )

        result[n] = (hidden,)

    return result


def make_projector_mlp_bucket_inputs():
    result = {}

    torch.manual_seed(3456)

    for n in BUCKETS:
        image_tokens = n // 4

        mlp_input = torch.randn(
            1,
            4608,
            1,
            image_tokens,
            dtype=DTYPE,
        )

        result[n] = (mlp_input,)

    return result


def make_kv_state(
    config,
    max_context: int = MAX_CONTEXT,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    kv_channels = int(config.num_key_value_heads) * int(config.head_dim)

    shape = (
        int(config.num_hidden_layers),
        1,
        kv_channels,
        1,
        max_context,
    )

    return (
        torch.zeros(
            shape,
            dtype=DTYPE,
        ),
        torch.zeros(
            shape,
            dtype=DTYPE,
        ),
    )


def make_ane_causal_mask(
    *,
    in_step: int,
    query_len: int,
    max_context: int = MAX_CONTEXT,
) -> torch.Tensor:
    if in_step < 0:
        raise RuntimeError(f"Invalid in_step: {in_step}")

    if in_step + query_len > max_context:
        raise RuntimeError("KV range exceeds MAX_CONTEXT")

    mask = torch.full(
        (
            1,
            max_context,
            1,
            query_len,
        ),
        -40000.0,
        dtype=DTYPE,
    )

    for q in range(query_len):
        valid_end = in_step + q + 1

        mask[
            0,
            :valid_end,
            0,
            q,
        ] = 0.0

    return mask.contiguous()


def make_decoder_example(
    config,
    *,
    q_len: int = DECODER_REFERENCE_Q,
    cache_len: int = DECODER_REFERENCE_CACHE,
    in_step: int = 0,
) -> tuple:
    if q_len < 1:
        raise RuntimeError(f"Invalid q_len={q_len}")

    if cache_len < 1:
        raise RuntimeError(f"Invalid cache_len={cache_len}")

    if q_len > cache_len:
        raise RuntimeError(f"q_len={q_len} exceeds cache_len={cache_len}")

    if in_step + q_len > cache_len:
        raise RuntimeError(
            "Decoder example exceeds cache: "
            f"in_step={in_step}, "
            f"q_len={q_len}, "
            f"cache_len={cache_len}"
        )

    transformer_input = torch.randn(
        1,
        q_len,
        1,
        int(config.hidden_size),
        dtype=DTYPE,
    )

    rope_cos = torch.ones(
        1,
        1,
        q_len,
        int(config.head_dim),
        dtype=DTYPE,
    )

    rope_sin = torch.zeros(
        1,
        1,
        q_len,
        int(config.head_dim),
        dtype=DTYPE,
    )

    in_step_tensor = torch.tensor(
        [
            in_step,
        ],
        dtype=torch.int32,
    )

    causal_mask = make_ane_causal_mask(
        in_step=in_step,
        query_len=q_len,
        max_context=cache_len,
    )

    (
        key_cache,
        value_cache,
    ) = make_kv_state(
        config,
        max_context=cache_len,
    )

    return (
        transformer_input,
        rope_cos,
        rope_sin,
        in_step_tensor,
        causal_mask,
        key_cache,
        value_cache,
    )


def make_decoder_dynamic_shapes():
    # Same structure as Apple's iOS exporter:
    #
    #   seq_len   : transformer Q
    #   cache_len : causal-mask / KV physical context
    #
    # PaddleOCR-VL differs only in that it receives already-selected
    # mRoPE cos/sin instead of integer position_ids.

    seq_len_dim = torch.export.Dim(
        "decoder_seq_len",
        max=MAX_CONTEXT,
    )

    cache_len_dim = torch.export.Dim(
        "decoder_cache_len",
        max=MAX_CONTEXT,
    )

    return {
        "transformer_input": {
            1: seq_len_dim,
        },
        "rope_cos": {
            2: seq_len_dim,
        },
        "rope_sin": {
            2: seq_len_dim,
        },
        "in_step": None,
        "causal_mask": {
            1: cache_len_dim,
            3: seq_len_dim,
        },
        "key_cache": {
            4: cache_len_dim,
        },
        "value_cache": {
            4: cache_len_dim,
        },
    }
