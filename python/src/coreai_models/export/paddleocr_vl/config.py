CHECKPOINT_REVISIONS = {
    "PaddlePaddle/PaddleOCR-VL-1.6": "cdc88f5feff0e4079e75863205053a68358e52f7",
    "PaddlePaddle/PaddleOCR-VL-1.8": "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5",
}

ROPE_GROUP_HEADS = 8

MAX_CONTEXT = 2048

BUCKETS = [
    576,
    640,
    1024,
    1536,
    2048,
    3072,
    4096,
    4608,
    5120,
]

BUCKET_GRIDS = {
    576: (32, 18),
    640: (32, 20),
    1024: (32, 32),
    1536: (48, 32),
    2048: (64, 32),
    3072: (64, 48),
    4096: (64, 64),
    4608: (72, 64),
    5120: (80, 64),
}

DEFAULT_BUCKET = 640

PATCH_SIZE = 14

SPATIAL_MERGE_SIZE = 2

MIN_PIXELS = 112896

MAX_PIXELS = 1003520

DECODER_QUERY_LENGTHS = (
    8,
    16,
    64,
)

DECODER_CACHE_LENGTHS = (1024,)

DECODER_REFERENCE_Q = 8

DECODER_REFERENCE_CACHE = MAX_CONTEXT

DECODER_Q8_TRACE_LEN = 2

PROJECTOR_NORM_BUCKETS = list(BUCKETS)


def require_model_config(config):
    expected = {
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 103424,
    }

    for name, value in expected.items():
        actual = int(getattr(config, name))

        if actual != value:
            raise RuntimeError(f"Unexpected config.{name}: {actual}, expected {value}")

    vision = config.vision_config

    vision_expected = {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "patch_size": 14,
        "spatial_merge_size": 2,
    }

    for name, value in vision_expected.items():
        actual = int(getattr(vision, name))

        if actual != value:
            raise RuntimeError(f"Unexpected vision_config.{name}: {actual}, expected {value}")

    sections = list(config.rope_scaling["mrope_section"])

    if sections != [16, 24, 24]:
        raise RuntimeError(f"Unexpected mrope_section: {sections}")
