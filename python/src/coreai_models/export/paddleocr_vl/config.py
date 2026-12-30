# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Pinned checkpoints and the static shapes of the PaddleOCR-VL export."""

CHECKPOINT_REVISIONS = {
    "PaddlePaddle/PaddleOCR-VL-1.6": "cdc88f5feff0e4079e75863205053a68358e52f7",
    "PaddlePaddle/PaddleOCR-VL-1.8": "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5",
}

#: Decoder context. The iOS graphs are specialized over cache lengths 256..MAX_CONTEXT.
MAX_CONTEXT = 2048

#: Square canvas sizes of the vision encoder, one ``encode_image_<size>`` function each.
#: Multiples of patch_size * spatial_merge_size (28). The largest holds 4096 patches,
#: and an image larger than it is scaled down to fit.
IMAGE_SIZES = (448, 672, 896)

#: Compression preset -> weight bits of the decoder and the projector MLP palette.
COMPRESSION_BITS = {"none": 0, "int8": 8, "int4": 4}

_TEXT = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 18,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 103424,
}
_VISION = {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "patch_size": 14,
    "spatial_merge_size": 2,
}


def require_model_config(config) -> None:
    """Refuse a checkpoint whose architecture differs from the released 1.6 and 1.8 ones,
    which these static shapes and recipes were validated on."""
    for section, expected in ((config.text_config, _TEXT), (config.vision_config, _VISION)):
        for name, value in expected.items():
            actual = int(getattr(section, name))
            if actual != value:
                raise ValueError(f"Unexpected {name}: {actual}, expected {value}")
    sections = list(config.text_config.rope_parameters["mrope_section"])
    if sections != [16, 24, 24]:
        raise ValueError(f"Unexpected mrope_section: {sections}")
