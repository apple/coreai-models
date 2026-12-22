# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Weight compression from the PaddleOCR-VL recipes.

The macOS GPU decoder takes per-block linear weight quantization (``quantization_config``). The
iOS Neural Engine decoder is palettized instead (``neural_engine_palettization_config``), as the
repository's other Neural Engine models are: the Neural Engine runs palettized weights, while a
per-block quantized projection falls off it. The projector MLP is palettized on both platforms
(``kmeans_palettization_config``).
"""

from __future__ import annotations

from pathlib import Path

import coreai_opt as opt
import torch.nn as nn
import yaml
from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
from coreai_opt.palettization.kmeans import KMeansPalettizer
from coreai_opt.quantization import Quantizer
from coreai_opt.quantization.config import QuantizerConfig


def _recipe_section(bits: int, section: str) -> dict:
    path = Path(__file__).with_name("recipes") / f"paddleocr_vl_int{bits}.yaml"
    return {section: yaml.safe_load(path.read_bytes())[section]}


def _palettize(model: nn.Module, example_inputs: tuple, bits: int, section: str) -> nn.Module:
    recipe = _recipe_section(bits, section)
    config = KMeansPalettizerConfig.from_dict({"kmeans_palettization_config": recipe[section]})
    palettizer = KMeansPalettizer(model, config)
    # One worker: clustering is seconds per layer, and each extra worker is a new process that
    # imports torch, which costs more than it saves here.
    prepared = palettizer.prepare(example_inputs=example_inputs, num_workers=1)
    return palettizer.finalize(prepared, backend=opt.ExportBackend.CoreAI).eval()


def palettize(model: nn.Module, example_inputs: tuple, bits: int) -> nn.Module:
    """K-means palettize every weight of ``model`` (the projector MLP) to ``bits``."""
    return _palettize(model, example_inputs, bits, "kmeans_palettization_config")


def palettize_neural_engine_decoder(
    model: nn.Module, example_inputs: tuple, bits: int
) -> nn.Module:
    """K-means palettize the iOS decoder's 1x1 Conv2d projections and output head to ``bits``.

    8 bits use one lookup table per tensor and 4 bits one per 32 output channels; the token
    table is left to the decoder's own int8 quantization.
    """
    return _palettize(model, example_inputs, bits, "neural_engine_palettization_config")


def quantize_weights(model: nn.Module, example_inputs: tuple, bits: int) -> nn.Module:
    """Weight-only quantize the Linear and Embedding layers of ``model`` (the macOS decoder)."""
    config = QuantizerConfig.from_dict(_recipe_section(bits, "quantization_config"))
    quantizer = Quantizer(model, config)
    prepared = quantizer.prepare(example_inputs)
    return quantizer.finalize(prepared, backend=opt.ExportBackend.CoreAI).eval()
