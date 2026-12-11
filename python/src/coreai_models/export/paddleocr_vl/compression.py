from __future__ import annotations

from pathlib import Path

import coreai_opt as opt
import torch.nn as nn
import yaml
from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
from coreai_opt.palettization.kmeans import KMeansPalettizer
from coreai_opt.quantization import Quantizer
from coreai_opt.quantization.config import QuantizerConfig

from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI

from .inputs import make_decoder_example


def _recipe_section(bits: int, section: str) -> dict:
    path = Path(__file__).with_name("recipes") / f"paddleocr_vl_int{bits}.yaml"
    return {section: yaml.safe_load(path.read_bytes())[section]}


def palettize_projector_mlp(model, example_inputs, bits: int):
    config = KMeansPalettizerConfig.from_dict(_recipe_section(bits, "kmeans_palettization_config"))
    palettizer = KMeansPalettizer(model, config)
    # Cluster one layer at a time to bound export memory on a development Mac.
    prepared = palettizer.prepare(example_inputs=example_inputs, num_workers=1)
    return palettizer.finalize(prepared, backend=opt.ExportBackend.CoreAI).eval()


def quantize_weight_only(model: nn.Module, example_inputs: tuple, *, bits: int = 8) -> nn.Module:
    config = QuantizerConfig.from_dict(_recipe_section(bits, "quantization_config"))
    quantizer = Quantizer(model, config)
    prepared = quantizer.prepare(example_inputs)
    return quantizer.finalize(prepared, backend=opt.ExportBackend.CoreAI).eval()


def quantize_decoder_int8(model: PaddleOCRDecoderCoreAI, config) -> PaddleOCRDecoderCoreAI:
    model.set_prefill_mode(False)
    return quantize_weight_only(model, make_decoder_example(config))


def quantize_decoder_int4(model: PaddleOCRDecoderCoreAI, config) -> PaddleOCRDecoderCoreAI:
    model.set_prefill_mode(False)
    return quantize_weight_only(model, make_decoder_example(config), bits=4)
