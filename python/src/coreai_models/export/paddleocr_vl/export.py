"""Export the five assets consumed by the PaddleOCR region recognition example."""

import tempfile
from pathlib import Path

import torch
from coreai_torch import TorchConverter
from huggingface_hub import snapshot_download

from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI, load_decoder_weights
from coreai_models.models.paddleocr_vl import (
    ProjectorMLPCoreAI,
    ProjectorNormCoreAI,
    TextEmbeddingCoreAI,
    load_embedding_weights,
    load_projector_mlp_weights,
    load_projector_norm_weights,
)

from . import compression, exporters, inputs, resources
from .config import CHECKPOINT_REVISIONS, DEFAULT_BUCKET
from .vision import export_vision, load_config_and_weights

COMPRESSION_PRESETS = {
    "none": ("_fp16", "fp16", 0),
    "int8": ("", "q8", 8),
    "int4": ("_int4", "q4", 4),
}


def export_bundle(
    parent: Path,
    preset: str = "int8",
    *,
    include_debug_info: bool = False,
    platform: str = "macOS",
    model_id: str = "PaddlePaddle/PaddleOCR-VL-1.6",
) -> Path:
    if preset not in COMPRESSION_PRESETS:
        raise ValueError(f"Unknown PaddleOCR compression preset: {preset}")
    bundle_suffix, suffix, bits = COMPRESSION_PRESETS[preset]
    if platform not in ("macOS", "iOS"):
        raise ValueError(f"Unknown PaddleOCR platform: {platform}")
    parent = parent / platform.lower()
    parent.mkdir(parents=True, exist_ok=True)
    revision = CHECKPOINT_REVISIONS[model_id]
    directory = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    bundle = parent / (directory + bundle_suffix)
    if bundle.exists():
        raise FileExistsError(bundle)
    checkpoint = Path(
        snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=["*.json", "*.py", "*.jinja", "tokenizer.model", "model.safetensors"],
        )
    )
    mode = TorchConverter.Mode.DEBUG if include_debug_info else TorchConverter.Mode.RELEASE
    config, weights = load_config_and_weights(checkpoint)
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        output = Path(staging) / bundle.name
        output.mkdir()
        export_vision(config, weights, output / "vision.aimodel", mode=mode)

        norm = ProjectorNormCoreAI().eval()
        load_projector_norm_weights(norm, weights)
        exporters.export_projector_norm_multibucket(
            norm,
            inputs.make_projector_norm_bucket_inputs(),
            output / "projector_norm_fp16.aimodel",
            mode=mode,
        )
        mlp = ProjectorMLPCoreAI().eval()
        load_projector_mlp_weights(mlp, weights)
        examples = inputs.make_projector_mlp_bucket_inputs()
        if bits:
            mlp = compression.palettize_projector_mlp(mlp, examples[DEFAULT_BUCKET], bits).eval()
        exporters.export_projector_mlp_multibucket(
            mlp, examples, output / f"projector_mlp_{suffix}.aimodel", mode=mode
        )
        del norm, mlp, examples

        embed = TextEmbeddingCoreAI(
            config.vocab_size, config.hidden_size, config.pad_token_id
        ).eval()
        load_embedding_weights(embed, weights)
        if bits:
            embed = compression.quantize_weight_only(
                embed,
                (torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),),
                bits=bits,
            )
        embedding_suffix = "q8" if bits else "fp16"
        exporters.export_embedding(embed, output / f"embed_{embedding_suffix}.aimodel", mode=mode)
        del embed

        decoder = PaddleOCRDecoderCoreAI(config).half().eval()
        load_decoder_weights(decoder, weights)
        blockwise_int4 = preset == "int4"
        if bits == 8:
            decoder = compression.quantize_decoder_int8(decoder, config)
        elif blockwise_int4:
            decoder = compression.quantize_decoder_int4(decoder, config)
        if platform == "macOS":
            from .macos import export_mac_decoder

            export_mac_decoder(
                decoder,
                config,
                output / f"decoder_macos_{suffix}.aimodel",
                include_debug_info=include_debug_info,
            )
        else:
            exporters.export_decoder_stateful(
                decoder,
                config,
                output / f"decoder_{suffix}.aimodel",
                blockwise_int4=blockwise_int4,
                mode=mode,
            )
        resources.dump_runtime_json(output, checkpoint, config, revision)
        resources.dump_vision_position_embedding(output, weights)
        output.rename(bundle)
    return bundle
