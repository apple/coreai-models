#!/usr/bin/env python3
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export Qwen3-MoE for iOS as streaming block functions plus an expert sidecar.

The program holds attention, norms, embeddings and the LM head; the routed experts go to
``experts.safetensors`` / ``experts.json`` beside it, quantized to 4 bits with a float16 scale and
bias per group of 64 inputs. An app keeps the experts in a host cache and passes each layer's
selected experts to the program (see ``coreai_models/models/ios/qwen3_moe.py``).

    uv run models/qwen3_moe/export_ios.py --model yujiepan/qwen3-moe-tiny-random \\
        --max-context-length 512 --output-dir outputs/qwen3_moe_streaming

Outputs, in ``<output-dir>``: ``model.aimodel`` (or ``model_<i>.aimodel`` when the functions need
more than one program, see ``programs.json``), ``experts.safetensors``, ``experts.json`` and
``functions.json`` (each function's inputs, states and outputs), plus the tokenizer when the
checkpoint has one. Check a build with ``ios_streaming_decode.py``.

``--compute-target gpu`` builds the blocks for a Mac GPU instead (batched attention heads, plain
KV cache layout, one program, experts passed as packed 4-bit codes); the sidecar is the same, so a
GPU export can point at the experts of a Neural Engine export.
"""

import argparse
import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import torch

from coreai_models.export.ios_streaming_moe import PROGRAMS_FILE, save_streaming_programs
from coreai_models.hub import SNAPSHOT_PATTERNS, resolve_checkpoint_dir
from coreai_models.models.ios.qwen3_moe import (
    ComputeTarget,
    ExpertFormat,
    Qwen3MoeStreamingForCausalLMForiOS,
    sidecar_from_model,
)

logger = logging.getLogger("qwen3_moe.export_ios")


#: Files of which a checkpoint has at least one when it ships a tokenizer.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")


def load_tokenizer(model_id: str) -> Any | None:
    """The checkpoint's tokenizer, or ``None`` when the checkpoint has no tokenizer files.

    Any other failure (a download, an authorization, a broken tokenizer file) raises. Called
    before the export, so such a failure stops the run before the sidecar and programs are
    written.
    """
    snapshot = Path(resolve_checkpoint_dir(model_id, allow_patterns=SNAPSHOT_PATTERNS))
    if not any((snapshot / name).is_file() for name in TOKENIZER_FILES):
        logger.warning(f"{model_id} has no tokenizer files; the export has no tokenizer")
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot)


async def export(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)
    if (output_dir / PROGRAMS_FILE).exists() and not args.overwrite:
        raise SystemExit(f"{output_dir} holds an export; pass --overwrite to replace it")
    tokenizer = load_tokenizer(args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Qwen3MoeStreamingForCausalLMForiOS.from_hf(
        args.model,
        max_context_length=args.max_context_length,
        target_dtype=torch.float16,
        num_layers=args.num_layers,
    ).eval()
    target = ComputeTarget(args.compute_target)
    expert_format = args.expert_format or (
        ExpertFormat.INT4_AFFINE_PACKED
        if target is ComputeTarget.GPU
        else ExpertFormat.INT4_AFFINE_CENTERED
    )
    model.set_expert_format(ExpertFormat(expert_format))
    model.set_compute_target(target)
    if args.rescale_attention_inputs:
        model.rescale_attention_inputs()
    if args.palettize_dense:
        start = time.time()
        model.palettize_dense(args.palettize_dense)
        logger.info(f"Palettized attention and LM head in {time.time() - start:.1f} s")

    start = time.time()
    sidecar = sidecar_from_model(model, output_dir, group_size=args.group_size)
    logger.info(f"Wrote {sidecar} in {time.time() - start:.1f} s")

    start = time.time()
    paths = await save_streaming_programs(
        model,
        args.max_context_length,
        output_dir,
        group_size=args.group_size,
        include_debug_info=args.include_debug_info,
    )
    logger.info(f"Wrote {len(paths)} program(s) in {time.time() - start:.1f} s")
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    return output_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hugging Face id or local checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-context-length", type=int, default=512)
    parser.add_argument(
        "--expert-format",
        choices=[f.value for f in ExpertFormat],
        default=None,
        help="How blocks take expert weights: 4-bit codes (one per byte, centered one per byte, "
        "or packed two per byte) + scales/biases, or float16 (default: int4_affine_packed for "
        "the GPU, int4_affine_centered for the Neural Engine)",
    )
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument(
        "--compute-target",
        choices=[t.value for t in ComputeTarget],
        default=ComputeTarget.NEURAL_ENGINE.value,
        help="Build the block functions for the Neural Engine (iPhone) or the GPU (Mac)",
    )
    parser.add_argument(
        "--palettize-dense",
        type=int,
        choices=[2, 4, 6, 8],
        default=None,
        help="Store attention and LM head weights as per-row look-up tables of this many bits",
    )
    parser.add_argument(
        "--rescale-attention-inputs",
        action="store_true",
        help="Scale attention inputs by a power of two (exact) so tiny input_layernorm weights "
        "do not produce float16 subnormals, which the Neural Engine flushes to zero",
    )
    parser.add_argument("--num-layers", type=int, default=None, help="Truncate (debugging)")
    parser.add_argument("--include-debug-info", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    out = asyncio.run(export(args))
    print(out)


if __name__ == "__main__":
    main()
