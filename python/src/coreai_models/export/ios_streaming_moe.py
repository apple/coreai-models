# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export of a streaming mixture-of-experts model to one iOS ``AIProgram``.

The program has ``load_embeddings`` and ``gather_embeddings`` as in the dense iOS export, one
``moe_block_<L>`` function per layer and ``moe_head``, all for one query position with static
shapes (see ``coreai_models.models.ios.qwen3_moe``). The routed experts are not in the program:
write them with ``coreai_models.models.ios.qwen3_moe.write_expert_sidecar``.

A program's Neural Engine functions share a budget of graph inputs, outputs and states; a model
with many layers exceeds it, so ``save_streaming_programs`` splits the functions into several
programs (``plan_programs``) that a runner loads together.

A model switched to ``ComputeTarget.GPU`` (``set_compute_target``) exports blocks for the GPU:
the KV caches keep a plain layout instead of the Neural Engine interleave (which a GPU program
converts in full, every layer, on every call) and all functions go in one program.
"""

import asyncio
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from coreai.authoring import AIModelAsset, AIProgram
from coreai.authoring.types import AllocationType, HardwareConstraints
from coreai_torch import TorchConverter

from coreai_models._constants import (
    CAUSAL_MASK_INPUT_NAME,
    DEFAULT_INCLUDE_DEBUG_INFO,
    EMBEDDING_TABLE_INPUT_NAME,
    GATHER_EMBEDDINGS_FUNCTION_NAME,
    GATHERED_EMBEDDINGS_OUTPUT_NAME,
    IN_STEP_INPUT_NAME,
    KEY_CACHE_INPUT_NAME,
    KEY_CACHE_OUTPUT_NAME,
    LOAD_EMBEDDINGS_FUNCTION_NAME,
    LOAD_EMBEDDINGS_OUTPUT_NAME,
    POSITION_IDS_INPUT_NAME,
    TOKEN_IDS_INPUT_NAME,
    VALUE_CACHE_INPUT_NAME,
    VALUE_CACHE_OUTPUT_NAME,
)
from coreai_models.export.mlir_ops import (
    place_state_reads_first,
    register_custom_torch_lowering,
    remove_functionalization,
)
from coreai_models.models.base import BaseForCausalLMForiOS
from coreai_models.models.ios.qwen3_moe import (
    EXPERT_IN_INPUT_NAME,
    EXPERT_IN_OUTPUT_NAME,
    HIDDEN_INPUT_NAME,
    HIDDEN_OUTPUT_NAME,
    LOGITS_OUTPUT_NAME,
    MOE_HEAD_FUNCTION_NAME,
    ROUTE_WEIGHTS_INPUT_NAME,
    ComputeTarget,
    ExpertFormat,
    Qwen3MoeStreamingForCausalLMForiOS,
    StreamingBlock,
    expert_input_names,
    moe_block_function_name,
)

logger = logging.getLogger(__name__)

KV_CACHE_INTERLEAVE_FACTOR = BaseForCausalLMForiOS.KV_CACHE_INTERLEAVE_FACTOR

EMBEDDING_TABLE_CONSTRAINT = HardwareConstraints(
    AllocationType.IOSurface, interleave=[8, 1, 1], alignments=[1, 1, 1, 1]
)


def kv_cache_constraint(max_context_length: int) -> HardwareConstraints:
    """The dense iOS export's KV cache layout, so a runner can share one allocation."""
    return HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[1, 1, KV_CACHE_INTERLEAVE_FACTOR, 1, 1],
        alignments=[1, 1, 1, 1, KV_CACHE_INTERLEAVE_FACTOR * max_context_length, 1],
    )


def _ios_decomp_table() -> dict:
    """iOS decomposition table: keep ``silu`` undecomposed (it lowers to one fused op)."""
    table = torch.export.default_decompositions()
    table.pop(torch.ops.aten.silu.default)
    table.pop(torch.ops.aten.silu.out)
    return table


def _expert_reference_inputs(
    config: Any, expert_format: ExpertFormat, group_size: int
) -> tuple[torch.Tensor, ...]:
    k, d, f = config.num_experts_per_tok, config.hidden_size, config.moe_intermediate_size
    shapes = ((k, f, d), (k, f, d), (k, d, f))
    if expert_format is ExpertFormat.FLOAT16:
        return tuple(torch.zeros(s, dtype=torch.float16) for s in shapes)
    if expert_format is ExpertFormat.INT4_AFFINE_PACKED:
        codes = tuple(torch.zeros((*s[:-1], s[-1] // 2), dtype=torch.uint8) for s in shapes)
    else:
        codes = tuple(torch.zeros(s, dtype=torch.int8) for s in shapes)
    groups = tuple((*s[:-1], s[-1] // group_size) for s in shapes)
    scales = tuple(torch.ones(g, dtype=torch.float16) for g in groups)
    biases = tuple(torch.zeros(g, dtype=torch.float16) for g in groups)
    return (*codes, *scales, *biases)


def block_signature(
    block: StreamingBlock, config: Any, max_context_length: int, group_size: int = 64
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """Reference kwargs (in ``forward`` order) and graph input, state and output names."""
    d = config.hidden_size
    head_dim = getattr(config, "head_dim", None) or d // config.num_attention_heads
    kwargs: dict[str, Any] = {"hidden": torch.zeros(1, 1, 1, d, dtype=torch.float16)}
    inputs = [HIDDEN_INPUT_NAME]
    if block.prev_kind != "none":
        kwargs["expert_in"] = torch.zeros(1, 1, 1, d, dtype=torch.float16)
        inputs.append(EXPERT_IN_INPUT_NAME)
    if block.prev_kind == "moe":
        kwargs["experts"] = _expert_reference_inputs(config, block.expert_format, group_size)
        kwargs["route_weights"] = torch.full(
            (1, config.num_experts_per_tok), 1.0 / config.num_experts_per_tok, dtype=torch.float16
        )
        inputs += [*expert_input_names(block.expert_format), ROUTE_WEIGHTS_INPUT_NAME]
    if block.is_head:
        if block.tied:
            kwargs["embedding_table"] = None  # filled in by the caller
            inputs.append(EMBEDDING_TABLE_INPUT_NAME)
        return kwargs, inputs, [], [LOGITS_OUTPUT_NAME]

    cache = torch.zeros(
        config.num_hidden_layers,
        1,
        config.num_key_value_heads * head_dim,
        1,
        max_context_length,
        dtype=torch.float16,
    )
    kwargs.update(
        position_ids=torch.zeros(1, 1, dtype=torch.uint16),
        in_step=torch.zeros(1, dtype=torch.int32),
        causal_mask=torch.zeros(1, max_context_length, 1, 1, dtype=torch.float16),
        key_cache=cache,
        value_cache=cache.clone(),
    )
    inputs += [POSITION_IDS_INPUT_NAME, IN_STEP_INPUT_NAME, CAUSAL_MASK_INPUT_NAME]
    states = [KEY_CACHE_INPUT_NAME, VALUE_CACHE_INPUT_NAME]
    return kwargs, inputs, states, [HIDDEN_OUTPUT_NAME, EXPERT_IN_OUTPUT_NAME]


def function_names(model: Qwen3MoeStreamingForCausalLMForiOS) -> list[str]:
    """The block functions, in call order after the two embedding functions."""
    num_layers = model.config.num_hidden_layers
    return [moe_block_function_name(i) for i in range(num_layers)] + [MOE_HEAD_FUNCTION_NAME]


#: Graph inputs, states and outputs that the Neural Engine functions of one program may have in
#: total. Past about 255, the compiler places the remaining functions on the GPU without an
#: error, so a model with many blocks is split into several programs.
NEURAL_ENGINE_IO_BUDGET = 250


def plan_programs(
    model: Qwen3MoeStreamingForCausalLMForiOS,
    max_context_length: int,
    group_size: int = 64,
    io_budget: int = NEURAL_ENGINE_IO_BUDGET,
) -> list[list[str]]:
    """Split the block functions, in call order, into programs within ``io_budget`` each."""
    programs: list[list[str]] = [[]]
    used = 0
    for index, name in enumerate(function_names(model)):
        _, inputs, states, outputs = block_signature(
            model.blocks[index], model.config, max_context_length, group_size
        )
        count = len(inputs) + len(states) + len(outputs)
        if programs[-1] and used + count > io_budget:
            programs.append([])
            used = 0
        programs[-1].append(name)
        used += count
    return programs


async def export_streaming_moe(
    model: Qwen3MoeStreamingForCausalLMForiOS,
    max_context_length: int,
    group_size: int = 64,
    include_debug_info: bool = DEFAULT_INCLUDE_DEBUG_INFO,
    functions: list[str] | None = None,
    include_embeddings: bool = True,
) -> AIProgram:
    """Trace and convert the streaming model, or some of its block functions, to an ``AIProgram``.

    Args:
        model: A loaded float16 model; its ``expert_format`` selects the expert inputs.
        max_context_length: KV cache length (and causal mask length) of every block.
        group_size: Elements per scale/bias group of ``INT4_AFFINE`` expert inputs.
        include_debug_info: Convert in DEBUG mode.
        functions: Export only these block functions (all by default); see ``plan_programs``.
        include_embeddings: Also export ``load_embeddings`` and ``gather_embeddings``.

    Returns:
        The program, with the embedding table hardware constraints and, for the Neural Engine
        target, the iOS KV cache layout.
    """
    config = model.config
    if next(model.parameters()).dtype != torch.float16:
        raise ValueError("export a float16 model")
    names = function_names(model)
    selected = names if functions is None else [n for n in names if n in set(functions)]
    embedding_table = model.load_embeddings.embedding_table
    decomp_table = _ios_decomp_table()

    mode = TorchConverter.Mode.DEBUG if include_debug_info else TorchConverter.Mode.RELEASE
    converter = TorchConverter(mode=mode)
    register_custom_torch_lowering(converter)

    with torch.no_grad():
        if include_embeddings:
            _add_embedding_functions(converter, model, max_context_length)

        signatures: dict[str, list[str]] = {}
        for index, name in enumerate(names):
            if name not in selected:
                continue
            block = model.blocks[index]
            kwargs, inputs, states, outputs = block_signature(
                block, config, max_context_length, group_size
            )
            if "embedding_table" in kwargs:
                kwargs["embedding_table"] = embedding_table
            logger.info(f"Exporting {name}")
            program = torch.export.export(block, args=(), kwargs=kwargs)
            program = program.run_decompositions(decomp_table)
            remove_functionalization(program)
            converter.add_exported_program(
                program,
                input_names=inputs,
                state_names=states,
                output_names=outputs,
                entrypoint_name=name,
            )
            signatures[name] = inputs + states

    coreai_program: AIProgram = converter.to_coreai()

    if include_embeddings:
        for name in (LOAD_EMBEDDINGS_FUNCTION_NAME, GATHER_EMBEDDINGS_FUNCTION_NAME):
            coreai_program.set_hardware_constraints(
                name, {EMBEDDING_TABLE_INPUT_NAME: EMBEDDING_TABLE_CONSTRAINT}
            )
        coreai_program.set_static_shape_config(
            GATHER_EMBEDDINGS_FUNCTION_NAME, {'"1"': {TOKEN_IDS_INPUT_NAME: (1, 1)}}
        )
    cache = kv_cache_constraint(max_context_length)
    # A GPU program converts an interleaved state in full on every call, so the GPU target keeps
    # the caches plain; the Neural Engine needs the interleave.
    interleave_cache = model.compute_target is ComputeTarget.NEURAL_ENGINE
    for name, io in signatures.items():
        constraints: dict[str, HardwareConstraints] = {}
        if EMBEDDING_TABLE_INPUT_NAME in io:
            constraints[EMBEDDING_TABLE_INPUT_NAME] = EMBEDDING_TABLE_CONSTRAINT
        if interleave_cache and KEY_CACHE_INPUT_NAME in io:
            for state in (
                KEY_CACHE_INPUT_NAME,
                VALUE_CACHE_INPUT_NAME,
                KEY_CACHE_OUTPUT_NAME,
                VALUE_CACHE_OUTPUT_NAME,
            ):
                constraints[state] = cache
        if constraints:
            coreai_program.set_hardware_constraints(name, constraints)
        if KEY_CACHE_INPUT_NAME in io:
            place_state_reads_first(coreai_program, name)
    return coreai_program


def _add_embedding_functions(
    converter: TorchConverter, model: Qwen3MoeStreamingForCausalLMForiOS, max_context_length: int
) -> None:
    """Add ``load_embeddings`` and ``gather_embeddings`` (as in the dense iOS export)."""
    embedding_table = model.load_embeddings.embedding_table
    logger.info("Exporting load_embeddings and gather_embeddings")
    load_program = torch.export.export(model.load_embeddings, args=())
    # A static [1, 1] gather does not convert; trace a dynamic query length and
    # specialize it to 1 below, as the dense iOS export does.
    gather_program = torch.export.export(
        model.gather_embeddings,
        args=(torch.ones(1, 8, dtype=torch.int32), embedding_table),
        dynamic_shapes={
            "input_ids": {1: torch.export.Dim("seq_len", max=max_context_length)},
            "embedding_table": None,
        },
    )
    converter.add_exported_program(
        load_program,
        input_names=[],
        output_names=[LOAD_EMBEDDINGS_OUTPUT_NAME],
        entrypoint_name=LOAD_EMBEDDINGS_FUNCTION_NAME,
    )
    converter.add_exported_program(
        gather_program,
        input_names=[TOKEN_IDS_INPUT_NAME, EMBEDDING_TABLE_INPUT_NAME],
        output_names=[GATHERED_EMBEDDINGS_OUTPUT_NAME],
        entrypoint_name=GATHER_EMBEDDINGS_FUNCTION_NAME,
    )


#: Written beside the assets: which asset holds each function.
PROGRAMS_FILE = "programs.json"
#: Written beside the assets: every function's inputs, states and outputs.
FUNCTIONS_FILE = "functions.json"


def _describe_functions(asset_path: Path) -> dict[str, dict[str, dict[str, str]]]:
    summary = AIModelAsset.load(asset_path).summary(include_statistics=False)
    return {
        name: {
            "inputs": dict(summary.function_inputs(name)),
            "states": dict(summary.function_states(name)),
            "outputs": dict(summary.function_outputs(name)),
        }
        for name in summary.function_names
    }


async def save_streaming_programs(
    model: Qwen3MoeStreamingForCausalLMForiOS,
    max_context_length: int,
    output_dir: str | os.PathLike[str],
    group_size: int = 64,
    include_debug_info: bool = DEFAULT_INCLUDE_DEBUG_INFO,
    io_budget: int | None = None,
) -> list[Path]:
    """Export the model as one or more programs (``plan_programs``) and save them.

    Writes ``model.aimodel`` when every function fits one program, else ``model_<i>.aimodel``
    in call order (the first one also holds the embedding functions), plus ``programs.json``
    (``{"programs": [{"asset", "functions"}], "expert_format"}``, the format telling a runner
    how to write the expert inputs) and ``functions.json``. All programs share the
    KV cache layout, so a runner binds the same cache buffers to every block.

    ``io_budget`` defaults to ``NEURAL_ENGINE_IO_BUDGET`` for the Neural Engine target and to no
    limit (one program) for the GPU target.

    Returns:
        The saved asset paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if io_budget is None:
        io_budget = (
            NEURAL_ENGINE_IO_BUDGET
            if model.compute_target is ComputeTarget.NEURAL_ENGINE
            else sys.maxsize
        )
    plan = plan_programs(model, max_context_length, group_size, io_budget)
    paths: list[Path] = []
    listing: list[dict[str, Any]] = []
    described: dict[str, Any] = {}
    for index, functions in enumerate(plan):
        name = "model.aimodel" if len(plan) == 1 else f"model_{index}.aimodel"
        program = await export_streaming_moe(
            model,
            max_context_length,
            group_size=group_size,
            include_debug_info=include_debug_info,
            functions=functions,
            include_embeddings=index == 0,
        )
        path = output_dir / name
        if path.exists():
            shutil.rmtree(path)
        await asyncio.to_thread(program.save_asset, path)
        del program
        functions_here = _describe_functions(path)
        described.update(functions_here)
        listing.append({"asset": name, "functions": list(functions_here)})
        paths.append(path)
        logger.info(f"Saved {path} ({len(functions_here)} functions)")
    manifest = {"programs": listing, "expert_format": model.expert_format.value}
    (output_dir / PROGRAMS_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    (output_dir / FUNCTIONS_FILE).write_text(json.dumps(described, indent=2) + "\n")
    return paths
