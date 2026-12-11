from __future__ import annotations

import shutil
from pathlib import Path

import coreai_torch
import torch
import torch.nn as nn
from coreai.authoring.types import AllocationType, HardwareConstraints

from coreai_models.export.mlir_ops import register_custom_torch_lowering, remove_functionalization
from coreai_models.export.paddleocr_vl.config import (
    BUCKETS,
    DECODER_CACHE_LENGTHS,
    DECODER_QUERY_LENGTHS,
    DECODER_REFERENCE_CACHE,
    DECODER_REFERENCE_Q,
    MAX_CONTEXT,
    PROJECTOR_NORM_BUCKETS,
)
from coreai_models.models.ios.paddleocr_vl import PaddleOCRDecoderCoreAI

from .conversion import add_named_exported_program, decompose_exported_program
from .inputs import (
    make_decoder_dynamic_shapes,
    make_decoder_example,
)


def save_ai_program(
    ai_program,
    output_path: Path,
):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    remove_path(output_path)

    print(f"SAVE {output_path.name}")

    ai_program.save_asset(output_path)

    size = directory_size_bytes(output_path)

    print(
        "saved:",
        output_path,
    )

    print(f"size : {size / (1024**2):.2f} MiB")


def require_shape(
    tensor: torch.Tensor,
    expected: tuple[int, ...],
    name: str,
):
    actual = tuple(tensor.shape)

    if actual != tuple(expected):
        raise RuntimeError(f"{name} shape mismatch: {actual} vs {expected}")


def export_projector_norm_multibucket(
    model: nn.Module,
    bucket_inputs: dict[
        int,
        tuple[torch.Tensor, ...],
    ],
    output_path: Path,
    *,
    mode,
):
    print("EXPORT PROJECTOR NORM MULTI-N")

    converter = coreai_torch.TorchConverter(mode=mode)

    for n in PROJECTOR_NORM_BUCKETS:
        inputs = bucket_inputs[n]

        with torch.no_grad():
            output = model(*inputs)

        require_shape(
            output,
            (
                1,
                n,
                1152,
            ),
            f"projector norm n{n}",
        )

        print(f"projector norm n{n} sanity OK")

        ep = torch.export.export(
            model,
            args=inputs,
            strict=False,
        )

        ep = decompose_exported_program(ep)

        add_named_exported_program(
            converter,
            ep,
            entrypoint_name=f"n{n}",
            input_names=[
                "vision_hidden_states",
            ],
            output_names=[
                "normalized_vision_hidden_states",
            ],
        )

    save_ai_program(
        converter.to_coreai(),
        output_path,
    )


def export_projector_mlp_multibucket(
    model: nn.Module,
    bucket_inputs: dict[
        int,
        tuple[torch.Tensor, ...],
    ],
    output_path: Path,
    *,
    mode,
):
    print("EXPORT PROJECTOR MLP MULTI-N")

    converter = coreai_torch.TorchConverter(mode=mode)

    for n in BUCKETS:
        inputs = bucket_inputs[n]

        with torch.no_grad():
            output = model(*inputs)

        require_shape(
            output,
            (
                1,
                1024,
                1,
                n // 4,
            ),
            f"projector MLP n{n}",
        )

        print(f"projector MLP n{n} sanity OK")

        ep = torch.export.export(
            model,
            args=inputs,
            strict=False,
        )

        ep = decompose_exported_program(ep)

        add_named_exported_program(
            converter,
            ep,
            entrypoint_name=f"n{n}",
            input_names=[
                "projector_mlp_input",
            ],
            output_names=[
                "image_embeddings_bc1s",
            ],
        )

    save_ai_program(
        converter.to_coreai(),
        output_path,
    )


def export_embedding(
    model: nn.Module,
    output_path: Path,
    *,
    mode,
):
    print("EXPORT TOKEN EMBEDDING")

    ref_ids = torch.tensor(
        [
            [
                1,
                2,
                3,
                4,
            ]
        ],
        dtype=torch.int32,
    )

    seq_dim = torch.export.Dim(
        "token_seq",
        min=1,
        max=MAX_CONTEXT,
    )

    ep = torch.export.export(
        model,
        args=(ref_ids,),
        dynamic_shapes=(
            {
                1: seq_dim,
            },
        ),
        strict=False,
    )

    ep = decompose_exported_program(ep)

    converter = coreai_torch.TorchConverter(mode=mode)

    converter.add_exported_program(
        ep,
        input_names=[
            "token_ids",
        ],
        output_names=[
            "token_embeddings",
        ],
    )

    save_ai_program(converter.to_coreai(), output_path)


def export_decoder_stateful(
    model: PaddleOCRDecoderCoreAI,
    config,
    output_path: Path,
    *,
    blockwise_int4: bool = False,
    mode,
):
    print("EXPORT STATEFUL DECODER DYNAMIC -> CORE AI STATIC SPECIALIZATIONS")

    hidden_size = int(config.hidden_size)

    head_dim = int(config.head_dim)

    num_layers = int(config.num_hidden_layers)

    vocab_size = int(config.vocab_size)

    kv_channels = int(config.num_key_value_heads) * head_dim

    # =========================================================================
    # Decomposition table
    # =========================================================================

    # Match Apple's iOS export path:
    # keep SiLU intact.
    decomp_table = torch.export.default_decompositions()

    decomp_table.pop(
        torch.ops.aten.silu.default,
        None,
    )

    decomp_table.pop(
        torch.ops.aten.silu.out,
        None,
    )

    dynamic_shapes = make_decoder_dynamic_shapes()

    def make_forward_inputs():
        example = make_decoder_example(
            config,
            q_len=DECODER_REFERENCE_Q,
            cache_len=DECODER_REFERENCE_CACHE,
            in_step=0,
        )

        return {
            "transformer_input": example[0],
            "rope_cos": example[1],
            "rope_sin": example[2],
            "in_step": example[3],
            "causal_mask": example[4],
            "key_cache": example[5],
            "value_cache": example[6],
        }

    def require_exported_user_output_shape(
        program,
        *,
        rank: int,
        static_dims: dict[int, int],
        label: str,
    ) -> None:
        """
        Validate torch.export output shape using FakeTensor metadata only.

        No real model execution is performed here.
        """

        user_outputs = tuple(program.graph_signature.user_outputs)

        if len(user_outputs) != 1:
            raise RuntimeError(f"{label}: expected exactly one user output; got {user_outputs}")

        output_name = user_outputs[0]

        nodes = {node.name: node for node in program.graph_module.graph.nodes}

        node = nodes.get(output_name)

        if node is None:
            raise RuntimeError(f"{label}: output node not found: {output_name}")

        value = node.meta.get("val")

        shape = getattr(
            value,
            "shape",
            None,
        )

        if shape is None:
            raise RuntimeError(f"{label}: exported output has no FakeTensor shape metadata")

        shape = tuple(shape)

        if len(shape) != rank:
            raise RuntimeError(f"{label}: rank mismatch; expected={rank} actual={shape}")

        for axis, expected in static_dims.items():
            actual = shape[axis]

            try:
                actual_int = int(actual)
            except Exception as exc:
                raise RuntimeError(
                    f"{label}: axis {axis} expected static {expected}, got symbolic {actual}"
                ) from exc

            if actual_int != expected:
                raise RuntimeError(
                    f"{label}: axis {axis} mismatch; expected={expected} actual={actual_int}"
                )

        print(
            f"{label} metadata OK:",
            shape,
        )

    # =========================================================================
    # Dynamic extend
    # =========================================================================

    print("TORCH.EXPORT DYNAMIC EXTEND")

    model.set_prefill_mode(False)

    extend_inputs = make_forward_inputs()

    # Validate output metadata from the export without a full eager decoder pass.
    extend_program = torch.export.export(
        model,
        args=(),
        kwargs=extend_inputs,
        dynamic_shapes=dynamic_shapes,
        # IMPORTANT:
        #
        # Our Torch 2.9 probe passed this exact
        # KVCacheHandler + SDPA dynamic path with
        # strict=False.
        strict=False,
    ).run_decompositions(decomp_table)

    remove_functionalization(extend_program)

    require_exported_user_output_shape(
        extend_program,
        rank=3,
        static_dims={
            0: 1,
            2: vocab_size,
        },
        label="dynamic extend exported output",
    )

    print("dynamic extend torch.export OK")

    print(
        "extend range constraints:",
        extend_program.range_constraints,
    )

    # =========================================================================
    # Dynamic prompt_opt
    # =========================================================================

    print("TORCH.EXPORT DYNAMIC PROMPT_OPT")

    model.set_prefill_mode(True)

    prompt_inputs = make_forward_inputs()

    # Same rule as extend: avoid a second full real-tensor execution of
    # the finalized W8 decoder. Validate the exported FakeTensor metadata
    # after torch.export instead.

    prompt_program = torch.export.export(
        model,
        args=(),
        kwargs=prompt_inputs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
    ).run_decompositions(decomp_table)

    remove_functionalization(prompt_program)

    require_exported_user_output_shape(
        prompt_program,
        rank=0,
        static_dims={},
        label="dynamic prompt_opt exported output",
    )

    print("dynamic prompt_opt torch.export OK")

    print(
        "prompt_opt range constraints:",
        prompt_program.range_constraints,
    )

    model.set_prefill_mode(False)

    # =========================================================================
    # Convert TWO dynamic programs to Core AI
    # =========================================================================

    print("CONVERT DYNAMIC DECODER TO CORE AI")

    converter = coreai_torch.TorchConverter(mode=mode)

    # -------------------------------------------------------------------------
    # Existing Core AI custom lowering:
    #   immutable_slice_update etc.
    # -------------------------------------------------------------------------

    register_custom_torch_lowering(converter)

    # -------------------------------------------------------------------------
    # IMPORTANT:
    #
    # TorchMetalKernel creates:
    #
    #   coreai_metal_kernels::
    #       paddleocr_q8_block32_gemm.default
    #
    # The SAME converter that receives the ExportedPrograms must have
    # this kernel registered BEFORE add_exported_program().
    # -------------------------------------------------------------------------

    input_names = [
        "transformer_input",
        "rope_cos",
        "rope_sin",
        "in_step",
        "causal_mask",
    ]

    state_names = [
        "key_cache",
        "value_cache",
    ]

    # -------------------------------------------------------------------------
    # Only now stage the exported programs.
    # -------------------------------------------------------------------------

    add_named_exported_program(
        converter,
        extend_program,
        entrypoint_name="extend",
        input_names=input_names,
        state_names=state_names,
        output_names=[
            "logits",
        ],
    )

    add_named_exported_program(
        converter,
        prompt_program,
        entrypoint_name="prompt_opt",
        input_names=input_names,
        state_names=state_names,
        output_names=[
            "prefill_marker",
        ],
    )

    # -------------------------------------------------------------------------
    # Do NOT recreate TorchConverter below this point.
    # -------------------------------------------------------------------------

    program = converter.to_coreai()

    print("dynamic decoder conversion OK")

    # =========================================================================
    # Core AI static shape specializations
    #
    # PyTorch has only:
    #
    #   extend
    #   prompt_opt
    #
    # The final prompt block uses extend to obtain logits.
    print("SET STATIC SHAPE CONFIG")

    forward_static_cfg: dict[
        str,
        dict[
            str,
            tuple[int, ...],
        ],
    ] = {}

    prompt_static_cfg = {}
    query_lengths = (1, *DECODER_QUERY_LENGTHS, 256) if blockwise_int4 else DECODER_QUERY_LENGTHS
    for cache_len in DECODER_CACHE_LENGTHS:
        for q_len in query_lengths:
            # IMPORTANT:
            # Apple API expects this quoted specialization-name syntax.
            specialization_name = f'"{cache_len}_{q_len}"'

            shapes = {
                "transformer_input": (
                    1,
                    q_len,
                    1,
                    hidden_size,
                ),
                "rope_cos": (
                    1,
                    1,
                    q_len,
                    head_dim,
                ),
                "rope_sin": (
                    1,
                    1,
                    q_len,
                    head_dim,
                ),
                "causal_mask": (
                    1,
                    cache_len,
                    1,
                    q_len,
                ),
                "key_cache": (
                    num_layers,
                    1,
                    kv_channels,
                    1,
                    cache_len,
                ),
                "value_cache": (
                    num_layers,
                    1,
                    kv_channels,
                    1,
                    cache_len,
                ),
            }

            if q_len != 256:
                forward_static_cfg[specialization_name] = shapes
            if q_len in (64, 256):
                prompt_static_cfg[specialization_name] = shapes

            print(
                "static specialization:",
                (f"{cache_len}_{q_len}"),
            )

    # =========================================================================
    # iOS KV IOSurface constraints
    # =========================================================================

    cache_constraints = HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[
            1,
            1,
            8,
            1,
            1,
        ],
        # Keep the backing alignment based on the maximum context.
        # This matches Apple's current iOS export recipe.
        alignments=[
            1,
            1,
            1,
            1,
            8 * MAX_CONTEXT,
            1,
        ],
    )

    state_constraints = {
        "key_cache": cache_constraints,
        "new_k_cache": cache_constraints,
        "value_cache": cache_constraints,
        "new_v_cache": cache_constraints,
    }

    # Constraints are attached to the BASE entrypoints.
    program.set_hardware_constraints(
        "extend",
        state_constraints,
    )

    program.set_hardware_constraints(
        "prompt_opt",
        state_constraints,
    )

    # Specialization replaces the base graphs and inherits their cache constraints.
    program.set_static_shape_config("extend", forward_static_cfg)
    program.set_static_shape_config("prompt_opt", prompt_static_cfg)
    save_ai_program(program, output_path)

    print("DECODER EXPORT DONE")

    print("base entrypoints:")

    print("  extend")

    print("  prompt_opt")

    print("specializations:")

    for cache_len in DECODER_CACHE_LENGTHS:
        for q_len in query_lengths:
            print(
                " ",
                (f"{cache_len}_{q_len}"),
            )


def remove_path(path: Path):
    if not path.exists():
        return

    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0

    if path.is_file():
        return path.stat().st_size

    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
