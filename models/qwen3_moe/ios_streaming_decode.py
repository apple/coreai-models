#!/usr/bin/env python3
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Greedy decode through an exported streaming Qwen3-MoE with Core AI, checked against PyTorch.

Runs the program's functions on this Mac with the host side of the streaming contract: float32
routing with ``coreai_models.primitives.moe_routing.route`` and the selected experts read from the
sidecar for every layer and token. The PyTorch reference runs the same block functions eagerly
over the same weights (the int8 embedding table, the 4-bit experts dequantized in the reference's
dtype).

    uv run models/qwen3_moe/ios_streaming_decode.py --model yujiepan/qwen3-moe-tiny-random \\
        --export-dir outputs/qwen3_moe_streaming --compute neural-engine \\
        --prompt-ids 9707,11,1879 --new-tokens 32 --reference float16 float32

The programs listed in ``<export-dir>/programs.json`` are specialized at load for ``--compute``.
Prompt tokens are fed one at a time through the decode functions, in both the program and the
reference.
"""

import argparse
import asyncio
import contextlib
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

from coreai_models._constants import (
    CAUSAL_MASK_INPUT_NAME,
    EMBEDDING_TABLE_INPUT_NAME,
    GATHER_EMBEDDINGS_FUNCTION_NAME,
    GATHERED_EMBEDDINGS_OUTPUT_NAME,
    IN_STEP_INPUT_NAME,
    LOAD_EMBEDDINGS_FUNCTION_NAME,
    LOAD_EMBEDDINGS_OUTPUT_NAME,
    POSITION_IDS_INPUT_NAME,
    TOKEN_IDS_INPUT_NAME,
)
from coreai_models.export.ios_streaming_moe import PROGRAMS_FILE
from coreai_models.models.ios.qwen3_moe import (
    EXPERT_IN_INPUT_NAME,
    EXPERT_IN_OUTPUT_NAME,
    HIDDEN_INPUT_NAME,
    HIDDEN_OUTPUT_NAME,
    LOGITS_OUTPUT_NAME,
    MOE_HEAD_FUNCTION_NAME,
    ROUTE_WEIGHTS_INPUT_NAME,
    ExpertFormat,
    ExpertSidecar,
    Qwen3MoeStreamingForCausalLMForiOS,
    expert_input_names,
    moe_block_function_name,
    moe_layer_indices,
)
from coreai_models.primitives.ios.cache import causal_mask
from coreai_models.primitives.moe_routing import RouterConfig

logger = logging.getLogger("qwen3_moe.ios_streaming_decode")

COMPUTE_KINDS = {
    "neural-engine": ComputeUnitKind.neural_engine,
    "gpu": ComputeUnitKind.gpu,
    "cpu": ComputeUnitKind.cpu,
}  # factories: call to get the kind


def _nd(value: torch.Tensor | np.ndarray) -> NDArray:
    if isinstance(value, torch.Tensor):
        value = value.detach().contiguous().numpy()
    return NDArray(data=np.ascontiguousarray(value))


def _zero(array: NDArray) -> None:
    """Zero a runtime-allocated buffer.

    An interleaved buffer reports its interleave groups' strides, which overrun the buffer if
    read as a dense array, so it is zeroed as the flat run of elements its outer stride covers.
    """
    view = np.from_dlpack(array._tensor.to_dlpack())
    count = view.shape[0] * view.strides[0] // view.itemsize
    np.lib.stride_tricks.as_strided(view, shape=(count,), strides=(view.itemsize,))[...] = 0


def _router_config(config) -> RouterConfig:
    return RouterConfig(
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        scoring="softmax",
        normalize_top_k=bool(config.norm_topk_prob),
    )


class CoreAIStreamingDecoder:
    """The host loop of the streaming contract over the loaded Core AI program(s)."""

    def __init__(
        self,
        models: AIModel | list[AIModel],
        sidecar: ExpertSidecar,
        config,
        max_context_length: int,
        expert_format: ExpertFormat,
    ) -> None:
        models = models if isinstance(models, list) else [models]
        self.sidecar = sidecar
        self.config = config
        self.max_context_length = max_context_length
        self.expert_format = expert_format
        self.moe_layers = set(moe_layer_indices(config))
        self.router_config = _router_config(config)

        owner = {name: model for model in models for name in model.function_names}

        def load(name: str):
            return owner[name].load_function(name)

        gather = [n for n in owner if n.startswith(GATHER_EMBEDDINGS_FUNCTION_NAME)]
        self.load_fn = load(LOAD_EMBEDDINGS_FUNCTION_NAME)
        self.gather_fn = load(gather[0])
        num_layers = config.num_hidden_layers
        self.block_fns = [load(moe_block_function_name(i)) for i in range(num_layers)]
        self.head_fn = load(MOE_HEAD_FUNCTION_NAME)
        # The caches take the runtime's constrained (interleaved) layout, so they are allocated
        # from the block's state descriptors and shared by every block.
        desc = self.block_fns[0].desc
        self.state = {
            name: NDArray.from_descriptor(desc.state_descriptor(name)) for name in desc.state_names
        }
        for array in self.state.values():
            _zero(array)
        self.embedding_table: NDArray | None = None

    async def _expert_inputs(self, layer: int, expert_in: np.ndarray) -> dict[str, NDArray]:
        ids, weights = self.sidecar.routing(
            layer, torch.from_numpy(expert_in.astype(np.float32)), self.router_config
        )
        tensors = self.sidecar.expert_inputs(layer, ids, self.expert_format)
        inputs = {
            n: _nd(t) for n, t in zip(expert_input_names(self.expert_format), tensors, strict=True)
        }
        inputs[ROUTE_WEIGHTS_INPUT_NAME] = _nd(weights.to(torch.float16))
        return inputs

    async def step(self, token: int, position: int) -> np.ndarray:
        """Logits ``(vocab,)`` for ``token`` at ``position``."""
        if self.embedding_table is None:
            self.embedding_table = (await self.load_fn({}))[LOAD_EMBEDDINGS_OUTPUT_NAME]
        out = await self.gather_fn(
            {
                TOKEN_IDS_INPUT_NAME: _nd(torch.tensor([[token]], dtype=torch.int32)),
                EMBEDDING_TABLE_INPUT_NAME: self.embedding_table,
            }
        )
        hidden = out[GATHERED_EMBEDDINGS_OUTPUT_NAME].numpy()
        attention = {
            POSITION_IDS_INPUT_NAME: _nd(torch.tensor([[position]]).to(torch.uint16)),
            IN_STEP_INPUT_NAME: _nd(torch.tensor([position], dtype=torch.int32)),
            CAUSAL_MASK_INPUT_NAME: _nd(
                causal_mask(self.max_context_length, 1, position, dtype=torch.float16)
            ),
        }
        out = await self.block_fns[0](
            {HIDDEN_INPUT_NAME: _nd(hidden), **attention}, state=self.state
        )
        hidden, expert_in = out[HIDDEN_OUTPUT_NAME].numpy(), out[EXPERT_IN_OUTPUT_NAME].numpy()
        num_layers = self.config.num_hidden_layers
        for index in range(1, num_layers + 1):
            inputs = {
                HIDDEN_INPUT_NAME: _nd(hidden),
                EXPERT_IN_INPUT_NAME: _nd(expert_in),
            }
            if index - 1 in self.moe_layers:
                inputs.update(await self._expert_inputs(index - 1, expert_in))
            if index == num_layers:
                if self.config.tie_word_embeddings:
                    inputs[EMBEDDING_TABLE_INPUT_NAME] = self.embedding_table
                out = await self.head_fn(inputs)
                return out[LOGITS_OUTPUT_NAME].numpy().reshape(-1).astype(np.float32)
            out = await self.block_fns[index]({**inputs, **attention}, state=self.state)
            hidden, expert_in = out[HIDDEN_OUTPUT_NAME].numpy(), out[EXPERT_IN_OUTPUT_NAME].numpy()
        raise AssertionError("unreachable")


async def greedy_coreai(
    decoder: CoreAIStreamingDecoder, prompt: list[int], new_tokens: int
) -> tuple[list[int], list[np.ndarray], float]:
    """Greedy tokens, the logits of every generated step, and decode seconds per token."""
    logits = None
    for position, token in enumerate(prompt):
        logits = await decoder.step(token, position)
    tokens, rows = [], []
    start = time.time()
    for i in range(new_tokens):
        rows.append(logits)
        tokens.append(int(np.argmax(logits)))
        if i + 1 < new_tokens:
            logits = await decoder.step(tokens[-1], len(prompt) + i)
    return tokens, rows, (time.time() - start) / max(new_tokens - 1, 1)


@torch.no_grad()
def greedy_reference(
    model: Qwen3MoeStreamingForCausalLMForiOS,
    prompt: list[int],
    new_tokens: int,
    max_context_length: int,
) -> tuple[list[int], list[np.ndarray]]:
    """Greedy tokens and logits from the eager block functions (host routing in float32)."""
    dtype = next(model.parameters()).dtype
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    shape = (
        model.config.num_hidden_layers,
        1,
        model.config.num_key_value_heads * head_dim,
        1,
        max_context_length,
    )
    key_cache, value_cache = torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)

    def step(token: int, position: int) -> np.ndarray:
        logits = model(
            torch.tensor([[token]], dtype=torch.int32),
            torch.tensor([[position]]).to(torch.uint16),
            torch.tensor([position], dtype=torch.int32),
            causal_mask(max_context_length, 1, position, dtype=dtype),
            key_cache,
            value_cache,
        )
        return logits.reshape(-1).to(torch.float32).numpy()

    logits = None
    for position, token in enumerate(prompt):
        logits = step(token, position)
    tokens, rows = [], []
    for i in range(new_tokens):
        rows.append(logits)
        tokens.append(int(np.argmax(logits)))
        if i + 1 < new_tokens:
            logits = step(tokens[-1], len(prompt) + i)
    return tokens, rows


def compare(name: str, ref_tokens: list[int], ref_rows, tokens: list[int], rows) -> dict:
    """Matched prefix length and logit differences of ``tokens`` against a reference."""
    matched = 0
    for a, b in zip(ref_tokens, tokens, strict=False):
        if a != b:
            break
        matched += 1
    diffs = [
        float(np.abs(a - b).max()) for a, b in zip(ref_rows[:matched], rows[:matched], strict=True)
    ]
    out = {
        "reference": name,
        "matched": matched,
        "total": len(ref_tokens),
        "max_abs_logit_diff": max(diffs) if diffs else None,
    }
    if matched < len(ref_tokens):
        row = ref_rows[matched]
        top2 = np.sort(row)[-2:]
        out["first_mismatch_ref_margin"] = float(top2[1] - top2[0])
    return out


def first_route_difference(
    reference: list, routes: list, moe_layers_per_call: int, prompt_len: int
) -> dict | None:
    """The first routing decision where the program picks a different set of experts.

    Both lists hold ``(layer, ids, gap)`` per routing call (see ``ExpertSidecar.routing``);
    ``gap`` is the router logit margin between the last selected and the best unselected expert.
    """
    for i, (ref, got) in enumerate(zip(reference, routes, strict=False)):
        if sorted(ref[1]) != sorted(got[1]):
            call = i // max(moe_layers_per_call, 1)
            return {
                "call": call,
                "generated_step": call - prompt_len + 1,
                "layer": ref[0],
                "reference_ids": ref[1],
                "ids": got[1],
                "reference_gap": ref[2],
                "gap": got[2],
            }
    return None


def load_reference_model(
    model_id: str, max_context_length: int, sidecar: ExpertSidecar
) -> Qwen3MoeStreamingForCausalLMForiOS:
    model = Qwen3MoeStreamingForCausalLMForiOS.from_hf(
        model_id, max_context_length=max_context_length, target_dtype=torch.float16
    ).eval()
    model.routed_experts.clear()
    model.attach_experts(sidecar)
    return model


@contextlib.asynccontextmanager
async def load_programs(export_dir: str | Path, compute: str):
    """Load every program of an export (``programs.json``), specialized for ``compute``."""
    export_dir = Path(export_dir)
    listing = json.loads((export_dir / PROGRAMS_FILE).read_text())["programs"]
    options = SpecializationOptions.from_preferred_compute_unit_kind(COMPUTE_KINDS[compute]())
    async with contextlib.AsyncExitStack() as stack:
        models = [
            await stack.enter_async_context(
                AIModelAsset.load(export_dir / entry["asset"]).executable(options)
            )
            for entry in listing
        ]
        yield models


def float32_copy(
    model: Qwen3MoeStreamingForCausalLMForiOS,
) -> Qwen3MoeStreamingForCausalLMForiOS:
    """A float32 copy of ``model`` over the same weights and expert source."""
    source, model.expert_source = model.expert_source, None
    try:
        copied = copy.deepcopy(model).float()
    finally:
        model.expert_source = source
    copied.attach_experts(source)
    return copied


async def run(args: argparse.Namespace) -> dict:
    export_dir = Path(args.export_dir)
    sidecar = ExpertSidecar(export_dir)
    model16 = load_reference_model(args.model, args.max_context_length, sidecar)
    expert_format = ExpertFormat(args.expert_format or export_expert_format(export_dir))
    model16.set_expert_format(ExpertFormat.INT4_AFFINE)
    prompt = [int(t) for t in args.prompt_ids.split(",")]

    references, routes = {}, {}
    for name in args.reference:
        model = model16 if name == "float16" else float32_copy(model16)
        start = time.time()
        sidecar.record = routes[name] = []
        references[name] = greedy_reference(model, prompt, args.new_tokens, args.max_context_length)
        logger.info(f"reference {name}: {time.time() - start:.1f} s {references[name][0]}")

    start = time.time()
    async with load_programs(export_dir, args.compute) as aimodels:
        load_s = time.time() - start
        decoder = CoreAIStreamingDecoder(
            aimodels, sidecar, model16.config, args.max_context_length, expert_format
        )
        sidecar.record = coreai_routes = []
        tokens, rows, per_token_s = await greedy_coreai(decoder, prompt, args.new_tokens)
    sidecar.record = None
    logger.info(f"Core AI tokens: {tokens}")

    result = {
        "export_dir": str(export_dir),
        "compute": args.compute,
        "prompt_ids": prompt,
        "tokens": tokens,
        "load_s": load_s,
        "decode_s_per_token": per_token_s,
        "comparisons": [
            {
                **compare(n, *references[n], tokens, rows),
                "first_route_difference": first_route_difference(
                    routes[n], coreai_routes, len(decoder.moe_layers), len(prompt)
                ),
            }
            for n in references
        ],
        "reference_tokens": {n: r[0] for n, r in references.items()},
    }
    return result


def export_expert_format(export_dir: Path) -> ExpertFormat:
    """The expert format ``programs.json`` names (``INT4_AFFINE`` for an export without one)."""
    manifest = export_dir / "programs.json"
    if manifest.exists():
        return ExpertFormat(json.loads(manifest.read_text()).get("expert_format", "int4_affine"))
    return ExpertFormat.INT4_AFFINE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Checkpoint the export was made from")
    parser.add_argument(
        "--export-dir", required=True, help="Output of export_ios.py (programs and sidecar)"
    )
    parser.add_argument("--compute", choices=sorted(COMPUTE_KINDS), default="neural-engine")
    parser.add_argument("--max-context-length", type=int, default=512)
    parser.add_argument(
        "--expert-format",
        choices=[f.value for f in ExpertFormat],
        default=None,
        help="How the blocks take expert weights (default: the export's, from programs.json)",
    )
    parser.add_argument("--prompt-ids", required=True, help="Comma-separated token ids")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument(
        "--reference", nargs="*", choices=["float16", "float32"], default=["float16", "float32"]
    )
    parser.add_argument("--json", help="Write the result here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    result = asyncio.run(run(args))
    text = json.dumps(result, indent=2)
    if args.json:
        Path(args.json).write_text(text + "\n")
    print(json.dumps(result["comparisons"], indent=2))
    ok = all(c["matched"] == c["total"] for c in result["comparisons"])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
