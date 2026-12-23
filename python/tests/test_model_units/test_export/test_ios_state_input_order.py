# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The state inputs of the iOS transformer graphs are the first inputs the body reads.

``AIProgram.set_hardware_constraints`` emits the copy that strips a constrained tensor
input (the embedding table) ahead of the graph body, before the ``read_handle`` ops of the
KV-cache states. The compiled Neural Engine region takes its inputs in first-use order, so
the states then are not its first inputs, and the Neural Engine compiler in Xcode 27.0
disables its NDX path for the function. ``place_state_reads_first`` moves those copies
after the state reads.

These export tiny models through the Core AI converter and check the order in the lowered
program text, and that the reorder leaves the dataflow, and the outputs, unchanged.
"""

import asyncio
import functools
import hashlib
import importlib.util
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoConfig

from coreai_models._constants import EXTEND_FUNCTION_NAME, PROMPT_OPT_FUNCTION_NAME
from tests._runner_infra._deps import _HAS_COREAI, _MSG_COREAI_NOT_FOUND

pytestmark = pytest.mark.skipif(not _HAS_COREAI, reason=_MSG_COREAI_NOT_FOUND)

MAX_CTX = 256
_REPO_ROOT = Path(__file__).resolve().parents[4]

# --------------------------------------------------------------------------------------
# Program text
# --------------------------------------------------------------------------------------

_GRAPH = re.compile(r"^  coreai\.graph (?:\w+ )*@(\w+)\((.*)$")
_ARG_NAME = re.compile(r'%arg(\d+): [^%]*?\{[^{}]*?coreai\.name = "(\w+)"')
_VALUE = re.compile(r"%[\w$.\-]+(?:#\d+)?")
# A composite graph is named after its op and a random 8-letter suffix, which differs from
# export to export, e.g. `@rope_gather_lmvhodyh_spec_...`.
_COMPOSITE_SUFFIX = re.compile(r"(@\w+?)_[a-z]{8}(?=_spec|\(|\s|$)")


def _graphs(program) -> dict[str, tuple[dict[str, int], list[str]]]:
    """Each top-level graph's ``{input name: argument index}`` and body op lines."""
    graphs: dict[str, tuple[dict[str, int], list[str]]] = {}
    body: list[str] | None = None
    for line in str(program).splitlines():
        match = _GRAPH.match(line)
        if match:
            args = {name: int(idx) for idx, name in _ARG_NAME.findall(match.group(2))}
            body = []
            graphs[match.group(1)] = (args, body)
        elif line == "  }":
            body = None
        elif body is not None:
            body.append(line.strip())
    return graphs


def _transformer_graphs(program) -> dict[str, tuple[dict[str, int], list[str]]]:
    prefixes = (f"{EXTEND_FUNCTION_NAME}_", f"{PROMPT_OPT_FUNCTION_NAME}_")
    graphs = {name: g for name, g in _graphs(program).items() if name.startswith(prefixes)}
    assert graphs, "no transformer graphs in the program"
    return graphs


def _first_read_order(ops: list[str]) -> list[int]:
    """Argument indices in the order the body first reads them, constants skipped."""
    order: list[int] = []
    for op in ops:
        if "coreai.constant" in op:
            continue
        rhs = op.split(" = ", 1)[-1]
        for idx in re.findall(r"%arg(\d+)\b", rhs):
            if int(idx) not in order:
                order.append(int(idx))
    return order


def _state_positions(args: dict[str, int], ops: list[str], states) -> list[int]:
    """Where each state falls in the first-read order: ``[0, ..., n-1]`` when they lead."""
    order = _first_read_order(ops)
    return sorted(order.index(args[name]) for name in states if args[name] in order)


def _dataflow(ops: list[str]) -> Counter:
    """A multiset of ops, each keyed by its text with every operand replaced by the key
    of the op that defines it. Equal for two bodies that differ only in op order."""
    keys: dict[str, str] = {}
    ops_seen: Counter = Counter()

    def operand(match: re.Match) -> str:
        name = match.group(0)
        if name.startswith("%arg"):
            return name
        base, _, index = name.partition("#")
        return f"<{keys[base]}#{index}>"

    for op in ops:
        results, sep, rhs = op.partition(" = ")
        if not sep:
            results, rhs = "", op
        canonical = _COMPOSITE_SUFFIX.sub(r"\1", _VALUE.sub(operand, rhs))
        key = hashlib.sha256(canonical.encode()).hexdigest()
        ops_seen[key] += 1
        names = [r.split(":")[0] for r in results.split(", ") if r]
        for i, name in enumerate(names):
            keys[name] = f"{key}.{i}" if len(names) > 1 else key
    return ops_seen


# --------------------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------------------


def _tiny_config(model_type: str):
    cfg = AutoConfig.for_model(model_type)
    cfg.num_hidden_layers = 2
    cfg.hidden_size = 64
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.intermediate_size = 128
    cfg.vocab_size = 64
    cfg.max_position_embeddings = MAX_CTX
    # Tied, as for the small registry checkpoints: the transformer graph then computes the
    # logits from the embedding table, which is a constrained input.
    cfg.tie_word_embeddings = True
    return cfg


def _model_class(model_type: str):
    from coreai_models.models.ios.mistral import MistralForCausalLMForiOS
    from coreai_models.models.ios.olmo2 import Olmo2ForCausalLMForiOS
    from coreai_models.models.ios.qwen2 import Qwen2ForCausalLMForiOS
    from coreai_models.models.ios.qwen3 import Qwen3ForCausalLMForiOS

    return {
        "qwen3": Qwen3ForCausalLMForiOS,
        "qwen2": Qwen2ForCausalLMForiOS,
        "mistral": MistralForCausalLMForiOS,
        "olmo2": Olmo2ForCausalLMForiOS,
    }[model_type]


def _randomize(model: torch.nn.Module) -> None:
    """Noise in every weight, so no logit is structurally zero."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.numel() <= 1:
                continue  # quantization scale and zero point
            if param.is_floating_point():
                noise = torch.randn(param.shape, generator=generator) * 0.1
                param.copy_(1.0 + noise if "norm" in name else noise)
            else:
                param.copy_(torch.randint(-127, 128, param.shape, generator=generator))


def _export_ios(model_type: str, reorder: bool):
    import coreai_models.export.ios as ios

    torch.manual_seed(0)
    cfg = _tiny_config(model_type)
    model = _model_class(model_type)(cfg, model_device="cpu").to(torch.float16).eval()
    _randomize(model)
    model.gather_embeddings.scale.data.fill_(0.01)
    model.extend.emb_scale.data.fill_(0.01)

    export = functools.partial(
        ios.export_ios_model, model, cfg, SimpleNamespace(max_context_length=MAX_CTX)
    )
    if reorder:
        return asyncio.run(export()), model
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ios, "place_state_reads_first", lambda *_: None)
        return asyncio.run(export()), model


@functools.cache
def _exported(model_type: str, reorder: bool = True):
    return _export_ios(model_type, reorder)


def _load_recipe(name: str):
    spec = importlib.util.spec_from_file_location(
        f"{name}_state_order_recipe", _REPO_ROOT / "models" / name / "export.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export_gemma4():
    from tests.test_model_units.test_models.test_ios_layers.test_gemma4 import (
        Gemma4ForCausalLM,
        _build_quantized_ios_model,
        _make_config,
    )

    if Gemma4ForCausalLM is None:
        pytest.skip("gemma4 requires transformers>=5.5")
    from coreai_models.models.ios.gemma4_text import Gemma4ForCausalLMForiOS

    torch.manual_seed(0)
    cfg = _make_config()
    cfg.sliding_window = Gemma4ForCausalLMForiOS.SLIDING_WINDOW
    model = _build_quantized_ios_model(cfg, Gemma4ForCausalLM(cfg).state_dict()).half()
    recipe = _load_recipe("gemma4")
    program = asyncio.run(recipe._export_blocked_ladder(model, model.config, 1024))
    return program, Gemma4ForCausalLMForiOS


def _export_qwen3_5():
    from tests.test_model_units.test_models.test_ios_layers.test_qwen3_5 import (
        Qwen3_5ForCausalLM,
        tiny_config,
    )

    if Qwen3_5ForCausalLM is None:
        pytest.skip("qwen3_5 requires transformers>=5.5")
    from coreai_models.models.ios.qwen3_5 import Qwen3_5ForCausalLMForiOS

    torch.manual_seed(0)
    cfg = tiny_config(ctx=MAX_CTX)
    # The recurrent state interleaves its value-head axis by 8.
    cfg.linear_num_value_heads = 8
    model = Qwen3_5ForCausalLMForiOS(cfg, model_device="cpu").to(torch.float16).eval()
    recipe = _load_recipe("qwen3_5")
    program = asyncio.run(recipe._export_ladder(model, cfg, MAX_CTX))
    return program, Qwen3_5ForCausalLMForiOS


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------

FAMILIES = ("qwen3", "qwen2", "mistral", "olmo2")


def _assert_states_read_first(program, model_cls) -> None:
    states = model_cls.export_state_names()[EXTEND_FUNCTION_NAME]
    for name, (args, ops) in _transformer_graphs(program).items():
        positions = _state_positions(args, ops, states)
        assert positions, f"{name} reads no state"
        state_args = {args[state] for state in states}
        ahead = [i for i in _first_read_order(ops)[: positions[-1]] if i not in state_args]
        assert positions == list(range(len(positions))), (
            f"{name}: the states are read at positions {positions} of the body's inputs, "
            f"after arguments {ahead}"
        )


class TestStateInputsFirst:
    @pytest.mark.parametrize("model_type", FAMILIES)
    def test_states_are_the_first_inputs_read(self, model_type: str) -> None:
        program, model = _exported(model_type)
        _assert_states_read_first(program, type(model))

    @pytest.mark.parametrize("model_type", FAMILIES)
    def test_the_embedding_table_copy_follows_the_state_reads(self, model_type: str) -> None:
        """The decode graph still takes the table; only where its copy sits changes."""
        program, model = _exported(model_type)
        args, ops = _transformer_graphs(program)[f"{EXTEND_FUNCTION_NAME}_{MAX_CTX}_8"]
        table = f"%arg{args['embedding_table']}"
        copy = next(i for i, op in enumerate(ops) if f"copy_discarding_constraints({table})" in op)
        reads = [i for i, op in enumerate(ops) if "coreai.read_handle" in op]
        assert reads and copy > reads[1], (copy, reads)

    def test_without_the_reorder_the_table_is_read_first(self) -> None:
        """The converter's own order, which the rewrite exists to change."""
        program, model = _exported("qwen3", reorder=False)
        args, ops = _transformer_graphs(program)[f"{EXTEND_FUNCTION_NAME}_{MAX_CTX}_8"]
        assert _first_read_order(ops)[0] == args["embedding_table"]

    def test_gemma4_recipe(self) -> None:
        _assert_states_read_first(*_export_gemma4())

    def test_qwen3_5_recipe(self) -> None:
        _assert_states_read_first(*_export_qwen3_5())


class TestReorderKeepsResults:
    @pytest.mark.parametrize("model_type", FAMILIES)
    def test_dataflow_is_unchanged(self, model_type: str) -> None:
        """Every op keeps the same operands; only their order in the body moves."""
        before = _transformer_graphs(_exported(model_type, reorder=False)[0])
        after = _transformer_graphs(_exported(model_type)[0])
        assert before.keys() == after.keys()
        for name in before:
            assert before[name][0] == after[name][0], name
            assert _dataflow(before[name][1]) == _dataflow(after[name][1]), name

    @pytest.mark.parametrize("compute_unit", ["gpu", "neural_engine"])
    def test_logits_match_on_the_runtime(self, tmp_path: Path, compute_unit: str) -> None:
        """Two decode steps, the second reading the cache the first wrote.

        On the GPU the reordered program gives bitwise-equal logits. The Neural Engine runs the
        region whose input order the rewrite targets; there the two programs compile separately,
        so their float16 logits are compared within a tolerance.
        """
        import coreai.runtime as rt

        if not rt.SpecializationOptions.is_supported():
            pytest.skip("the Core AI runtime cannot run programs here")
        logits = {}
        for reorder in (False, True):
            program, model = _exported("qwen3", reorder)
            path = tmp_path / f"reorder_{reorder}.aimodel"
            program.save_asset(path)
            try:
                logits[reorder] = asyncio.run(_decode_twice(path, model.config, compute_unit))
            except Exception as error:  # no Neural Engine on this machine
                if compute_unit == "neural_engine" and "neural" in str(error).lower():
                    pytest.skip(f"the Neural Engine is not available: {error}")
                raise
        if compute_unit == "neural_engine":
            # The runtime prefers but cannot require the Neural Engine. A program it placed on the
            # GPU instead gives the GPU's logits bit for bit; then nothing here ran the region.
            gpu = asyncio.run(_decode_twice(tmp_path / "reorder_True.aimodel", model.config, "gpu"))
            if all(np.array_equal(a, b) for a, b in zip(gpu, logits[True], strict=True)):
                pytest.skip("the runtime ran the program on the GPU, not the Neural Engine")
        for before, after in zip(logits[False], logits[True], strict=True):
            assert np.isfinite(before).all() and np.isfinite(after).all()
            if compute_unit == "gpu":
                np.testing.assert_array_equal(before, after)
            else:
                np.testing.assert_allclose(after, before, atol=NEURAL_ENGINE_LOGIT_ATOL, rtol=0)

    def test_warmup_clears_a_nan_cache(self, tmp_path: Path) -> None:
        """A cache that starts all NaN decodes exactly as one that starts finite, so the warm-up
        covers every layer (one pass leaves the second layer's entries NaN)."""
        import coreai.runtime as rt

        if not rt.SpecializationOptions.is_supported():
            pytest.skip("the Core AI runtime cannot run programs here")
        program, model = _exported("qwen3")
        path = tmp_path / "reordered.aimodel"
        program.save_asset(path)
        clean = asyncio.run(_decode_twice(path, model.config))
        poisoned = asyncio.run(_decode_twice(path, model.config, poison_cache=True))
        for expected, got in zip(clean, poisoned, strict=True):
            assert np.isfinite(got).all()
            np.testing.assert_array_equal(got, expected)


#: Largest logit difference allowed between the reordered and the converter-order programs on the
#: Neural Engine, which compiles each separately (float16 logits of the tiny test model).
NEURAL_ENGINE_LOGIT_ATOL = 5e-2


async def _decode_twice(
    path: Path, config, compute_unit: str = "gpu", query_len: int = 8, poison_cache: bool = False
) -> list[np.ndarray]:
    import coreai.runtime as rt
    from coreai.authoring import AIModelAsset

    from coreai_models.primitives.ios.cache import causal_mask

    kind = {"gpu": rt.ComputeUnitKind.gpu, "neural_engine": rt.ComputeUnitKind.neural_engine}
    options = rt.SpecializationOptions.from_preferred_compute_unit_kind(kind[compute_unit]())
    generator = torch.Generator().manual_seed(1)
    async with AIModelAsset.load(path).executable(options) as aimodel:
        # The table the runner passes in: `load_embeddings`' output, in its constrained layout.
        (table,) = (await aimodel.load_function("load_embeddings")({})).values()
        extend = aimodel.load_function(f"{EXTEND_FUNCTION_NAME}_{MAX_CTX}_{query_len}")
        state = {
            name: rt.NDArray.from_descriptor(extend.desc.state_descriptor(name))
            for name in extend.desc.state_names
        }

        def hidden(generator: torch.Generator) -> torch.Tensor:
            return torch.randn(1, query_len, 1, config.hidden_size, generator=generator).half()

        async def step(offset: int, transformer_input: torch.Tensor) -> np.ndarray:
            inputs = {
                "transformer_input": transformer_input,
                "position_ids": torch.arange(offset, offset + query_len, dtype=torch.int32)
                .to(torch.uint16)
                .unsqueeze(0),
                "in_step": torch.tensor([offset], dtype=torch.int32),
                "causal_mask": causal_mask(MAX_CTX, query_len, offset, dtype=torch.float16),
            }
            arrays = {name: rt.NDArray(data=value.numpy()) for name, value in inputs.items()}
            arrays["embedding_table"] = table
            result = await extend(arrays, state=state)
            return result["out_logits"].numpy().copy()

        if poison_cache:
            # NaN inputs leave every slot of every layer's cache NaN: the worst a fresh buffer
            # can hold.
            nan = torch.full((1, query_len, 1, config.hidden_size), float("nan")).half()
            for offset in range(0, MAX_CTX, query_len):
                await step(offset, nan)
        # A fresh state buffer holds whatever its memory held, which can include NaN bit
        # patterns: a NaN key makes its score NaN even under the causal mask. Python cannot
        # zero the buffer on every runtime (an interleaved buffer has no DLPack or buffer
        # protocol view on newer Core AI frameworks), so the model writes every cache slot
        # first. One pass over the cache leaves only the first layer's entries finite: while
        # it runs, that layer still attends over slots not yet written, so its output, and the
        # next layer's keys and values computed from it, can be NaN. Each pass makes one more
        # layer finite, so there is one pass per layer. The measured steps then mask finite
        # values, which contribute exactly zero.
        warmup = torch.Generator().manual_seed(2)
        for _ in range(config.num_hidden_layers):
            for offset in range(0, MAX_CTX, query_len):
                await step(offset, hidden(warmup))
        return [await step(offset, hidden(generator)) for offset in (0, query_len)]


def test_dataflow_reads_value_names_with_dots():
    """Value names may contain `.`, `$` and `-`: one compiler names each result after its op
    (`%decomposable.broadcasting_mul`). The whole name must be read, or the operand lookup in
    `_dataflow` misses its defining op."""
    line = "%decomposable.broadcasting_mul = coreai.mul %arg0, %0#1, %a$b-c : tensor<1xf16>"
    assert _VALUE.findall(line) == ["%decomposable.broadcasting_mul", "%arg0", "%0#1", "%a$b-c"]
    ops = [
        "%decomposable.broadcasting_mul = coreai.mul %arg0, %arg0 : tensor<1xf16>",
        "%add.1 = coreai.add %decomposable.broadcasting_mul, %arg1 : tensor<1xf16>",
        "coreai.return %add.1 : tensor<1xf16>",
    ]
    # The same body under plain names: every operand resolves to the same defining op.
    plain = [
        "%0 = coreai.mul %arg0, %arg0 : tensor<1xf16>",
        "%1 = coreai.add %0, %arg1 : tensor<1xf16>",
        "coreai.return %1 : tensor<1xf16>",
    ]
    assert _dataflow(ops) == _dataflow(plain)
    # A different operand gives a different multiset, so a regex that dropped or merged
    # operands would not pass the check above.
    other = [plain[0], plain[1].replace("%arg1", "%arg2"), plain[2]]
    assert _dataflow(other) != _dataflow(plain)
