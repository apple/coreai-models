# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
macOS model export pipeline.

Exports a PyTorch LLM model to a Core AI AIProgram via:
torch.export -> decompose -> defunctionalize -> TorchConverter -> optimize.

The result carries one entrypoint, ``main``, or two when the model opts into
``exports_prefill_graph``: ``main`` for decode, ``prefill`` for the prompt. An eager
module is traced twice for that -- the second time with prefill mode on, so it returns
nothing and the LM head drops out. A flattened graph module has no prefill mode left to
set, so the one trace is staged twice instead, the second time with its non-state
outputs trimmed off, which leaves the LM head dead.
"""

import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import coreai_torch
import torch
from coreai.authoring import AIProgram
from coreai_torch._utils import _find_all_custom_op_nodes
from torch.export.graph_signature import ExportGraphSignature, OutputKind

from coreai_models._constants import (
    DEFAULT_INCLUDE_DEBUG_INFO,
    MAIN_GRAPH_NAME,
    PREFILL_GRAPH_NAME,
    TRACE_KV_CACHE_SEQ_LEN,
)
from coreai_models.export.externalize import (
    EXTERNALIZE_SPECS,
    subexport_and_restore,
)
from coreai_models.export.mlir_ops import (
    register_custom_torch_lowering,
    remove_functionalization,
)
from coreai_models.export.phases import log_export_phase
from coreai_models.models.base import BaseForCausalLM, TraceSpec

logger = logging.getLogger(__name__)

#: Batch size a *dynamic* batch graph is traced at. Must be >= 2 (torch.export specializes a
#: size-1 dim) and strictly below the declared max, so the batch axis stays symbolic.
_DYNAMIC_BATCH_TRACE_SIZE = 2


def _build_reference_inputs(
    model: BaseForCausalLM,
    config,
    target_dtype: torch.dtype,
    max_context_length: int,
    dynamic_max_batch_size: int | None = None,
) -> tuple[dict[str, Any], dict]:
    """Reference inputs and dynamic shapes for macOS export.

    Thin wrapper over the model's export-contract hooks, where the per-model variation
    lives. Returns ``(reference_inputs, dynamic_shapes)``.

    ``dynamic_max_batch_size``, when set, declares a dynamic ``batch`` Dim up to that max,
    tracing at the minimum valid size (2) so torch.export does not specialize the batch
    axis; otherwise the model traces single-batch (the single-sequence contract).
    """
    # Trace at the minimum valid batch for a dynamic batch dim; else single-batch.
    trace_batch = _DYNAMIC_BATCH_TRACE_SIZE if dynamic_max_batch_size is not None else 1
    # The trace cache length bounds peak memory and is the caches' smallest exported length; cap
    # it at the context it serves.
    trace_seq_len = getattr(model, "trace_kv_cache_seq_len", TRACE_KV_CACHE_SEQ_LEN)
    spec = TraceSpec(
        max_context_length=max_context_length,
        cache_seq_len=min(trace_seq_len, max_context_length),
        batch_size=trace_batch,
        max_batch_size=dynamic_max_batch_size,
    )
    reference_inputs = model.build_reference_inputs(config, target_dtype, spec)
    dynamic_shapes = model.build_dynamic_shapes(config, spec)
    model.validate_export_contract(reference_inputs, dynamic_shapes)
    # A macOS model has exactly one traced signature; a `prefill` entrypoint, when the
    # model asks for one, is that same signature traced again in prefill mode.
    return reference_inputs[MAIN_GRAPH_NAME], dynamic_shapes[MAIN_GRAPH_NAME]


def _set_prefill_mode(module: torch.nn.Module, prefill: bool) -> None:
    """Toggle a model's prefill mode, if it has one.

    ``export_to_coreai`` also serves plain ``nn.Module`` components that know nothing
    about prefill, so this is a no-op for anything without the hook.

    Both traces share this one flag, so it is only correct while the converter exports
    entrypoints serially -- which it does today, and ``export_fn`` sets the mode as its
    first act. If that ever changes, the two traces would race and the prefill graph
    could silently come out identical to ``main``.
    """
    setter = getattr(module, "set_prefill_mode", None)
    if callable(setter):
        setter(prefill)


def _retype_inputs_to_quantized_graph(
    reference_inputs: dict[str, Any],
    model: torch.nn.Module,
) -> dict[str, Any]:
    """Cast reference inputs to dtypes that the quantized graph declares. Specifically to
    handle KV Cache quantization.

    Placeholders are paired with ``reference_inputs`` **positionally**, which is also the
    property ``export_to_coreai`` already relies on when it exports a graph-mode module
    with ``pass_inputs_as_kwargs=False``.

    Args:
        reference_inputs: The contract's reference inputs, keyed by parameter name in
            forward-signature order.
        model: The compressed model to be exported. A non-``GraphModule`` (eager mode or no
            compression) remains untouched.

    Returns:
        ``reference_inputs`` with each tensor in the dtype the graph declares. The
        reference caches are all-zeros, so the casts are exact.

    Raises:
        ValueError: If the graph's tensor placeholders and ``reference_inputs`` disagree
            in count, i.e. the positional pairing this depends on no longer holds.
    """
    if not isinstance(model, torch.fx.GraphModule):
        return reference_inputs

    placeholders = [
        node
        for node in model.graph.nodes
        if node.op == "placeholder" and isinstance(node.meta.get("val"), torch.Tensor)
    ]
    if len(placeholders) != len(reference_inputs):
        raise ValueError(
            f"Quantized graph declares {len(placeholders)} tensor input(s) "
            f"{[n.name for n in placeholders]} but the export contract supplied "
            f"{len(reference_inputs)} {list(reference_inputs)}. These are paired "
            "positionally, so the export cannot proceed."
        )

    retyped: dict[str, Any] = {}
    for (name, value), node in zip(reference_inputs.items(), placeholders, strict=True):
        if node.name != name:
            # Positional pairing is authoritative
            logger.debug(f"Graph placeholder '{node.name}' pairs with contract input '{name}'")
        dtype = node.meta["val"].dtype
        if value.dtype != dtype:
            logger.info(
                f"Reference input '{name}': {value.dtype} -> {dtype} to match the quantized graph"
            )
            value = value.to(dtype)
        retyped[name] = value
    return retyped


def _drop_user_outputs(
    exported_program: torch.export.ExportedProgram,
) -> torch.export.ExportedProgram:
    """Return the same program with everything but its state writes trimmed off.

    A decode trace ends in a tuple of the KV cache updates (``USER_INPUT_MUTATION``
    entries, which the converter binds as state) and ``logits``. Dropping the
    ``USER_OUTPUT`` entries and running DCE leaves the cache writes and kills whatever
    only fed ``logits`` -- the LM head and the tail of the model -- which is exactly the
    prefill graph. This is the eager ``prefill_mode`` trace expressed as a graph edit,
    for a module that was flattened before prefill mode could be set.

    The graph is copied, not edited in place; the state dict rides along by reference, so
    this costs a graph, not a second set of weights.
    """
    specs = exported_program.graph_signature.output_specs
    keep = [i for i, spec in enumerate(specs) if spec.kind != OutputKind.USER_OUTPUT]
    if len(keep) == len(specs):
        return exported_program

    graph = copy.deepcopy(exported_program.graph)
    output_node = next(node for node in reversed(graph.nodes) if node.op == "output")
    output_node.args = (tuple(output_node.args[0][i] for i in keep),)
    graph.eliminate_dead_code()
    graph_module = torch.fx.GraphModule(exported_program.graph_module, graph)

    return exported_program._update(
        graph_module,
        ExportGraphSignature(
            input_specs=list(exported_program.graph_signature.input_specs),
            output_specs=[specs[i] for i in keep],
        ),
    )


def _rename_for_second_entrypoint(
    externalized_programs: list,
    exported_program: torch.export.ExportedProgram,
    trimmed_graph: torch.fx.Graph,
) -> list:
    """Re-badge externalized composite sub-programs for a second entrypoint.

    Each entry becomes one named ``coreai.graph`` in the module, and the name is fixed
    when the model is patched, so handing the same entries to two entrypoints emits the
    same symbol twice and the module fails to verify. The eager path re-patches per
    entrypoint and gets fresh names that way; a flattened model can't be re-patched
    (its call sites were baked in at capture), so rename the entries instead.

    Entries whose call sites the trim killed are dropped -- nothing would invoke them.
    The converter hands an op's n-th call site in a graph its n-th entry, so dropping
    has to go by position: one ``rope`` called for query then key leaves a dead call
    site ahead of a live one in the last layer.
    """
    live = {node.name for node in trimmed_graph.nodes}
    call_sites_live: dict[str, list[bool]] = {}
    seen: Counter[str] = Counter()
    kept = []
    for ext in externalized_programs:
        if ext.op_name not in call_sites_live:
            call_sites_live[ext.op_name] = [
                node.name in live
                for node in _find_all_custom_op_nodes(exported_program, ext.op_name)
            ]
        index = seen[ext.op_name]
        seen[ext.op_name] += 1
        # An op with no call site in the top graph is nested in another one; keep it.
        sites = call_sites_live[ext.op_name]
        if sites and not sites[index]:
            continue
        kept.append(dataclasses.replace(ext, name=f"{ext.name}_{PREFILL_GRAPH_NAME}"))
    return kept


#: Sentinel for "this class had no own ``from_unpacked`` before the memo patched it".
_ABSENT = object()

#: coreai_torch versions the packing memo was checked against. Other versions run unpatched.
_PACKING_MEMO_TESTED_VERSIONS = frozenset({"0.4.3", "0.4.4"})

#: Names the weight digest's scheme, so a reader of the JSON knows what it covers.
WEIGHT_DIGEST_SCHEME = (
    "sha256 of state_dict then constants per entrypoint; packed .elem for sub-byte"
)


@contextlib.contextmanager
def packed_constant_memo(required: bool = False) -> Iterator[dict]:
    """Pack each sub-byte constant once per export, however many entrypoints use it.

    ``coreai_torch`` packs a sub-byte constant (a palette index, a quantized weight or a mask)
    each time an entrypoint is staged. With a ``prefill`` entrypoint beside ``main`` that is two
    packed copies of every weight: about 0.8 times the asset's size more at the conversion's peak,
    as measured on a synthetic weight. Within this context, ``UintxTensor.from_unpacked`` and
    ``IntxTensor.from_unpacked`` return the packed tensor they made for the same unpacked buffer
    (same storage, offset, shape, stride, dtype and bit width) the first time, so both
    entrypoints share one. The serializer already merged equal blobs, so the file is unchanged.

    The memo holds a reference to each unpacked buffer, so its address cannot be reused while
    the memo lives. On exit the patch is removed and the memo is cleared.

    A tensor that is already sub-byte (a second pass over a state dict that the first pass
    packed) is packed as before, without the memo: it has no storage to key on.

    Only ``coreai_torch`` versions in ``_PACKING_MEMO_TESTED_VERSIONS`` are patched. Any other
    version, or one whose classes lack ``from_unpacked``, runs unpatched and logs why. With
    ``required``, that raises instead: the caller relies on the memo, and an unmemoized export
    would hold two packed copies of every weight.

    Args:
        required: Raise ``RuntimeError`` rather than run unmemoized.

    Yields:
        The memo, ``{key: (packed, unpacked)}``. It is empty again after the context exits.
    """
    memo: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    classes = _subbyte_classes()
    if classes is None:
        if required:
            raise RuntimeError(
                "The packing memo is required (stream-weights export), but this coreai_torch "
                f"({_coreai_torch_version()}) is not one it is tested with: "
                f"{sorted(_PACKING_MEMO_TESTED_VERSIONS)}. Install a tested version."
            )
        logger.info("Packing memo off: coreai_torch's sub-byte classes are not available.")
        yield memo
        return

    saved: dict[type, Any] = {}
    try:
        for cls in classes:
            saved[cls] = vars(cls).get("from_unpacked", _ABSENT)
            cls.from_unpacked = _memoized_from_unpacked(cls, memo)  # type: ignore[method-assign]
        yield memo
    finally:
        for cls, original in saved.items():
            if original is _ABSENT:
                delattr(cls, "from_unpacked")
            else:
                cls.from_unpacked = original  # type: ignore[method-assign]
        memo.clear()


def _coreai_torch_version() -> str:
    """The installed coreai_torch version, or ``"not installed"``."""
    try:
        from coreai_torch import __version__
    except ImportError:
        return "not installed"
    return __version__


def _subbyte_classes() -> tuple[type, ...] | None:
    """The sub-byte tensor classes to memoize, or None if this coreai_torch is not one we tested."""
    try:
        from coreai_torch._compression.utils import IntxTensor, UintxTensor
    except ImportError:
        return None
    version = _coreai_torch_version()
    if version not in _PACKING_MEMO_TESTED_VERSIONS:
        logger.info(f"Packing memo off: coreai_torch {version} is not a tested version.")
        return None
    classes = (UintxTensor, IntxTensor)
    if not all(callable(getattr(cls, "from_unpacked", None)) for cls in classes):
        return None
    return classes


def _memoized_from_unpacked(cls: type, memo: dict) -> classmethod:
    """A ``from_unpacked`` for ``cls`` that consults ``memo`` before packing."""
    from coreai_torch._compression._intx import SubbyteTensor

    inner = cls.from_unpacked.__func__

    def from_unpacked(klass: type, unpacked: torch.Tensor, nbits: int) -> torch.Tensor:
        # A sub-byte input is a packed tensor from an earlier pass (a flattened graph's prefill
        # reuses the state dict of its decode graph), and an int is a scalar: neither has a
        # storage to key on, so they are packed as coreai_torch packs them.
        if not isinstance(unpacked, torch.Tensor) or isinstance(unpacked, SubbyteTensor):
            return inner(klass, unpacked, nbits)
        key = (
            klass,
            unpacked.untyped_storage().data_ptr(),
            unpacked.storage_offset(),
            tuple(unpacked.shape),
            tuple(unpacked.stride()),
            unpacked.dtype,
            nbits,
        )
        hit = memo.get(key)
        if hit is None:
            hit = memo[key] = (inner(klass, unpacked, nbits), unpacked)
        return hit[0]

    return classmethod(from_unpacked)


def weight_digest(programs: Mapping[str, torch.export.ExportedProgram]) -> dict[str, Any]:
    """sha256 of the constants the converter is handed, per entrypoint.

    For each entrypoint, in the order given, the digest covers every entry of the program's
    ``state_dict`` and then of its ``constants``: the name, dtype, shape and element count, then
    the bytes. A sub-byte tensor contributes its packed ``.elem`` bytes, as the converter stores
    them. The digest is a function of the constants alone, so two exports of the same weights
    through the same code agree on it, whatever the loader did to get them into memory.

    Args:
        programs: ``{entrypoint name: ExportedProgram}``, read after conversion, once the
            sub-byte constants are packed.

    Returns:
        ``{"scheme", "weight_digest", "entrypoints": {name: {"tensors", "bytes"}}}``.
    """
    from coreai_torch._compression.utils import IntxTensor, UintxTensor

    digest = hashlib.sha256()
    entrypoints: dict[str, dict[str, int]] = {}
    for entrypoint, program in programs.items():
        digest.update(f"entrypoint {entrypoint}\n".encode())
        tensors = 0
        nbytes = 0
        for source in (program.state_dict, program.constants):
            for name, tensor in source.items():
                payload = tensor.elem if isinstance(tensor, IntxTensor | UintxTensor) else tensor
                flat = payload.detach().contiguous().reshape(-1).view(torch.uint8)
                digest.update(
                    f"{name} {payload.dtype} {tuple(tensor.shape)} {flat.numel()}\n".encode()
                )
                digest.update(memoryview(flat.numpy()))
                tensors += 1
                nbytes += flat.numel()
        entrypoints[entrypoint] = {"tensors": tensors, "bytes": nbytes}
    return {
        "scheme": WEIGHT_DIGEST_SCHEME,
        "weight_digest": digest.hexdigest(),
        "entrypoints": entrypoints,
    }


def write_weight_digest(
    programs: Mapping[str, torch.export.ExportedProgram], path: str
) -> dict[str, Any]:
    """Write :func:`weight_digest` of ``programs`` to ``path`` as JSON and return it."""
    result = weight_digest(programs)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    logger.info(f"Wrote weight digest {result['weight_digest']} to {out}")
    return result


def export_to_coreai(
    model: torch.nn.Module,
    reference_inputs: dict[str, Any],
    dynamic_shapes: dict | None = None,
    input_names: tuple[str, ...] | None = None,
    output_names: tuple[str, ...] | None = None,
    state_names: tuple[str, ...] | None = None,
    externalized_model: torch.nn.Module | None = None,
    include_debug_info: bool = DEFAULT_INCLUDE_DEBUG_INFO,
    export_prefill_graph: bool = False,
    prefill_input_names: tuple[str, ...] | None = None,
    digest_path: str | None = None,
    pack_once: bool = False,
) -> AIProgram:
    """Export a stateful macOS model to a AIProgram.

    Low-level building block under `export_macos_model` (text-only LLMs). Use
    that when possible; reach for this directly only when you need
    component-specific input/output names that `export_macos_model`'s
    text-only defaults don't fit.

    This is the core export function that handles:
    1. torch.export with no_grad
    2. Decomposition via coreai_torch decomp table
    3. Defunctionalization (replacing auto-functionalized ops with immutable variants)
    4. TorchConverter with externalized composite modules
    5. Custom MLIR lowering registration

    Args:
        model: The PyTorch model to export (must be in eval mode).
        reference_inputs: Dict of reference input tensors (keyword args to forward).
        dynamic_shapes: Dynamic shape specifications for torch.export.
        input_names: Names for the model inputs in the exported graph. If both
            ``input_names`` and ``state_names`` are ``None``, the names default
            to ``reference_inputs.keys()``.
        output_names: Names for the model outputs in the exported graph.
        state_names: Names of inputs that are state (i.e. mutated in place by
            the forward pass and surfaced via the runtime ``state=`` kwarg
            rather than as regular inputs/outputs).
        externalized_model: The eager module whose composite-op submodules were marked
            by ``patch_model_for_externalization`` before ``model`` was produced.
            Required when ``model`` is a flattened ``torch.fx.GraphModule``, and
            unused when it is an eager module.
        include_debug_info: When True, the converter runs in ``DEBUG`` mode and embeds debug
            information in the exported ``.aimodel``. Defaults to ``RELEASE`` mode,
            which embeds minimum debug information and makes the exported asset smaller.
        export_prefill_graph: When True, stage a second ``prefill`` entrypoint beside
            ``main``. It shares ``state_names``, ``reference_inputs`` and ``dynamic_shapes``
            (less any input ``prefill_input_names`` drops) with ``main`` and declares no
            outputs, so everything the KV cache writes don't feed is dropped. An eager
            ``model`` is traced a second time with prefill mode on; a flattened ``model``,
            which has no prefill mode left to set, reuses the decode trace and relies on
            the trimmed outputs alone.
        prefill_input_names: The ``prefill`` entrypoint's inputs, a subset of
            ``input_names`` (default: all of them). The eager prefill trace omits the
            rest from ``reference_inputs``, so their ``forward`` parameters must have
            defaults. A flattened ``model`` can only take ``input_names`` as is.
        digest_path: If set, write :func:`weight_digest` of the converted constants there as
            JSON. The bundle is unchanged.
        pack_once: Pack each sub-byte constant once across the entrypoints (see
            :func:`packed_constant_memo`), and raise if that is not possible. Off by default:
            the default export packs as coreai_torch does, and the stream-weights export sets it.

    Returns:
        A AIProgram ready for optimization and compilation.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            "model must be a torch.nn.Module (eager-mode) or torch.fx.GraphModule "
            f"(graph-mode), got {type(model).__name__}."
        )
    # If the caller didn't pass input_names explicitly, derive them from
    # ``reference_inputs.keys()`` while excluding any name the caller declared
    # as state. This keeps the call to ``add_pytorch_module`` predictable
    # regardless of whether ``state_names`` is also set.
    if input_names is None:
        state_names_set = set(state_names or ())
        input_names = tuple(k for k in reference_inputs if k not in state_names_set)
    if prefill_input_names is None:
        prefill_input_names = input_names
    dropped_from_prefill = set(input_names) - set(prefill_input_names)
    if set(prefill_input_names) - set(input_names):
        raise ValueError(
            f"prefill_input_names {prefill_input_names} must be a subset of {input_names}."
        )
    prefill_reference_inputs = {
        k: v for k, v in reference_inputs.items() if k not in dropped_from_prefill
    }
    prefill_dynamic_shapes = (
        None
        if dynamic_shapes is None
        else {k: v for k, v in dynamic_shapes.items() if k not in dropped_from_prefill}
    )

    # The last program each entrypoint was traced to, kept only for the weight digest: with
    # ``digest_path`` unset nothing reads it, and holding it would keep the packed constants of
    # every entrypoint alive until the export returns. The converter emits the last trace; for an
    # eager model, externalization re-traces the module during ``to_coreai``.
    traced: dict[str, torch.export.ExportedProgram] = {}

    def make_export_fn(prefill: bool):
        trace_inputs = prefill_reference_inputs if prefill else reference_inputs
        trace_shapes = prefill_dynamic_shapes if prefill else dynamic_shapes

        def export_fn(
            module: torch.nn.Module, pass_inputs_as_kwargs: bool = True
        ) -> torch.export.ExportedProgram:
            # Set the mode here rather than around the staging call: the converter
            # re-exports the module during externalization, long after staging, so
            # whichever mode is set at that point is the one that would stick.
            _set_prefill_mode(module, prefill)
            # A module unlifted from an ExportedProgram only accepts the calling convention
            # it was captured with, and graph-mode compression captures positionally.
            # `reference_inputs` is insertion-ordered to match the forward signature.
            export_args = () if pass_inputs_as_kwargs else tuple(trace_inputs.values())
            export_kwargs = trace_inputs if pass_inputs_as_kwargs else None
            with torch.no_grad():
                aten_exported_program = torch.export.export(
                    module,
                    args=export_args,
                    kwargs=export_kwargs,
                    dynamic_shapes=trace_shapes,
                )
            coreai_decomp_table = coreai_torch.get_decomp_table()
            coreaten_exported_program = aten_exported_program.run_decompositions(
                coreai_decomp_table
            )
            remove_functionalization(coreaten_exported_program)
            if digest_path is not None:
                traced[PREFILL_GRAPH_NAME if prefill else MAIN_GRAPH_NAME] = (
                    coreaten_exported_program
                )
            return coreaten_exported_program

        return export_fn

    mode = (
        coreai_torch.TorchConverter.Mode.DEBUG
        if include_debug_info
        else coreai_torch.TorchConverter.Mode.RELEASE
    )
    converter = coreai_torch.TorchConverter(mode=mode)

    # With ``pack_once``, one memo spans staging and conversion: the prefill entrypoint reuses
    # the packed constants that the main entrypoint made.
    with packed_constant_memo(required=True) if pack_once else contextlib.nullcontext():
        try:
            # GraphModule subclasses nn.Module, so this specific check has to come first
            if isinstance(model, torch.fx.GraphModule):
                if externalized_model is None:
                    raise ValueError(
                        "A flattened torch.fx.GraphModule needs an externalized_model handle. "
                        "Call patch_model_for_externalization on the model before quantization."
                    )
                if export_prefill_graph and dropped_from_prefill:
                    raise ValueError(
                        "A flattened torch.fx.GraphModule cannot drop inputs "
                        f"{sorted(dropped_from_prefill)} from its prefill entrypoint; "
                        "export it eagerly."
                    )
                log_export_phase("stage_main")
                exported_program = make_export_fn(prefill=False)(model, pass_inputs_as_kwargs=False)
                externalized_programs = subexport_and_restore(externalized_model, exported_program)

                converter.add_exported_program(
                    exported_program,
                    input_names=input_names,
                    output_names=output_names,
                    state_names=state_names,
                    entrypoint_name=MAIN_GRAPH_NAME,
                    _externalized_exported_programs=externalized_programs,  # type: ignore[call-arg]
                )
                if export_prefill_graph:
                    # The flattened graph resolved `prefill_mode` when it was captured, so there is
                    # no flag left to flip and no second trace to take. Stage the same program with
                    # its non-state outputs trimmed instead: the KV cache writes survive as state,
                    # and the LM head that only fed `logits` -- an output the runner rejects on a
                    # prefill graph -- goes dead with it.
                    logger.info(
                        f"Exporting prefill entrypoint {PREFILL_GRAPH_NAME!r} from the flattened "
                        "decode graph with its non-state outputs trimmed."
                    )
                    log_export_phase("stage_prefill")
                    prefill_program = _drop_user_outputs(exported_program)
                    if digest_path is not None:
                        traced[PREFILL_GRAPH_NAME] = prefill_program
                    converter.add_exported_program(
                        prefill_program,
                        input_names=input_names,
                        output_names=(),
                        state_names=state_names,
                        entrypoint_name=PREFILL_GRAPH_NAME,
                        _externalized_exported_programs=_rename_for_second_entrypoint(  # type: ignore[call-arg]
                            externalized_programs, exported_program, prefill_program.graph
                        ),
                    )
            else:
                model.eval()
                log_export_phase("stage_main")
                converter.add_pytorch_module(
                    model,
                    export_fn=make_export_fn(prefill=False),
                    externalize_modules=EXTERNALIZE_SPECS,
                    input_names=input_names,
                    output_names=output_names,
                    state_names=state_names,
                    entrypoint_name=MAIN_GRAPH_NAME,
                )
                if export_prefill_graph:
                    logger.info(
                        f"Exporting prefill entrypoint {PREFILL_GRAPH_NAME!r} (its trace ends "
                        "at the last cache write, so "
                        "'skipping unused submodule' warnings for the tail of "
                        "the model are expected)..."
                    )
                    log_export_phase("stage_prefill")
                    converter.add_pytorch_module(
                        model,
                        export_fn=make_export_fn(prefill=True),
                        externalize_modules=EXTERNALIZE_SPECS,
                        input_names=prefill_input_names,
                        output_names=(),
                        state_names=state_names,
                        entrypoint_name=PREFILL_GRAPH_NAME,
                    )

            register_custom_torch_lowering(converter)
            log_export_phase("to_coreai")
            coreai_program = converter.to_coreai()
        finally:
            # Don't leave a shared model in prefill mode for whatever runs next, including
            # when a trace raises -- callers reuse one model across quantize and export.
            _set_prefill_mode(model, False)

    if digest_path is not None:
        # Read after conversion, so every sub-byte constant is packed.
        write_weight_digest(traced, digest_path)
    return coreai_program


def export_macos_model(
    model: BaseForCausalLM,
    config,
    export_config,
    externalized_model: BaseForCausalLM | None = None,
) -> AIProgram:
    """Export a macOS model to a AIProgram.

    This is the main entry point for macOS model export. It:
    1. Builds reference inputs and dynamic shapes from the model config
    2. Exports the model through torch.export -> TorchConverter
    3. Optimizes the resulting AIProgram

    Models that set ``exports_prefill_graph`` get a second ``prefill`` entrypoint with no
    LM head, from the same module. The Swift runner uses it for prefill when it is present
    and falls back to ``main`` when it is not.

    Args:
        model: A loaded PyTorch model (already in the correct dtype). Under
            graph-mode quantization this is the flattened ``torch.fx.GraphModule``,
            and the contract is read off ``externalized_model`` instead.
        config: HuggingFace model config (used for cache dimensions, vocab size, etc.).
        export_config: An ExportConfig instance (used for max_context_length, etc.).
        externalized_model: The eager module marked by
            ``patch_model_for_externalization`` before ``model`` was produced.
            See ``export_to_coreai``.

    Returns:
        An optimized AIProgram ready for MLIR quantization and compilation.
    """
    max_context_length = getattr(export_config, "max_context_length", None)
    if max_context_length is None:
        max_context_length = getattr(config, "max_position_embeddings", 2048)

    dynamic_max_batch_size = getattr(export_config, "dynamic_max_batch_size", None)

    # Graph-mode quantization flattens the model into a torch.fx.GraphModule, which
    # carries none of the export-contract hooks. `externalized_model` is the eager
    # module that graph was captured from, so query the contract there.
    contract_model = model if externalized_model is None else externalized_model

    from coreai_models.export.pipeline import _resolve_precision

    target_dtype = _resolve_precision(export_config.compute_precision)

    logger.info(
        f"Exporting macOS model (dtype={target_dtype}, max_context_length={max_context_length})"
    )

    reference_inputs, dynamic_shapes = _build_reference_inputs(
        contract_model,
        config,
        target_dtype,
        max_context_length,
        dynamic_max_batch_size,
    )

    reference_inputs = _retype_inputs_to_quantized_graph(reference_inputs, model)

    logger.info("Exporting model to Core AI dialect...")
    coreai_program = export_to_coreai(
        model,
        reference_inputs,
        dynamic_shapes=dynamic_shapes,
        input_names=contract_model.export_input_names()[MAIN_GRAPH_NAME],
        output_names=contract_model.export_output_names()[MAIN_GRAPH_NAME],
        state_names=contract_model.export_state_names()[MAIN_GRAPH_NAME],
        include_debug_info=getattr(export_config, "include_debug_info", DEFAULT_INCLUDE_DEBUG_INFO),
        externalized_model=externalized_model,
        export_prefill_graph=contract_model.exports_prefill_graph,
        prefill_input_names=(
            contract_model.export_prefill_input_names()
            if contract_model.exports_prefill_graph
            else None
        ),
        digest_path=getattr(export_config, "export_digest", None),
        pack_once=getattr(export_config, "stream_weights", False),
    )

    return coreai_program
