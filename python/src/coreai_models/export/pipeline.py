# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
Export pipeline orchestration.

Ties together model loading, compression, variant-specific export,
MLIR quantization, and compilation into a single ``export_model`` call.
"""

import asyncio
import contextlib
import dataclasses
import inspect
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch
from transformers import AutoConfig, AutoTokenizer

from coreai_models._constants import (
    DEFAULT_DYNAMIC_MAX_BATCH_SIZE,
    DEFAULT_INCLUDE_DEBUG_INFO,
    IOS_DEFAULT_MAX_CONTEXT_LENGTH,
    MAX_GATHER_CONSTANT_ELEMENTS,
    TRACE_KV_CACHE_SEQ_LEN,
)
from coreai_models._hf import IMPORT_ONLY_QUANT_METHODS, checkpoint_quant_method
from coreai_models.export.bundle import bundle_llm_asset
from coreai_models.export.compression import (
    get_c4,
    is_compression_mode_graph,
    palettize_pytorch_model,
    quantize_for_export,
    split_compression_config,
)
from coreai_models.export.externalize import patch_model_for_externalization
from coreai_models.export.ios import export_ios_model
from coreai_models.export.macos import export_macos_model
from coreai_models.export.metadata import build_aimodel_metadata
from coreai_models.export.phases import log_export_phase
from coreai_models.export.presets import (
    DEFAULT_MACOS_COMPRESSION_PRESET,
    NATIVE_QUANTIZED_COMPRESSION,
    get_preset,
)
from coreai_models.hub import FULL_PATTERNS, SNAPSHOT_PATTERNS, BackendName, resolve_local
from coreai_models.model_registry import ModelPreset
from coreai_models.models.registry import ModelEntry, get_model_entry

logger = logging.getLogger(__name__)


class AttentionMaskMode(str, Enum):
    """How the exported macOS graph handles the attention mask / per-row KV writes."""

    #: Implicit ``is_causal`` mask (the shipping contract).
    DEFAULT = "default"
    #: Additive ``attn_mask`` graph input; enables the dense batched / ragged decode path.
    BATCHED = "batched"
    #: Reserved for the hardware paged-attention backend; not yet supported at export.
    PAGED = "paged"


@dataclass
class ExportConfig:
    """Everything needed to export a model."""

    hf_model_id: str
    variant: Literal["macOS", "iOS"] = "macOS"
    max_context_length: int | None = None
    compute_precision: str = "float16"
    compression: str = DEFAULT_MACOS_COMPRESSION_PRESET
    output_dir: str = "outputs"
    output_name: str | None = None
    num_layers: int | None = None
    overwrite: bool = False
    quantization_mode: Literal["eager", "graph"] | None = None
    # iOS only. When True, embedding table is not quantized to int8.
    disable_embedding_quantization: bool = False
    # When True, the converter embeds debug information in the exported .aimodel
    # (DEBUG mode). Default keeps the converter in RELEASE mode, which embeds
    # minimum debug information and makes the exported asset smaller.
    include_debug_info: bool = DEFAULT_INCLUDE_DEBUG_INFO
    # Optional prebuilt coreai-opt config (KMeansPalettizerConfig or
    # QuantizerConfig) loaded from a user-provided YAML. When set, the pipeline
    # uses this directly and ignores `compression` for config resolution
    compression_config_object: Any = field(default=None, repr=False)
    # Override HuggingFace model_type for registry lookup.
    model_type_override: str | None = None
    # Speculative decoding: export the drafter model alongside the target.
    with_drafter: bool = False
    # Experimental, macOS only. Attention-mask / KV-write mode of the exported graph;
    # see ``AttentionMaskMode`` for the per-value contract. Default keeps the implicit causal mask.
    attention_mask_mode: AttentionMaskMode = AttentionMaskMode.DEFAULT
    # Experimental, macOS only. Max of the dynamic ``batch`` dim across input_ids/position_ids/
    # attn_mask and the KV cache. Defaults to 8 for batched exports; None for the causal mode.
    dynamic_max_batch_size: int | None = None
    # Model download backend. The default keeps the exact original HF
    # download behavior; "modelscope" routes downloads through the
    # ModelScope hub (see coreai_models.hub).
    backend: BackendName = "huggingface"
    # macOS only. Stream the load and the export so that no tensor is held in RAM twice (see
    # ``BaseForCausalLM.from_hf_memory_efficient``). The bundle has the same IR and weight
    # digests as without it. Off by default; the ``coreai.llm.export`` CLI flag is
    # ``--stream-weights``.
    stream_weights: bool = False
    # macOS only, Python only (no CLI flag). Write the sha256 of the converted constants (see
    # ``weight_digest``) to this JSON path. The bundle is unchanged. It keeps the traced programs
    # alive until the export returns, so it raises peak memory: run memory comparisons either all
    # with it or all without it.
    export_digest: str | None = None

    @property
    def emits_attn_mask(self) -> bool:
        """True when the exported graph declares an additive ``attn_mask`` input."""
        return self.attention_mask_mode is not AttentionMaskMode.DEFAULT

    def __post_init__(self) -> None:
        if self.stream_weights and self.variant != "macOS":
            raise ValueError(f"stream_weights is macOS only (got variant '{self.variant}').")
        if self.export_digest is not None and self.variant != "macOS":
            raise ValueError(f"export_digest is macOS only (got variant '{self.variant}').")
        if self.attention_mask_mode is AttentionMaskMode.PAGED:
            raise NotImplementedError(
                "The 'paged' attention-mask option is not available: it is reserved for the "
                "hardware paged-attention backend, which does not ship yet. "
                "Use --attention-mask default or --attention-mask batched."
            )
        if self.quantization_mode == "graph" and self.variant != "macOS":
            raise ValueError(
                f"quantization_mode='graph' is macOS only (got variant '{self.variant}')."
            )
        if self.emits_attn_mask and self.variant != "macOS":
            raise ValueError(
                f"attention_mask_mode={self.attention_mask_mode.value!r} is macOS only "
                f"(got variant '{self.variant}'). iOS has its own causal-mask export contract."
            )
        # Batched export implies a dynamic batch dim; default its max so `--attention-mask batched`
        # alone yields a batch-capable graph. An explicit --dynamic-batch-size overrides.
        if self.emits_attn_mask and self.dynamic_max_batch_size is None:
            self.dynamic_max_batch_size = DEFAULT_DYNAMIC_MAX_BATCH_SIZE
        if self.dynamic_max_batch_size is not None:
            # iOS is already rejected above: dynamic batch requires attn_mask, which is macOS only.
            if self.dynamic_max_batch_size < 2:
                raise ValueError(
                    f"dynamic_max_batch_size must be >= 2 (got {self.dynamic_max_batch_size})."
                )
            if not self.emits_attn_mask:
                raise ValueError(
                    "dynamic batch export requires attention_mask_mode=BATCHED; a batched graph "
                    "without an attn_mask input cannot be served."
                )

    @classmethod
    def from_preset(
        cls,
        preset: ModelPreset,
        *,
        platform: str | None = None,
        compression: str | None = None,
        compression_config_object: Any = None,
        compute_precision: str | None = None,
        max_context_length: int | None = None,
        **options: Any,
    ) -> "ExportConfig":
        """The config that exports ``preset``, with any value passed here winning over the preset's.

        Raises:
            ValueError: If neither ``compute_precision`` nor the preset names a precision.
        """
        precision = compute_precision or preset.compute_precision
        if precision is None:
            raise ValueError(
                f"{preset.short_name!r} registers no compute precision; pass one explicitly."
            )
        return cls(
            hf_model_id=preset.hf_id,
            variant=platform or preset.variant or "macOS",
            compression=compression if compression is not None else preset.compression,
            compression_config_object=compression_config_object,
            compute_precision=precision,
            max_context_length=max_context_length or preset.max_context_length,
            model_type_override=preset._model_type_override,
            **options,
        )


def _generate_output_name(config: ExportConfig) -> str:
    """Generate a filesystem-safe output name from config."""
    variant_suffix = "_dynamic" if config.variant == "macOS" else "_static"
    short_name = config.hf_model_id.split("/")[-1]
    base = re.sub(r"[^a-z0-9]+", "_", short_name.lower()).strip("_")
    # YAML-driven exports: `compression` is the YAML stem, which by convention
    # includes the model identity (e.g. `qwen3_0_6b_mixed_4bit_8bit`). Skip the
    # hf_id prefix only when the stem already starts with it, otherwise prepend
    # so generic recipes (e.g. `4bit.yaml`) don't collide across models.
    if config.compression_config_object is not None:
        stem = config.compression
        suffix = stem if stem == base or stem.startswith(f"{base}_") else f"{base}_{stem}"
        return f"{suffix}{variant_suffix}"
    suffix = f"{base}_{config.compression}" if config.compression != "none" else base
    return f"{suffix}{variant_suffix}"


def _resolve_precision(precision_str: str) -> torch.dtype:
    """Map a precision string to a torch dtype."""
    precision_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = precision_map.get(precision_str)
    if dtype is None:
        raise ValueError(
            f"Unsupported compute_precision '{precision_str}'. "
            f"Supported: {', '.join(precision_map.keys())}"
        )
    return dtype


@dataclass(frozen=True)
class ResolvedModel:
    """What an ``ExportConfig`` resolves to before any weight is read."""

    config: ExportConfig
    entry: ModelEntry
    model_type: str
    model_class: Any
    hf_config: Any
    target_dtype: torch.dtype
    max_context_length: int | None
    quantization_config: dict | None
    palettization_config: Any
    # The checkpoint quantization the loader imports unchanged (`native_quantized`), else None.
    checkpoint_quantization: str | None = None


class BuiltModel(NamedTuple):
    """The torch model a ``ResolvedModel`` describes, loaded and compressed."""

    model: Any
    externalized_model: torch.nn.Module | None


def _resolve_checkpoint_quantization(
    config: ExportConfig, model_class: Any, declared: str | None, imports: bool
) -> str | None:
    """The checkpoint quantization the loader imports unchanged, or None to read float weights.

    ``declared`` is the checkpoint's ``quantization_config.quant_method``; ``imports`` is true
    for the ``native_quantized`` compression.

    Raises:
        ValueError: for a packed checkpoint under a preset that would read it as float weights,
            for ``native_quantized`` on a checkpoint the model class cannot import, and for an
            option that does not apply to imported weights.
    """
    if not imports:
        if declared in IMPORT_ONLY_QUANT_METHODS:
            raise ValueError(
                f"{config.hf_model_id} stores packed {declared!r} weights (quantization_config "
                f"in config.json); compression {config.compression!r} cannot read them. Export "
                "it with --compression native_quantized, which imports them unchanged."
            )
        return None
    supported = getattr(model_class, "checkpoint_quantizations", ())
    if declared not in supported:
        raise ValueError(
            f"Compression {config.compression!r} imports a checkpoint's own quantized weights: "
            f"{config.hf_model_id} declares quant_method {declared!r}, and "
            f"{model_class.__name__} imports {', '.join(supported) or 'none'}."
        )
    if config.variant != "macOS":
        raise ValueError(f"Compression {config.compression!r} is macOS only.")
    if config.compute_precision not in ("float16", "float32"):
        raise ValueError(
            f"Compression {config.compression!r} exports in float16 or float32, not "
            f"{config.compute_precision}: the checkpoint's float16 scales are not exact in it."
        )
    if config.quantization_mode is not None:
        raise ValueError(
            f"--quantization-mode does not apply to compression {config.compression!r}: it "
            "imports the checkpoint's quantized weights and runs no quantizer."
        )
    if config.with_drafter:
        raise ValueError(
            f"--with-drafter is not supported with compression {config.compression!r} yet."
        )
    return declared


def resolve_model(config: ExportConfig) -> ResolvedModel:
    """Resolve ``config`` against the registry and the checkpoint's config, reading no weights."""
    # ---- 1. Resolve model class ----
    # resolve_local returns the hub id unchanged for the HuggingFace backend
    # (from_pretrained keeps its own download path — the no-op guarantee) and
    # a pre-downloaded local path for ModelScope.
    hf_config = AutoConfig.from_pretrained(
        resolve_local(config.hf_model_id, config.backend, SNAPSHOT_PATTERNS)
    )
    # Read before the text sub-config is unwrapped below: a multimodal checkpoint declares its
    # quantization on the top-level config only.
    declared_quant_method = checkpoint_quant_method(hf_config)
    model_type = config.model_type_override or getattr(hf_config, "model_type", None)
    if model_type is None:
        raise ValueError(
            f"Could not determine model_type from HuggingFace config for '{config.hf_model_id}'"
        )

    entry = get_model_entry(model_type)

    # Unwrap the per-modality sub-config (e.g. Gemma-3 wraps the text
    # model under `text_config`)
    full_hf_config = hf_config
    if entry.hf_config_attr:
        hf_config = getattr(hf_config, entry.hf_config_attr)

    if config.variant == "iOS" and entry.ios_class is None:
        raise ValueError(f"Model '{model_type}' does not support iOS variant")
    if config.variant == "iOS" and entry.ios_export_script is not None:
        raise ValueError(
            f"Model '{model_type}' exports to iOS through its own script, not coreai.llm.export: "
            f"uv run {entry.ios_export_script} --model <hf-id>"
        )

    if config.with_drafter:
        if config.variant != "macOS":
            raise ValueError("--with-drafter is only supported for macOS variant.")
        if entry.drafter_class is None or entry.drafter_model_id is None:
            raise ValueError(
                f"Model '{model_type}' does not have a registered drafter. "
                "--with-drafter is not supported for this model."
            )
        unsupported = (
            entry.drafter_unsupported_reason(full_hf_config)
            if entry.drafter_unsupported_reason is not None
            else None
        )
        if unsupported is not None:
            raise ValueError(
                f"The registered drafter {entry.drafter_model_id} does not apply to "
                f"{unsupported}. --with-drafter is not supported for this checkpoint."
            )

    model_class = entry.macos_class if config.variant == "macOS" else entry.ios_class
    if config.quantization_mode == "graph" and not model_class.supports_graph_quantization:
        raise ValueError(
            f"Graph-mode quantization is not currently supported for {model_type}; "
            "use --quantization-mode eager."
        )
    if config.num_layers is not None and not model_class.supports_num_layers:
        raise ValueError(
            f"--num-layers is not currently supported for hybrid models ({model_type})."
        )
    _check_attention_mask_support(config, model_class, model_type)

    # ---- 2. Load model ----
    target_dtype = _resolve_precision(config.compute_precision)

    # The model's native context window from its HuggingFace config. Any
    # user-provided override must not exceed it.
    native_max_ctx = getattr(hf_config, "max_position_embeddings", None)

    max_context_length = config.max_context_length
    if max_context_length is None and config.variant == "iOS":
        max_context_length = min(
            IOS_DEFAULT_MAX_CONTEXT_LENGTH, native_max_ctx or IOS_DEFAULT_MAX_CONTEXT_LENGTH
        )

    if (
        max_context_length is not None
        and native_max_ctx is not None
        and max_context_length > native_max_ctx
    ):
        raise ValueError(
            f"--max-context-length ({max_context_length}) exceeds the model's "
            f"max_position_embeddings ({native_max_ctx}). Choose a value <= {native_max_ctx}."
        )

    if max_context_length is not None:
        hf_config.max_position_embeddings = max_context_length
    if config.num_layers is not None:
        hf_config.num_hidden_layers = config.num_layers

    # ---- 3. Resolve compression preset ----
    imports_checkpoint_quantization = False
    if config.compression_config_object is not None:
        torch_quantization_config, torch_palettization_config = split_compression_config(
            config.compression_config_object
        )
    elif config.compression == NATIVE_QUANTIZED_COMPRESSION:
        # Not a preset: the loader imports the checkpoint's quantized weights; nothing quantizes.
        torch_quantization_config = torch_palettization_config = None
        imports_checkpoint_quantization = True
    else:
        preset = get_preset(config.compression)
        torch_quantization_config = preset.get("torch_quantization_config")
        torch_palettization_config = preset.get("torch_palettization_config")

    assert not (torch_quantization_config is not None and torch_palettization_config is not None), (
        "Both a quantization and a palettization config were provided, this should never happen."
    )
    checkpoint_quantization = _resolve_checkpoint_quantization(
        config, model_class, declared_quant_method, imports_checkpoint_quantization
    )

    return ResolvedModel(
        config=config,
        entry=entry,
        model_type=model_type,
        model_class=model_class,
        hf_config=hf_config,
        target_dtype=target_dtype,
        max_context_length=max_context_length,
        quantization_config=torch_quantization_config,
        palettization_config=torch_palettization_config,
        checkpoint_quantization=checkpoint_quantization,
    )


def warn_on_oversized_gather_tables(model: torch.nn.Module) -> None:
    """Warn about embedding tables a GPU gather would read incorrectly (#313)."""
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding):
            numel = module.weight.numel()
            if numel >= MAX_GATHER_CONSTANT_ELEMENTS:
                logger.warning(
                    f"Embedding '{name}' has {numel} elements (>= 2**31); GPU gathers "
                    "from it return wrong rows for rows starting past element 2**31. "
                    "Split it along the feature axis into smaller constants."
                )


def _check_attention_mask_support(config: ExportConfig, model_class: Any, model_type: str) -> None:
    """Refuse an ``attn_mask`` export for a model class that cannot build or run one.

    The class's ``forward`` must take ``attn_mask``, and the factory ``build_model`` calls for the
    variant (``from_hf_memory_efficient`` on macOS, ``from_hf`` otherwise) must take
    ``use_attention_mask``; a factory override that predates the flag would otherwise fail with a
    ``TypeError`` only once the weights are loading.

    Raises:
        ValueError: if ``config`` emits an ``attn_mask`` input and the class cannot take it.
    """
    if not config.emits_attn_mask:
        return
    mode = config.attention_mask_mode.value
    if "attn_mask" not in inspect.signature(model_class.forward).parameters:
        raise ValueError(
            f"attention_mask_mode={mode!r} is not supported for "
            f"'{model_type}' ({model_class.__name__}): its forward takes no attn_mask input. "
            "Use --attention-mask default."
        )
    factory_name = "from_hf_memory_efficient" if config.variant == "macOS" else "from_hf"
    if not _accepts_keyword(getattr(model_class, factory_name), "use_attention_mask"):
        raise ValueError(
            f"attention_mask_mode={mode!r} is not supported for "
            f"'{model_type}' ({model_class.__name__}): its {factory_name} takes no "
            "use_attention_mask argument. Use --attention-mask default."
        )


def _accepts_keyword(function: Any, name: str) -> bool:
    """Whether ``function`` takes the keyword argument ``name``, by name or through ``**kwargs``."""
    parameters = inspect.signature(function).parameters
    return name in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def _stream_weights_kwargs(config: ExportConfig, model_class: Any) -> dict[str, bool]:
    """The ``stream_weights`` keyword for ``from_hf_memory_efficient``, or none when it is off.

    Only the base loader takes the keyword, so a model class that overrides it is refused rather
    than loaded without the streaming it was asked for.

    Raises:
        ValueError: if ``config.stream_weights`` is set and ``model_class`` does not take it.
    """
    if not config.stream_weights:
        return {}
    loader = model_class.from_hf_memory_efficient
    if "stream_weights" not in inspect.signature(loader).parameters:
        raise ValueError(
            f"--stream-weights is not supported for {model_class.__name__} yet: its loader "
            "does not take stream_weights."
        )
    return {"stream_weights": True}


def build_model(
    resolved: ResolvedModel,
    temp_dir: str | None = None,
    export_backend: object | None = None,
    device: str | torch.device | None = None,
) -> BuiltModel:
    """Load ``resolved``'s weights and apply its compression.

    Args:
        temp_dir: Where macOS weights and quantizer checkpoints are disk-backed. None keeps
            them in RAM.
        export_backend: The backend coreai-opt finalizes quantized or palettized weights for.
            None is Core AI.
        device: Device for graph-mode quantization. The exported graph bakes in its device.
            None keeps the model on CPU.
    """
    config, entry, model_class = resolved.config, resolved.entry, resolved.model_class
    hf_config, target_dtype = resolved.hf_config, resolved.target_dtype
    max_context_length = resolved.max_context_length

    logger.info(f"Loading {config.hf_model_id} ({config.variant}, dtype={target_dtype})...")
    use_memory_efficient = config.variant == "macOS"
    # Only forward `use_attention_mask` when a batched export actually needs it. In default mode we
    # omit it entirely so every model's `from_hf*` override keeps working unchanged (gpt_oss,
    # muse_glimmer, gemma3n, ... override the factory with signatures that predate this flag); this
    # keeps default-mode export byte-identical to before the attention-mask work.
    attn_mask_kw = {"use_attention_mask": True} if config.emits_attn_mask else {}
    if use_memory_efficient:
        layer_mmap_dir = None
        if temp_dir is not None:
            layer_mmap_dir = os.path.join(temp_dir, "layers")
            os.makedirs(layer_mmap_dir, exist_ok=True)
        stream_weights_kw = _stream_weights_kwargs(config, model_class)
        checkpoint_quantization_kw = (
            {"checkpoint_quantization": resolved.checkpoint_quantization}
            if resolved.checkpoint_quantization is not None
            else {}
        )
        log_export_phase("load_start")
        model = model_class.from_hf_memory_efficient(
            config.hf_model_id,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=layer_mmap_dir,
            num_layers=config.num_layers,
            hf_config_attr=entry.hf_config_attr,
            hf_state_dict_prefix=entry.hf_state_dict_prefix,
            backend=config.backend,
            **attn_mask_kw,
            **stream_weights_kw,
            **checkpoint_quantization_kw,
        )
        log_export_phase("load_end")
    else:
        model = model_class.from_hf(
            config.hf_model_id,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            num_layers=config.num_layers,
            disable_embedding_quantization=config.disable_embedding_quantization,
            backend=config.backend,
            **attn_mask_kw,
        )
    model = model.eval()
    torch_quantization_config = resolved.quantization_config
    torch_palettization_config = resolved.palettization_config

    # ---- 3a. Pre-export torch quantization (if configured) ----
    effective_max_ctx = max_context_length or getattr(
        hf_config, "max_position_embeddings", TRACE_KV_CACHE_SEQ_LEN
    )
    vocab_size = hf_config.vocab_size
    batch_size = 1
    # Set when composite ops are marked for externalization before quantization.
    externalized_model: torch.nn.Module | None = None
    if torch_quantization_config is not None:
        logger.info(f"Applying pre-export torch quantization (preset={config.compression})")

        def get_calibration_data():  # type: ignore[no-untyped-def]
            tokenizer = AutoTokenizer.from_pretrained(
                resolve_local(config.hf_model_id, config.backend, SNAPSHOT_PATTERNS)
            )
            return get_c4(tokenizer)

        # Copy so we don't mutate the shared preset.
        quant_cfg = dict(torch_quantization_config)

        if quant_cfg.pop("untie_word_embeddings", False) and (
            hasattr(model, "lm_head")
            and hasattr(model.config, "tie_word_embeddings")
            and model.config.tie_word_embeddings
        ):
            logger.info("Untying lm_head from word embeddings for quantization")
            model.lm_head.weight = torch.nn.Parameter(
                model.lm_head.weight.detach().clone(), requires_grad=False
            )
            model.config.tie_word_embeddings = False

        # The preset or YAML is the source of truth; `--quantization-mode` overrides
        # it only when given.
        if config.quantization_mode is not None:
            logger.warning(
                "Overriding execution_mode for `coreai-opt` compression with "
                f"{config.quantization_mode}"
            )
            quant_cfg["execution_mode"] = config.quantization_mode
        elif "execution_mode" not in quant_cfg:
            raise ValueError(
                f"Compression config '{config.compression}' does not set "
                "'execution_mode'. Set it there, or pass --quantization-mode "
                "{eager,graph}."
            )

        graph_mode = is_compression_mode_graph(quant_cfg)
        if graph_mode and not model_class.supports_graph_quantization:
            raise ValueError(
                f"Compression config '{config.compression}' sets execution_mode: graph, "
                f"which is not currently supported for {resolved.model_type}; use eager."
            )

        quantizer_mmap_dir: str | None = None
        # coreai-opt only supports mmap-backed finalization in eager mode.
        if use_memory_efficient and temp_dir is not None and not graph_mode:
            quantizer_mmap_dir = os.path.join(temp_dir, "quantized")
            os.makedirs(quantizer_mmap_dir, exist_ok=True)

        if graph_mode and device is not None:
            model = model.to(device)

        if graph_mode:
            patch_model_for_externalization(model)
            # externalization patches live on the eager module's composite op
            # submodules but quantize_for_export in graph-mode below returns a
            # new GraphModule which get overwritten to `model`.
            # So, keep a handle on the eager module the composites were patched on,
            # for the sub-export later.
            externalized_model = model

        model = quantize_for_export(
            model,
            hf_config,
            target_dtype,
            quant_cfg,
            calibration_data_fn=get_calibration_data,
            mmap_dir=quantizer_mmap_dir,
            export_backend=export_backend,
        )

    if torch_palettization_config is not None:
        assert config.variant == "iOS", "palettization is only supported for iOS variant."

        query_len = 8
        input_ids = torch.randint(1, vocab_size, (batch_size, query_len), dtype=torch.int32)
        position_ids = (
            torch.arange(query_len).to(torch.uint16).unsqueeze(0).expand(batch_size, query_len)
        )
        in_step = torch.zeros((1,), dtype=torch.int32)
        causal_mask = torch.zeros(1, effective_max_ctx, 1, query_len, dtype=torch.float16)
        if hasattr(hf_config, "head_dim") and isinstance(hf_config.head_dim, int):
            head_dim = hf_config.head_dim
        else:
            head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        key_cache = torch.zeros(
            hf_config.num_hidden_layers,
            1,  # batch_size
            hf_config.num_key_value_heads * head_dim,
            1,
            effective_max_ctx,
            dtype=torch.float16,
        )
        value_cache = key_cache.clone()
        palettization_inputs = (
            input_ids,
            position_ids,
            in_step,
            causal_mask,
            key_cache,
            value_cache,
        )
        model = palettize_pytorch_model(
            model, palettization_inputs, torch_palettization_config, export_backend=export_backend
        )

    return BuiltModel(model, externalized_model)


def export_model(config_or_model_id: ExportConfig | str) -> str:
    """Export a HuggingFace model to Core AI format.

    This is the main public API. It orchestrates:
    1. Resolve model class from HuggingFace config
    2. Load model with HF weights
    3. Apply pre-export compression (torch quantization)
    4. Variant-specific export (macOS or iOS)
    5. Save as .aimodel

    Args:
        config_or_model_id: Either an ExportConfig or a HuggingFace model ID string.
            If a string, uses default settings (macOS, 4bit compression).

    Returns:
        Path to the exported .aimodel file.
    """
    if isinstance(config_or_model_id, str):
        config = ExportConfig(hf_model_id=config_or_model_id)
    else:
        config = config_or_model_id

    return asyncio.run(_async_export_model(config))


async def _async_export_model(config: ExportConfig) -> str:
    """Async implementation of export_model."""
    # Single comprehensive pre-download for the ModelScope backend —
    # all subsequent resolve_local / from_hf calls hit the local cache
    # or receive the pre-downloaded path directly.
    if config.backend == "modelscope":
        resolve_local(config.hf_model_id, config.backend, FULL_PATTERNS)

    resolved = resolve_model(config)
    entry, hf_config, model_type = resolved.entry, resolved.hf_config, resolved.model_type
    target_dtype, max_context_length = resolved.target_dtype, resolved.max_context_length
    # Built before the long load/quantize/export so bad checkpoint data fails fast. Resolved
    # like the bundled tokenizer, so the token ids come from the same source.
    extra_language = (
        entry.language_metadata(
            resolve_local(
                config.hf_model_id,
                config.backend,
                [*SNAPSHOT_PATTERNS, "generation_config.json"],
            ),
            hf_config,
        )
        if entry.language_metadata is not None
        else None
    )

    # Memory-efficient layer-by-layer loading + quantizer disk-checkpointing
    # is macOS-only for now. The iOS variant keeps the legacy full-RAM path
    # since its palettization flow has not been validated against streaming
    # weight loading.
    use_memory_efficient = config.variant == "macOS"
    temp_dir_ctx: contextlib.AbstractContextManager[str | None] = (
        tempfile.TemporaryDirectory(prefix="coreai_export_")
        if use_memory_efficient
        else contextlib.nullcontext(None)
    )

    with temp_dir_ctx as temp_dir:
        model, externalized_model = build_model(resolved, temp_dir)
        warn_on_oversized_gather_tables(model)

        # ---- 4. Variant-specific export ----
        if config.variant == "macOS":
            coreai_program = export_macos_model(
                model, hf_config, config, externalized_model=externalized_model
            )
        else:
            coreai_program = await export_ios_model(model, hf_config, config)

        del model

        # ---- 5. Save inside bundle directory ----
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_name = config.output_name or _generate_output_name(config)
        bundle_path = output_dir / output_name
        bundle_path.mkdir(parents=True, exist_ok=True)
        aimodel_path = bundle_path / f"{output_name}.aimodel"

        if aimodel_path.exists():
            if config.overwrite:
                import shutil

                shutil.rmtree(aimodel_path)
            else:
                raise FileExistsError(
                    f"{aimodel_path} already exists. Use --overwrite to replace it."
                )

        logger.info(f"Saving model to {aimodel_path}...")
        # ``AIProgram.save_asset`` is synchronous and does blocking disk I/O,
        # so offload it to a worker thread to keep the event loop responsive.
        metadata = build_aimodel_metadata(config.hf_model_id)
        log_export_phase("save_asset")
        await asyncio.to_thread(coreai_program.save_asset, aimodel_path, metadata)
        del coreai_program

        # ---- 6. Export drafter if requested ----
        drafter_name: str | None = None
        if config.with_drafter:
            if entry.drafter_class is None or entry.drafter_model_id is None:
                raise ValueError(
                    f"Model '{model_type}' does not have a registered drafter. "
                    "--with-drafter is not supported for this model."
                )
            drafter_name = f"{output_name}_drafter"
            logger.info(
                f"Exporting drafter from {entry.drafter_model_id} (target: {config.hf_model_id})..."
            )

            drafter_model = entry.drafter_class.from_hf(
                entry.drafter_model_id,
                max_context_length=max_context_length,
                target_dtype=target_dtype,
                target_model_id=config.hf_model_id,
                backend=config.backend,
            )
            drafter_model = drafter_model.eval()

            drafter_hf_config = drafter_model.config
            # The weight digest is the target's; the drafter must not overwrite it.
            drafter_program = export_macos_model(
                drafter_model,
                drafter_hf_config,
                dataclasses.replace(config, export_digest=None),
            )
            del drafter_model

            drafter_aimodel_path = bundle_path / f"{drafter_name}.aimodel"
            if drafter_aimodel_path.exists():
                if config.overwrite:
                    import shutil

                    shutil.rmtree(drafter_aimodel_path)
                else:
                    raise FileExistsError(
                        f"{drafter_aimodel_path} already exists. Use --overwrite to replace it."
                    )

            logger.info(f"Saving drafter to {drafter_aimodel_path}...")
            drafter_metadata = build_aimodel_metadata(entry.drafter_model_id)
            await asyncio.to_thread(
                drafter_program.save_asset, drafter_aimodel_path, drafter_metadata
            )
            del drafter_program

        log_export_phase("bundle")
        bundle_llm_asset(
            bundle_path=bundle_path,
            hf_model_id=config.hf_model_id,
            hf_config=hf_config,
            compression=config.compression,
            name=output_name,
            tokenizer_model_id=entry.tokenizer_model_id,
            tokenizer_subfolder=entry.tokenizer_subfolder,
            drafter_name=drafter_name,
            speculative_config=entry.drafter_config if drafter_name else None,
            max_batch_size=config.dynamic_max_batch_size or 1,
            backend=config.backend,
            extra_language=extra_language,
        )

    logger.info(f"Export complete: {bundle_path}")
    return str(bundle_path)
