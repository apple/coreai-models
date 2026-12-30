# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the ``--attention-mask [default|batched|paged]`` export flag.

The flag threads CLI -> ``ExportConfig`` -> ``from_hf*`` -> model so the exported macOS
graph declares an additive ``attn_mask`` input instead of the implicit ``is_causal`` mask.
It is macOS-only and defaults to ``default``, leaving the standard causal export untouched.

Flag plumbing only -- nothing here downloads weights or runs an export.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from coreai_models.export import pipeline as export_pipeline
from coreai_models.export.pipeline import AttentionMaskMode, ExportConfig
from coreai_models.llm.export import _resolve_export_config, build_parser


def test_mode_values() -> None:
    assert [mode.value for mode in AttentionMaskMode] == ["default", "batched", "paged"]


def test_defaults() -> None:
    config = ExportConfig(hf_model_id="org/model")
    assert config.attention_mask_mode is AttentionMaskMode.DEFAULT
    assert config.emits_attn_mask is False
    assert config.dynamic_max_batch_size is None


def test_batched_emits_mask_and_defaults_batch_to_8() -> None:
    """`--attention-mask batched` alone emits the mask and yields a batch-8 dynamic graph."""
    config = ExportConfig(
        hf_model_id="org/model", variant="macOS", attention_mask_mode=AttentionMaskMode.BATCHED
    )
    assert config.emits_attn_mask is True
    assert config.dynamic_max_batch_size == 8


def test_allows_explicit_dynamic_batch_on_macos() -> None:
    config = ExportConfig(
        hf_model_id="org/model",
        variant="macOS",
        attention_mask_mode=AttentionMaskMode.BATCHED,
        dynamic_max_batch_size=4,
    )
    assert config.dynamic_max_batch_size == 4


def test_rejects_batched_mask_on_ios() -> None:
    """iOS has its own causal-mask contract; the additive mask is macOS-only."""
    with pytest.raises(ValueError, match="macOS"):
        ExportConfig(
            hf_model_id="org/model", variant="iOS", attention_mask_mode=AttentionMaskMode.BATCHED
        )


def test_rejects_paged() -> None:
    """``paged`` is reserved for the hardware paged backend; it fails with an explicit error."""
    with pytest.raises(NotImplementedError, match="not available"):
        ExportConfig(hf_model_id="org/model", attention_mask_mode=AttentionMaskMode.PAGED)


def test_rejects_dynamic_batch_on_ios() -> None:
    with pytest.raises(ValueError, match="attention_mask_mode"):
        ExportConfig(hf_model_id="org/model", variant="iOS", dynamic_max_batch_size=8)


def test_rejects_dynamic_batch_below_two() -> None:
    with pytest.raises(ValueError, match="dynamic_max_batch_size"):
        ExportConfig(hf_model_id="org/model", dynamic_max_batch_size=1)


def test_rejects_dynamic_batch_without_attn_mask() -> None:
    """A dynamic batch without a batched attn_mask would trace a graph the runtime can't serve."""
    with pytest.raises(ValueError, match="requires attention_mask_mode=BATCHED"):
        ExportConfig(hf_model_id="org/model", variant="macOS", dynamic_max_batch_size=8)


def test_cli_accepts_each_mode() -> None:
    assert build_parser().parse_args(["qwen3-0.6b"]).attention_mask == "default"
    for value in ("default", "batched", "paged"):
        args = build_parser().parse_args(["qwen3-0.6b", "--attention-mask", value])
        assert args.attention_mask == value


def test_cli_rejects_unknown_mode() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["qwen3-0.6b", "--attention-mask", "bogus"])


def test_cli_resolves_attention_mask_onto_config() -> None:
    assert (
        _resolve_export_config(build_parser().parse_args(["qwen3-0.6b"])).attention_mask_mode
        is AttentionMaskMode.DEFAULT
    )
    assert (
        _resolve_export_config(
            build_parser().parse_args(["qwen3-0.6b", "--attention-mask", "batched"])
        ).attention_mask_mode
        is AttentionMaskMode.BATCHED
    )


def test_cli_resolves_dynamic_batch_size_onto_config() -> None:
    args = build_parser().parse_args(
        ["qwen3-0.6b", "--dynamic-batch-size", "8", "--attention-mask", "batched"]
    )
    assert _resolve_export_config(args).dynamic_max_batch_size == 8


# Registry keys selected by `model_type_override` whose checkpoints report a stock model_type.
_OVERRIDE_MODEL_TYPES = {"hybridagent": "qwen3"}


def _resolve_batched(monkeypatch, model_type: str, entry) -> None:
    """Run ``resolve_model`` for ``model_type`` with a batched mask, reading no weights."""
    hf_model_type = _OVERRIDE_MODEL_TYPES.get(model_type, model_type)
    hf_config = SimpleNamespace(model_type=hf_model_type)
    if entry.hf_config_attr:
        setattr(hf_config, entry.hf_config_attr, SimpleNamespace())
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    config = ExportConfig(
        hf_model_id="org/model",
        variant="macOS",
        attention_mask_mode=AttentionMaskMode.BATCHED,
        model_type_override=model_type if model_type != hf_model_type else None,
    )
    export_pipeline.resolve_model(config)


def test_every_macos_class_accepts_or_refuses_batched_mask(monkeypatch) -> None:
    """Each macOS class either takes ``attn_mask`` or is refused up front with a clear error."""
    from coreai_models.models.registry import _get_registry

    entries = sorted((mt, e) for mt, e in _get_registry().items() if e.macos_class is not None)
    assert entries
    for model_type, entry in entries:
        if "attn_mask" in inspect.signature(entry.macos_class.forward).parameters:
            _resolve_batched(monkeypatch, model_type, entry)
            # Accepted, so build_model will pass use_attention_mask to the macOS factory.
            factory = inspect.signature(entry.macos_class.from_hf_memory_efficient).parameters
            assert "use_attention_mask" in factory or any(
                p.kind is p.VAR_KEYWORD for p in factory.values()
            ), model_type
        else:
            with pytest.raises(ValueError, match=f"not supported for '{model_type}'"):
                _resolve_batched(monkeypatch, model_type, entry)


def test_factory_without_use_attention_mask_is_refused(monkeypatch) -> None:
    """A class whose forward takes ``attn_mask`` but whose factory override predates the flag is
    refused at resolve time, not with a ``TypeError`` once the weights are loading."""
    from coreai_models.models.registry import get_model_entry

    entry = get_model_entry("qwen3")

    class OldFactory(entry.macos_class):  # type: ignore[misc, valid-type]
        @classmethod
        def from_hf_memory_efficient(cls, model_id, max_context_length=None, target_dtype=None):  # type: ignore[override]
            raise AssertionError("not reached")

    assert "attn_mask" in inspect.signature(OldFactory.forward).parameters
    monkeypatch.setattr(entry, "macos_class", OldFactory)
    with pytest.raises(ValueError, match="from_hf_memory_efficient takes no use_attention_mask"):
        _resolve_batched(monkeypatch, "qwen3", entry)


def test_qwen2_refuses_batched_mask(monkeypatch) -> None:
    """Qwen2-class models (e.g. SmolLM3) take no ``attn_mask``; resolve says so up front."""
    from coreai_models.models.registry import get_model_entry

    with pytest.raises(
        ValueError,
        match=r"attention_mask_mode='batched' is not supported for 'qwen2' "
        r"\(Qwen2ForCausalLM\): its forward takes no attn_mask input",
    ):
        _resolve_batched(monkeypatch, "qwen2", get_model_entry("qwen2"))


def test_default_mask_skips_support_check(monkeypatch) -> None:
    """The causal default needs no ``attn_mask`` parameter, so Qwen2 still resolves."""
    hf_config = SimpleNamespace(model_type="qwen2")
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    resolved = export_pipeline.resolve_model(ExportConfig(hf_model_id="org/model", variant="macOS"))
    assert resolved.model_type == "qwen2"
