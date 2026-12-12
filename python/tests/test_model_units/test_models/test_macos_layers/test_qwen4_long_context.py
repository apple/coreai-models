# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Qwen4 at long context, without a device: the export's resolution at 262,144 tokens, and the
bundle's ``language`` metadata at that context."""

import json

from transformers import AutoConfig

from coreai_models._constants import (
    PREFILL_CHUNK_SIZE_METADATA_KEY,
    PREFILL_CHUNK_THRESHOLD_METADATA_KEY,
)
from coreai_models.export import bundle as export_bundle
from coreai_models.export import pipeline as export_pipeline
from coreai_models.models.macos.qwen4 import (
    PREFILL_CHUNK_TOKENS,
    Qwen4ForCausalLM,
    qwen4_language_metadata,
)
from coreai_models.models.registry import _register_novel_configs

from .._tiny_qwen4 import tiny_qwen4_config

_CONTEXT = 262_144


def _resolve(monkeypatch, **options):
    _register_novel_configs()
    text = tiny_qwen4_config(max_position_embeddings=1 << 20).to_dict()
    hf_config = AutoConfig.for_model("qwen4_moe", text_config=text)
    monkeypatch.setattr(export_pipeline.AutoConfig, "from_pretrained", lambda *_, **__: hf_config)
    config = export_pipeline.ExportConfig(hf_model_id="org/model", compression="none", **options)
    return export_pipeline.resolve_model(config)


def test_export_resolves_at_262144_tokens(monkeypatch):
    resolved = _resolve(monkeypatch, max_context_length=_CONTEXT)
    assert resolved.model_class is Qwen4ForCausalLM
    assert resolved.entry.language_metadata is qwen4_language_metadata
    assert resolved.max_context_length == _CONTEXT
    assert resolved.hf_config.max_position_embeddings == _CONTEXT


def test_bundle_metadata_language_block(monkeypatch, tmp_path):
    """``metadata.json`` as the export writes it: schema 0.4, the prefill chunk size and threshold
    at 512 tokens, ``ngram_hash``, and no KV capacity floor or multiple."""
    resolved = _resolve(monkeypatch, max_context_length=_CONTEXT)
    extra = resolved.entry.language_metadata("unused", resolved.hf_config)
    export_bundle._write_metadata(
        tmp_path, "org/model", resolved.hf_config, "none", "qwen4", extra_language=extra
    )
    meta = json.loads((tmp_path / "metadata.json").read_text())
    language = meta["language"]
    assert meta["metadata_version"] == "0.4"
    assert language[PREFILL_CHUNK_SIZE_METADATA_KEY] == PREFILL_CHUNK_TOKENS == 512
    assert language[PREFILL_CHUNK_THRESHOLD_METADATA_KEY] == 512
    assert language["max_context_length"] == _CONTEXT
    assert set(language["ngram_hash"]) == {
        "multipliers",
        "head_primes",
        "heads_per_ngram",
        "eos_token_id",
        "history_len",
        "initial_history",
    }
    for key in ("kv_cache_min_capacity", "kv_cache_capacity_multiple", "prefill_chunk_max"):
        assert key not in language
