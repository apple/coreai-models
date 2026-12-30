# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for coreai_models.model_registry."""

from __future__ import annotations

import shlex

import pytest

from coreai_models.diffusion.presets import PRESETS as DIFFUSION_COMPRESSION_PRESETS
from coreai_models.model_registry import (
    DIFFUSION_PRESETS,
    LLM_PRESETS,
    ModelPreset,
    _preset_to_export_args,
    _preset_to_output_name,
    _utility_to_export_args,
    families,
    filter_presets,
    filter_utility_models,
    lookup_preset,
    lookup_utility_model,
    main,
    presets_for_type,
    try_lookup_preset,
    try_lookup_preset_by_hf_id,
)


def test_no_duplicate_short_name_variant_pairs() -> None:
    for t in ("llm", "diffusion"):
        seen: set[tuple[str, str | None]] = set()
        for p in presets_for_type(t):
            key = (p.short_name, p.variant)
            assert key not in seen, f"Duplicate {key} in type={t}"
            seen.add(key)


def test_only_sana_diffusion_presets_have_a_platform() -> None:
    for p in DIFFUSION_PRESETS:
        allowed = ("macOS", "iOS") if p.family == "sana-sprint" else (None,)
        assert p.variant in allowed, f"{p.short_name}: unexpected {p.variant=}"


@pytest.mark.parametrize("size", ["0.6B", "1.6B"])
def test_sana_presets_are_selected_by_platform(size: str) -> None:
    """Like an LLM: macOS (GPU) unless iOS (Neural Engine) is asked for."""
    from coreai_models.diffusion.pipeline import diffusion_output_subdir

    hf_id = f"Efficient-Large-Model/Sana_Sprint_{size}_1024px_diffusers"
    short = f"sana-sprint-{size.lower()}"
    for macos in (
        try_lookup_preset(short, model_type="diffusion"),
        try_lookup_preset_by_hf_id(hf_id, model_type="diffusion"),
        lookup_preset(short, model_type="diffusion", variant="macOS"),
    ):
        assert macos is not None and macos.variant == "macOS"
        assert macos.compression == "t8bit-te4bit-asym"
        assert "--platform" not in _preset_to_export_args(macos)
        assert _preset_to_output_name(macos) == f"Sana_Sprint_{size}_1024px_diffusers"
        assert _preset_to_output_name(macos) == diffusion_output_subdir(macos.hf_id)
    for ios in (
        lookup_preset(short, model_type="diffusion", variant="iOS"),
        try_lookup_preset_by_hf_id(hf_id, model_type="diffusion", variant="iOS"),
    ):
        assert ios.short_name == short and ios.variant == "iOS"
        assert ios.compression == "te6bit-tok8-tx8bit-pal"
        assert _preset_to_export_args(ios)[-2:] == ["--platform", "iOS"]
        assert _preset_to_output_name(ios) == f"Sana_Sprint_{size}_1024px_diffusers-ios"
        assert _preset_to_output_name(ios) == diffusion_output_subdir(ios.hf_id, neural_engine=True)
    with pytest.raises(KeyError, match="Pass --platform"):
        lookup_preset(short, model_type="diffusion")


def test_flux2_has_no_ios_preset() -> None:
    """FLUX.2's --platform only changes export flags, so its one preset serves every platform."""
    assert try_lookup_preset("flux2-klein-4b", model_type="diffusion", variant="iOS") is None
    assert try_lookup_preset("flux2-klein-4b", model_type="diffusion") is not None


def test_diffusion_presets_name_a_known_compression_preset() -> None:
    """A typo would only surface minutes into an export, after the pipeline loads."""
    for p in DIFFUSION_PRESETS:
        assert p.compression in DIFFUSION_COMPRESSION_PRESETS, p.short_name


def test_filter_by_family_and_variant() -> None:
    qwen3_ne = filter_presets(LLM_PRESETS, family="qwen3", variant="iOS")
    assert qwen3_ne
    assert all(p.family == "qwen3" and p.variant == "iOS" for p in qwen3_ne)


def test_filter_excludes_experimental_by_default() -> None:
    presets = [
        ModelPreset("real", "x/r", "fam", "llm", "macOS", "4bit", "float16", 8192),
        ModelPreset(
            "hidden", "x/h", "fam", "llm", "macOS", "4bit", "float16", 8192, experimental=True
        ),
    ]
    assert [p.short_name for p in filter_presets(presets)] == ["real"]
    assert sorted(p.short_name for p in filter_presets(presets, include_experimental=True)) == [
        "hidden",
        "real",
    ]


def test_lookup_unique_preset() -> None:
    p = lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS")
    assert p.hf_id == "Qwen/Qwen3-0.6B"


def test_lookup_ambiguous_raises_when_no_variant() -> None:
    with pytest.raises(KeyError, match="Multiple variants"):
        lookup_preset("qwen3-0.6b", model_type="llm")


def test_lookup_single_variant_succeeds_without_variant() -> None:
    """A model with only one variant doesn't need --platform to disambiguate."""
    # gpt-oss-20b is registered for macOS only.
    p = lookup_preset("gpt-oss-20b", model_type="llm")
    assert p.variant == "macOS"
    assert p.hf_id == "openai/gpt-oss-20b"


def test_lookup_missing_raises() -> None:
    with pytest.raises(KeyError, match="No preset"):
        lookup_preset("nonexistent-model", model_type="llm")


def test_export_args_macos_omits_variant_flag() -> None:
    p = lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS")
    args = _preset_to_export_args(p)
    assert "--platform" not in args
    assert args[0] == "Qwen/Qwen3-0.6B"


def test_export_args_iOS_emits_variant_flag() -> None:
    p = lookup_preset("qwen3-0.6b", model_type="llm", variant="iOS")
    args = _preset_to_export_args(p)
    assert args[args.index("--platform") + 1] == "iOS"


def test_export_args_diffusion_no_variant_no_context() -> None:
    p = lookup_preset("flux2-klein-4b", model_type="diffusion")
    args = _preset_to_export_args(p)
    assert "--platform" not in args
    assert "--max-context-length" not in args


def test_output_name_llm_macos_matches_pipeline_format() -> None:
    p = lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS")
    assert _preset_to_output_name(p) == "qwen3_0_6b_4bit_dynamic"


@pytest.mark.parametrize(
    ("short_name", "expected"),
    [
        ("qwen3-0.6b", "qwen3_0_6b_mixed_4bit_8bit_static"),
        ("qwen3-8b", "qwen3_8b_mixed_4bit_8bit_static"),
    ],
)
def test_output_name_llm_iOS_uses_yaml_stem_when_compression_config_set(
    short_name: str, expected: str
) -> None:
    p = lookup_preset(short_name, model_type="llm", variant="iOS")
    assert _preset_to_output_name(p) == expected


@pytest.mark.parametrize(
    ("short_name", "expected"),
    [
        (
            "mistral-7b-instruct-v0.3",
            "mistral_7b_instruct_v0_3_4bit_weight_palettized_group8_static",
        ),
    ],
)
def test_output_name_llm_iOS_uses_named_preset_when_no_compression_config(
    short_name: str, expected: str
) -> None:
    """Without a YAML config the iOS name is `<hf_tail>_<compression>_static`."""
    p = lookup_preset(short_name, model_type="llm", variant="iOS")
    assert p.compression_config is None
    assert _preset_to_output_name(p) == expected


def test_output_name_llm_iOS_prepends_hf_tail_when_yaml_stem_lacks_it() -> None:
    """A generic recipe stem (no model prefix) must still get the hf tail
    prepended so exports of different models with the same recipe don't
    collide on disk."""
    p = ModelPreset(
        "qwen3-0.6b",
        "Qwen/Qwen3-0.6B",
        "qwen3",
        "llm",
        "iOS",
        "none",
        "float16",
        4096,
        compression_config="generic_4bit.yaml",
    )
    assert _preset_to_output_name(p) == "qwen3_0_6b_generic_4bit_static"


@pytest.mark.parametrize(
    ("preset", "hf_id"),
    [
        ("gemma4-e2b-it-qat", "google/gemma-4-E2B-it-qat-mobile-transformers"),
        ("gemma4-e4b-it-qat", "google/gemma-4-E4B-it-qat-mobile-transformers"),
    ],
)
def test_gemma4_qat_preset_names_the_bundle_the_export_writes(preset: str, hf_id: str) -> None:
    """The QAT checkpoints are not palettized; each preset carries the compression name the
    Gemma 4 export gives its bundle."""
    from coreai_models.export.pipeline import ExportConfig, _generate_output_name

    p = lookup_preset(preset, model_type="llm", variant="iOS")
    assert p.hf_id == hf_id
    assert p.compression_config is None
    expected = _generate_output_name(
        ExportConfig(hf_model_id=p.hf_id, variant="iOS", compression="native_quantized")
    )
    assert _preset_to_output_name(p) == expected


def test_output_name_diffusion_is_hf_tail() -> None:
    p = lookup_preset("flux2-klein-4b", model_type="diffusion")
    assert _preset_to_output_name(p) == "FLUX.2-klein-4B"


# --- try_lookup_preset ---


def test_try_lookup_returns_none_for_unknown() -> None:
    assert try_lookup_preset("nonexistent-model", model_type="llm") is None


def test_try_lookup_resolves_with_type() -> None:
    p = try_lookup_preset("qwen3-0.6b", model_type="llm", variant="macOS")
    assert p is not None
    assert p.hf_id == "Qwen/Qwen3-0.6B"


def test_try_lookup_resolves_diffusion() -> None:
    p = try_lookup_preset("flux2-klein-4b", model_type="diffusion")
    assert p is not None
    assert p.hf_id == "black-forest-labs/FLUX.2-klein-4B"


def test_try_lookup_resolves_sana_sprint() -> None:
    p = try_lookup_preset("sana-sprint-0.6b", model_type="diffusion")
    assert p is not None
    assert p.hf_id == "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
    assert _preset_to_output_name(p) == "Sana_Sprint_0.6B_1024px_diffusers"
    p = try_lookup_preset("sana-sprint-1.6b", model_type="diffusion")
    assert p is not None
    assert p.hf_id == "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
    assert _preset_to_output_name(p) == "Sana_Sprint_1.6B_1024px_diffusers"


def test_try_lookup_without_type_finds_across_tables() -> None:
    p = try_lookup_preset("flux2-klein-4b")
    assert p is not None
    assert p.type == "diffusion"


def test_try_lookup_prefers_macos_when_ambiguous() -> None:
    p = try_lookup_preset("qwen3-0.6b", model_type="llm")
    assert p is not None
    assert p.variant == "macOS"


def test_try_lookup_with_explicit_variant() -> None:
    """Passing an explicit variant resolves the correct preset."""
    result = try_lookup_preset("qwen3-0.6b", model_type="llm", variant="iOS")
    assert result is not None
    assert result.variant == "iOS"


def test_embedding_utility_models_have_an_exporter() -> None:
    from coreai_models.embedding.export import EXPORTERS
    from coreai_models.model_registry import UTILITY_PRESETS

    rows = [u for u in UTILITY_PRESETS if u.export_script == "coreai.embedding.export"]
    assert {row.short_name for row in rows} == set(EXPORTERS)
    for row in rows:
        family = EXPORTERS[row.short_name].family
        assert family.hf_model_id == row.hf_id
        assert set(row.platforms) == set(family.precisions)


def test_utility_families_do_not_reuse_llm_or_diffusion_families() -> None:
    """A family name means one kind of model: ``qwen3`` is the Qwen3 LLMs only."""
    others: set[str] = set()
    for model_type in ("llm", "diffusion"):
        others |= set(families(model_type, include_experimental=True))
    assert not set(families("utility")) & others
    assert [u.short_name for u in filter_utility_models(model_type="qwen3-embedding")] == [
        "qwen3-embedding-0.6b"
    ]


def test_utility_export_args_for_console_scripts_and_recipes() -> None:
    clip = lookup_utility_model("clip-vit-b32")
    whisper = lookup_utility_model("whisper-large-v3-turbo")
    assert clip is not None and whisper is not None
    assert _utility_to_export_args(clip, "iOS") == [
        "uv",
        "run",
        "coreai.embedding.export",
        "clip-vit-b32",
        "--platform",
        "iOS",
    ]
    assert _utility_to_export_args(clip, "macOS")[-1] == "clip-vit-b32"
    assert _utility_to_export_args(whisper) == [
        "uv",
        "run",
        "models/whisper/export.py",
        "--model",
        "openai/whisper-large-v3-turbo",
    ]


def test_utility_platform_filter_excludes_macos_only() -> None:
    ios_models = filter_utility_models(platform="iOS")
    names = [u.short_name for u in ios_models]
    assert "depth-anything-3-small" not in names
    assert "qwen3-embedding-0.6b" not in names
    assert "clip-vit-b32" in names


def test_embedding_export_args_use_the_console_script() -> None:
    model = lookup_utility_model("embeddinggemma-2")
    assert model is not None
    assert _utility_to_export_args(model, "iOS") == [
        "uv",
        "run",
        "coreai.embedding.export",
        "embeddinggemma-2",
        "--platform",
        "iOS",
    ]
    assert _utility_to_export_args(model, "macOS")[-1] == "embeddinggemma-2"


def test_summary_try_hints_run(capsys: pytest.CaptureFixture[str]) -> None:
    """Every command the no-args summary suggests parses and exits cleanly."""
    main([])
    lines = capsys.readouterr().out.splitlines()
    hints = [ln.strip() for ln in lines if ln.strip().startswith("coreai.model.registry --")]
    assert hints
    for hint in hints:
        try:
            code = main(shlex.split(hint)[1:])
        except SystemExit as exc:
            code = exc.code or 0
        assert code == 0, hint
        capsys.readouterr()
