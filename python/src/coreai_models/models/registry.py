# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Model registry mapping HuggingFace model_type to model classes."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch.nn as nn


def _register_novel_configs() -> None:
    """Register model types not in our transformers version with AutoConfig."""
    try:
        from transformers import AutoConfig, PretrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

        if "muse_glimmer" not in CONFIG_MAPPING_NAMES:

            class _MuseGlimmerTextConfig(PretrainedConfig):
                model_type = "muse_glimmer_text"

                def __init__(self, **kwargs):
                    kwargs.setdefault("hidden_size", 64)
                    kwargs.setdefault("num_attention_heads", 4)
                    kwargs.setdefault("num_key_value_heads", 2)
                    kwargs.setdefault("intermediate_size", 128)
                    kwargs.setdefault("vocab_size", 200)
                    kwargs.setdefault("max_position_embeddings", 512)
                    kwargs.setdefault("head_dim", 16)
                    kwargs.setdefault("rms_norm_eps", 1e-5)
                    kwargs.setdefault("sliding_window", 8)
                    kwargs.setdefault("output_multiplier", 0.196)
                    kwargs.setdefault("qk_scale_factor", 3.87)
                    kwargs.setdefault("final_logit_softcapping", 20.0)
                    kwargs.setdefault("tie_word_embeddings", False)
                    kwargs.setdefault("post_norm_eps", 1e-8)
                    n_layers = kwargs.setdefault("num_hidden_layers", 4)
                    # Ensure layer_types/layer_rope_theta match num_hidden_layers
                    pattern = ["sliding_attention"] * 3 + ["full_attention"]
                    theta_pattern = [500000.0, 500000.0, 500000.0, 0]
                    kwargs.setdefault("layer_types", (pattern * ((n_layers // 4) + 1))[:n_layers])
                    kwargs.setdefault(
                        "layer_rope_theta", (theta_pattern * ((n_layers // 4) + 1))[:n_layers]
                    )
                    super().__init__(**kwargs)

            class _MuseGlimmerConfig(PretrainedConfig):
                model_type = "muse_glimmer"

                def __init__(self, **kwargs):
                    tc = kwargs.pop("text_config", None)
                    super().__init__(**kwargs)
                    if isinstance(tc, dict):
                        self.text_config = _MuseGlimmerTextConfig(**tc)
                    elif tc is not None:
                        self.text_config = tc

            class _MuseGlimmerAssistantConfig(PretrainedConfig):
                model_type = "muse_glimmer_assistant"

                def __init__(self, **kwargs):
                    kwargs.setdefault("hidden_size", 4096)
                    kwargs.setdefault("num_attention_heads", 32)
                    kwargs.setdefault("num_key_value_heads", 8)
                    kwargs.setdefault("intermediate_size", 14336)
                    kwargs.setdefault("vocab_size", 262144)
                    kwargs.setdefault("max_position_embeddings", 131072)
                    kwargs.setdefault("head_dim", 128)
                    kwargs.setdefault("rms_norm_eps", 1e-5)
                    kwargs.setdefault("sliding_window", 2048)
                    kwargs.setdefault("num_hidden_layers", 5)
                    kwargs.setdefault("rope_parameters", {"rope_theta": 500000.0})
                    super().__init__(**kwargs)

            AutoConfig.register("muse_glimmer", _MuseGlimmerConfig)
            AutoConfig.register("muse_glimmer_text", _MuseGlimmerTextConfig)
            AutoConfig.register("muse_glimmer_assistant", _MuseGlimmerAssistantConfig)

        if "qwen4_moe" not in CONFIG_MAPPING_NAMES:
            # Qwen4-MoE needs transformers >= 5.26. Only the text config is read; its fields
            # become attributes as they are, so a checkpoint's config.json must set them all.
            class _Qwen4MoeTextConfig(PretrainedConfig):
                model_type = "qwen4_moe_text"

                def __init__(self, **kwargs):
                    # Checkpoints saved by transformers >= 5.26 name the attention layers
                    # `indexed_attention`, which this transformers' validator rejects.
                    if "layer_types" in kwargs:
                        kwargs["layer_types"] = [
                            "full_attention" if t == "indexed_attention" else t
                            for t in kwargs["layer_types"]
                        ]
                    super().__init__(**kwargs)

            class _Qwen4MoeConfig(PretrainedConfig):
                model_type = "qwen4_moe"

                def __init__(self, text_config=None, **kwargs):
                    super().__init__(**kwargs)
                    if text_config is None or isinstance(text_config, dict):
                        text_config = _Qwen4MoeTextConfig(**(text_config or {}))
                    self.text_config = text_config

            AutoConfig.register("qwen4_moe", _Qwen4MoeConfig)
            AutoConfig.register("qwen4_moe_text", _Qwen4MoeTextConfig)
    except Exception:
        pass


_register_novel_configs()


@dataclass
class ModelEntry:
    """Registry entry for a model family."""

    macos_class: type[nn.Module] | None = None
    ios_class: type[nn.Module] | None = None
    # Multimodal-checkpoint hooks consumed by `from_hf_memory_efficient` and the
    # `text_config` unwrap in the export pipeline.
    # `hf_config_attr`: attribute on the top-level HF config holding the
    #     per-modality sub-config (e.g. "text_config" for Gemma-3).
    # `hf_state_dict_prefix`: prefix on safetensors keys for this modality
    #     (e.g. "language_model." for Gemma-3). Stripped before assignment.
    hf_config_attr: str | None = None
    hf_state_dict_prefix: str = ""
    # Optional override for tokenizer download. When the checkpoint has no
    # tokenizer (e.g. a drafter that shares one with its target model), set
    # this to the HF model ID that carries the tokenizer.
    tokenizer_model_id: str | None = None
    # Subfolder of the checkpoint to load the tokenizer from, when the top-level one needs
    # `trust_remote_code` (Qwen4 ships a tiktoken tokenizer there and a plain
    # `tokenizer.json` + chat template in `tokenizer-compat/`).
    tokenizer_subfolder: str | None = None
    # iOS models that export through their own script rather than `coreai.llm.export` (the
    # `ios_class` then serves evaluation only). `coreai.llm.export --variant iOS` refuses
    # them up front and points at the script.
    ios_export_script: str | None = None
    # Speculative decoding: drafter model class, HF checkpoint, and runtime config.
    # When all three are set, ``--with-drafter`` exports the drafter alongside the
    # target into the same bundle.
    drafter_class: type[nn.Module] | None = None
    drafter_model_id: str | None = None
    drafter_config: dict | None = None
    # Why the drafter cannot run on this checkpoint, or None when it can. Called with the full HF
    # config (before the per-modality unwrap), so it can tell a newer release of the same
    # model_type from the one the drafter was trained against. ``--with-drafter`` is refused when
    # it returns a reason. None accepts every checkpoint.
    drafter_unsupported_reason: Callable[[Any], str | None] | None = None
    # Extra model-specific fields of metadata.json's ``language`` block, built at export
    # time from ``(model_id_or_path, hf_config)`` (e.g. HybridAgent's ``latent_reasoning``);
    # the first argument is resolved through the export backend (``hub.resolve_local``).
    language_metadata: Callable[[str, Any], dict[str, Any]] | None = None


def _muse_glimmer_drafter_unsupported(hf_config: Any) -> str | None:
    """The Muse Glimmer 1.0 drafter is trained for 1.0. Only a config that positively identifies as
    1.0 gets it: a vision_config without the 1.5 flag. 1.5 sets that flag; a config with no
    vision_config cannot be identified, so it is refused too.

    Keyed on the checkpoint's config rather than its hub id, so a local directory is judged the
    same way as a hub download.
    """
    vision = getattr(hf_config, "vision_config", None)
    if isinstance(vision, dict):
        is_1_5 = vision.get("use_ij_pos_encoding", False)
    else:
        is_1_5 = getattr(vision, "use_ij_pos_encoding", False)
    if is_1_5:
        return "a Muse Glimmer 1.5 checkpoint (vision_config.use_ij_pos_encoding is set)"
    if not vision:
        return "a Muse Glimmer checkpoint not identified as 1.0 (it has no vision_config)"
    return None


@lru_cache(maxsize=1)
def _get_registry() -> dict[str, ModelEntry]:
    """Build the model registry (cached singleton). Lazy imports to avoid circular deps."""
    from coreai_models.models.ios.mistral import MistralForCausalLMForiOS
    from coreai_models.models.ios.olmo2 import Olmo2ForCausalLMForiOS
    from coreai_models.models.ios.qwen2 import Qwen2ForCausalLMForiOS
    from coreai_models.models.ios.qwen3 import Qwen3ForCausalLMForiOS
    from coreai_models.models.ios.qwen3_5 import Qwen3_5ForCausalLMForiOS
    from coreai_models.models.macos.diffusion_gemma import DiffusionGemmaEncoder
    from coreai_models.models.macos.gemma3_text import Gemma3ForCausalLM
    from coreai_models.models.macos.gemma3n import Gemma3nForCausalLM
    from coreai_models.models.macos.gpt_oss import GptOssForCausalLM
    from coreai_models.models.macos.hybridagent import HybridAgentForCausalLM
    from coreai_models.models.macos.hybridagent_latent_reasoning import (
        latent_reasoning_language_metadata,
    )
    from coreai_models.models.macos.mistral import MistralForCausalLM
    from coreai_models.models.macos.mixtral import MixtralForCausalLM
    from coreai_models.models.macos.muse_glimmer import MuseGlimmerForCausalLM
    from coreai_models.models.macos.muse_glimmer_drafter_ring import MuseGlimmerDrafterForCausalLM
    from coreai_models.models.macos.olmo2 import Olmo2ForCausalLM
    from coreai_models.models.macos.phi3 import Phi3ForCausalLM
    from coreai_models.models.macos.qwen2 import Qwen2ForCausalLM
    from coreai_models.models.macos.qwen3 import Qwen3ForCausalLM
    from coreai_models.models.macos.qwen3_5 import Qwen3_5ForCausalLM
    from coreai_models.models.macos.qwen3_moe import Qwen3MoeForCausalLM
    from coreai_models.models.macos.qwen3_vl import (
        Qwen3VLForCausalLM,
    )
    from coreai_models.models.macos.qwen4 import Qwen4ForCausalLM, qwen4_language_metadata

    return {
        "diffusion_gemma_text": ModelEntry(
            macos_class=DiffusionGemmaEncoder,
            hf_config_attr="text_config",
        ),
        "gemma3_text": ModelEntry(
            macos_class=Gemma3ForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="language_model.",
        ),
        "gemma3n_text": ModelEntry(
            macos_class=Gemma3nForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
        ),
        "gpt_oss": ModelEntry(
            macos_class=GptOssForCausalLM,
        ),
        # HybridAgent: Qwen3 backbone + HybridLink latent adapter. The checkpoint reports
        # model_type "qwen3", so it is selected via `model_type_override="hybridagent"`.
        # Its bundle declares `language.latent_reasoning` for the Swift latent runner.
        "hybridagent": ModelEntry(
            macos_class=HybridAgentForCausalLM,
            language_metadata=latent_reasoning_language_metadata,
        ),
        "mistral": ModelEntry(
            macos_class=MistralForCausalLM,
            ios_class=MistralForCausalLMForiOS,
        ),
        "mixtral": ModelEntry(
            macos_class=MixtralForCausalLM,
        ),
        "olmo2": ModelEntry(
            macos_class=Olmo2ForCausalLM,
            ios_class=Olmo2ForCausalLMForiOS,
        ),
        "muse_glimmer_text": ModelEntry(
            macos_class=MuseGlimmerForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
            drafter_class=MuseGlimmerDrafterForCausalLM,
            drafter_model_id="meta-models/Muse-Glimmer-30B-assistant",
            drafter_unsupported_reason=_muse_glimmer_drafter_unsupported,
            drafter_config={
                "num_draft_tokens": 5,
                "shared_embeddings": True,
            },
        ),
        "muse_glimmer_assistant": ModelEntry(
            macos_class=MuseGlimmerDrafterForCausalLM,
            tokenizer_model_id="meta-models/Muse-Glimmer-30B",
        ),
        "phi3": ModelEntry(
            macos_class=Phi3ForCausalLM,
        ),
        "qwen2": ModelEntry(
            macos_class=Qwen2ForCausalLM,
            ios_class=Qwen2ForCausalLMForiOS,
        ),
        "qwen3": ModelEntry(
            macos_class=Qwen3ForCausalLM,
            ios_class=Qwen3ForCausalLMForiOS,
        ),
        "qwen3_moe": ModelEntry(
            macos_class=Qwen3MoeForCausalLM,
        ),
        # Qwen3.5 / Qwen3.5-MoE: hybrid full-attention + gated-delta-net decoders.
        # Both checkpoints wrap the decoder under `text_config` / `model.language_model.`.
        "qwen3_5": ModelEntry(
            macos_class=Qwen3_5ForCausalLM,
            ios_class=Qwen3_5ForCausalLMForiOS,
            ios_export_script="models/qwen3_5/export.py",
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
        ),
        "qwen3_5_moe": ModelEntry(
            macos_class=Qwen3_5ForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
        ),
        # Qwen4-MoE: the Qwen3.5-MoE stack plus hyper-connections and an n-gram PLE layer, with
        # dense attention (see qwen4.py).
        "qwen4_moe": ModelEntry(
            macos_class=Qwen4ForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
            tokenizer_subfolder="tokenizer-compat",
            # The prefill chunk defaults and the n-gram hash constants for `ngram_ids`.
            language_metadata=qwen4_language_metadata,
        ),
        # Qwen3-VL: vision-language model.
        # macos_class = standard text decoder (input_ids, for text-only use).
        # Qwen3VLForCausalLMEmbeddings is used by the VLM export script (takes inputs_embeds).
        "qwen3_vl": ModelEntry(
            macos_class=Qwen3VLForCausalLM,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
        ),
    }


# Type alias for the remapping dict
MODEL_TYPE_REMAPPING: dict[str, str] = {
    "gemma3": "gemma3_text",
    "gemma3n": "gemma3n_text",
    "diffusion_gemma": "diffusion_gemma_text",
    "muse_glimmer": "muse_glimmer_text",
    "qwen2_5": "qwen2",
    "smollm3": "qwen2",
}


def get_model_entry(model_type: str) -> ModelEntry:
    """Look up a model by HuggingFace model_type."""
    registry = _get_registry()
    remapped = MODEL_TYPE_REMAPPING.get(model_type, model_type)
    if remapped not in registry:
        available = ", ".join(sorted(registry.keys()))
        raise KeyError(f"Unknown model type '{model_type}'. Available: {available}")
    return registry[remapped]


def list_models() -> list[str]:
    """List all supported model types."""
    return sorted(_get_registry().keys())
