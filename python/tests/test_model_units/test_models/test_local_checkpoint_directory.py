# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The loaders that do not use the base ``from_hf_memory_efficient`` read a local checkpoint
directory in place too."""

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file
from transformers import GptOssConfig
from transformers import GptOssForCausalLM as HFGptOssForCausalLM
from transformers.models.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import (
    Gemma3nForCausalLM as HFGemma3nForCausalLM,
)

from coreai_models.models.base import BaseForCausalLM
from coreai_models.models.macos.gemma3n import Gemma3nForCausalLM
from coreai_models.models.macos.gpt_oss import GptOssForCausalLM
from coreai_models.models.macos.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerForCausalLMEmbeddings,
)
from coreai_models.models.macos.muse_glimmer_drafter_ring import MuseGlimmerDrafterForCausalLM

# Where the multimodal checkpoints keep the text decoder.
TEXT_PREFIX = "model.language_model."

TINY: dict[str, Any] = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=32,
    sliding_window=8,
    rms_norm_eps=1e-5,
)

StateDict = dict[str, torch.Tensor]
# Saves a tiny checkpoint in a folder. Returns a function that loads it and the saved weights.
SaveCheckpoint = Callable[[Path], tuple[Callable[[], torch.nn.Module], StateDict]]


def _write(folder: Path, config: dict[str, Any], tensors: StateDict) -> None:
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    save_file({k: v.detach().clone() for k, v in tensors.items()}, folder / "model.safetensors")


def _with_text_prefix(state_dict: StateDict) -> StateDict:
    return {
        TEXT_PREFIX + k.removeprefix("model.") if k.startswith("model.") else k: v
        for k, v in state_dict.items()
    }


def _save_gemma3n(tmp_path: Path) -> tuple[Callable[[], torch.nn.Module], StateDict]:
    config = Gemma3nTextConfig(
        **TINY | {"intermediate_size": [64, 64]},
        vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=8,
        laurel_rank=4,
        num_kv_shared_layers=0,
        activation_sparsity_pattern=[0.0, 0.0],
        layer_types=["sliding_attention", "full_attention"],
    )
    source = HFGemma3nForCausalLM(config).state_dict()
    # The published config.json has `rope_scaling: null`.
    text_config = config.to_dict() | {"rope_scaling": None}
    _write(tmp_path / "gemma3n", {"text_config": text_config}, _with_text_prefix(source))
    return (
        lambda: Gemma3nForCausalLM.from_hf_memory_efficient(
            str(tmp_path / "gemma3n"), target_dtype=torch.float32
        ),
        source,
    )


def _save_gpt_oss(tmp_path: Path) -> tuple[Callable[[], torch.nn.Module], StateDict]:
    config = GptOssConfig(
        **TINY,
        num_local_experts=4,
        num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    hf_model = HFGptOssForCausalLM(config)
    hf_model.save_pretrained(tmp_path / "gpt_oss")
    return (
        lambda: GptOssForCausalLM.from_hf_memory_efficient(
            str(tmp_path / "gpt_oss"), target_dtype=torch.float32
        ),
        hf_model.state_dict(),
    )


def _save_muse_glimmer(
    tmp_path: Path, model_class: type[BaseForCausalLM]
) -> tuple[Callable[[], torch.nn.Module], StateDict]:
    config = TINY | dict(
        attention_bias=False,
        hidden_activation="silu",
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        output_multiplier=0.196,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000, 0],
    )
    # transformers has no Muse Glimmer, so the reauthored model gives the weights.
    source = MuseGlimmerForCausalLM(SimpleNamespace(**config), model_device="cpu").state_dict()
    # The checkpoint has no qk_norm weights: the loader sets them to ones.
    saved = {k: v for k, v in source.items() if "qk_norm" not in k}
    _write(tmp_path / "muse", {"text_config": config}, _with_text_prefix(saved))
    return (
        lambda: model_class.from_hf_memory_efficient(
            str(tmp_path / "muse"), target_dtype=torch.float32
        ),
        source,
    )


def _save_muse_glimmer_drafter(tmp_path: Path) -> tuple[Callable[[], torch.nn.Module], StateDict]:
    config = TINY | {"rope_parameters": {"rope_theta": 500000.0}}
    source = MuseGlimmerDrafterForCausalLM(
        SimpleNamespace(**config), model_device="cpu"
    ).state_dict()
    # The embeddings and the lm_head come from the target checkpoint.
    shared = ("model.embed_tokens.weight", "lm_head.weight")
    drafter = {k.removeprefix("model."): v for k, v in source.items() if k not in shared}
    _write(tmp_path / "drafter", config, drafter)
    _write(
        tmp_path / "target",
        {"text_config": config},
        _with_text_prefix({k: source[k] for k in shared}),
    )
    return (
        lambda: MuseGlimmerDrafterForCausalLM.from_hf(
            str(tmp_path / "drafter"),
            target_dtype=torch.float32,
            target_model_id=str(tmp_path / "target"),
        ),
        source,
    )


@pytest.mark.parametrize(
    "save_checkpoint",
    [
        pytest.param(_save_gemma3n, id="gemma3n"),
        pytest.param(_save_gpt_oss, id="gpt_oss"),
        pytest.param(lambda p: _save_muse_glimmer(p, MuseGlimmerForCausalLM), id="muse_glimmer"),
        pytest.param(
            lambda p: _save_muse_glimmer(p, MuseGlimmerForCausalLMEmbeddings),
            id="muse_glimmer_embeddings",
        ),
        pytest.param(_save_muse_glimmer_drafter, id="muse_glimmer_drafter"),
    ],
)
def test_local_checkpoint_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_checkpoint: SaveCheckpoint
) -> None:
    """The weights come from the directory, with no Hub download."""
    load, source = save_checkpoint(tmp_path)
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda *args, **kwargs: pytest.fail("snapshot_download was called"),
    )

    loaded = load().state_dict()

    for name in ("lm_head.weight", "model.layers.1.self_attn.o_proj.weight"):
        assert torch.equal(loaded[name], source[name]), name


def test_directory_without_weights_is_an_error(tmp_path: Path) -> None:
    """gpt-oss loads with ``strict=False``, so no weight files must not mean an empty model."""
    load, _ = _save_gpt_oss(tmp_path)
    (tmp_path / "gpt_oss" / "model.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match=r"model\*\.safetensors"):
        load()
