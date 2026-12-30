# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import glob
from pathlib import Path
from typing import Any

import safetensors
import torch

from coreai_models.hub import BackendName, resolve_checkpoint_dir


def load_named_tensors_from_weight_files(
    huggingface_model_id: str,
    backend: BackendName = "huggingface",
) -> dict[str, torch.Tensor]:
    """Download the model through the selected hub backend, then load all named tensors.

    ``huggingface_model_id`` may also be a local checkpoint directory, read in place.
    The hub manages local cache, so will not re-download if already cached.
    With the default backend this keeps the original
    ``huggingface_hub.snapshot_download`` call (via ``HuggingFaceBackend``).

    Raises:
        FileNotFoundError: if the checkpoint has no ``model*.safetensors`` file.
    """
    allow_patterns = [
        "*.json",
        "model*.safetensors",
        "*.py",
        "tokenizer.model",
        "*.tiktoken",
        "tiktoken.model",
        "*.txt",
        "*.jsonl",
        "*.jinja",
    ]
    path_str = resolve_checkpoint_dir(huggingface_model_id, backend, allow_patterns=allow_patterns)
    model_path = Path(path_str)
    weight_files = glob.glob(str(model_path / "model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No model*.safetensors files found in {model_path}")
    state_dict: dict[str, torch.Tensor] = {}
    for weight_file in weight_files:
        with safetensors.safe_open(weight_file, framework="pt") as safe_open:
            for key in safe_open.keys():  # noqa: SIM118
                if key in state_dict:
                    message = "not yet support tensors sharded across multiple files"
                    raise NotImplementedError(message)
                state_dict[key] = safe_open.get_tensor(key)
    return state_dict


def resolve_rope_theta(config: Any, default: float | None = None) -> float | None:
    """Locate RoPE theta across HuggingFace transformers versions.

    Transformers ≥ 4.x moved `config.rope_theta` into `config.rope_parameters`
    (and mirrored in `config.rope_scaling`). This helper checks the legacy
    attribute first, then the new dicts, and falls back to `default` if none
    is found. Callers that need to know whether RoPE scaling is in effect
    should use `is_default_rope_scaling()`.
    """
    theta = getattr(config, "rope_theta", None)
    if theta is not None:
        return theta
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict) and "rope_theta" in params:
        return params["rope_theta"]
    scaling = getattr(config, "rope_scaling", None)
    if isinstance(scaling, dict) and "rope_theta" in scaling:
        return scaling["rope_theta"]
    return default


def is_default_rope_scaling(config: Any) -> bool:
    """Return True if the config has no non-trivial RoPE scaling.

    Newer HuggingFace configs always populate `rope_scaling` with
    `{"rope_type": "default", ...}` even when no scaling is in effect. This
    helper lets callers guard against *actual* scaling (linear, yarn, …)
    without tripping on the benign default-shaped dict.
    """
    scaling = getattr(config, "rope_scaling", None)
    if scaling is None:
        return True
    return isinstance(scaling, dict) and scaling.get("rope_type", "default") == "default"


#: ``quantization_config.quant_method`` values of checkpoints whose weights are packed in a form
#: only an import path reads (the ``native_quantized`` LLM compression). Read as ordinary
#: weights they would fail to load, or load as garbage.
IMPORT_ONLY_QUANT_METHODS: frozenset[str] = frozenset({"fractional_q4"})


def checkpoint_quant_method(config: Any) -> str | None:
    """The ``quantization_config.quant_method`` a Hugging Face config declares, else None.

    ``config`` is a parsed ``config.json`` dict or a config object. For a multimodal checkpoint
    pass the top-level config: the text sub-config does not carry ``quantization_config``.
    """
    if isinstance(config, dict):
        quantization = config.get("quantization_config")
    else:
        quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        return None
    if isinstance(quantization, dict):
        return quantization.get("quant_method")
    return getattr(quantization, "quant_method", None)


def refuse_import_only_checkpoint(config: Any, reader: str) -> None:
    """Raise if ``config`` declares packed weights that ``reader`` cannot read.

    Raises:
        ValueError: if the checkpoint's quant_method is in ``IMPORT_ONLY_QUANT_METHODS``.
    """
    method = checkpoint_quant_method(config)
    if method in IMPORT_ONLY_QUANT_METHODS:
        raise ValueError(
            f"{reader} cannot read this checkpoint: its config.json declares packed {method!r} "
            "weights (quantization_config). Use the full-precision checkpoint."
        )
