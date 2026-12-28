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


def resolve_rope_type(params: dict[str, Any] | None) -> str:
    """Read the RoPE type from a config's `rope_parameters` or `rope_scaling` dict.

    Like Transformers, prefers `rope_type` over the older `type`.
    """
    params = params or {}
    return params.get("rope_type") or params.get("type") or "default"


def is_default_rope_scaling(config: Any) -> bool:
    """Return True if the config has no non-trivial RoPE scaling.

    Newer HuggingFace configs always populate `rope_parameters` or `rope_scaling`
    with `{"rope_type": "default", ...}` even when no scaling is in effect. This
    helper lets callers guard against *actual* scaling (linear, yarn, …)
    without tripping on the benign default-shaped dict.

    Callers build one RoPE for all layers from the flat parameters, so entries
    keyed by layer type only pass if they are identical to those.
    """
    for name in ("rope_parameters", "rope_scaling"):
        params = getattr(config, name, None)
        if params is None:
            continue
        if not isinstance(params, dict) or resolve_rope_type(params) != "default":
            return False
        flat = {key: value for key, value in params.items() if not isinstance(value, dict)}
        if any(value != flat for value in params.values() if isinstance(value, dict)):
            return False
    return True
