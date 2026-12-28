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

    Newer HuggingFace configs always populate `rope_parameters` or `rope_scaling`
    with `{"rope_type": "default", ...}` even when no scaling is in effect. This
    helper lets callers guard against *actual* scaling (linear, yarn, …)
    without tripping on the benign default-shaped dict. Older configs name the
    key `type` instead of `rope_type`.
    """
    for name in ("rope_parameters", "rope_scaling"):
        params = getattr(config, name, None)
        if params is None:
            continue
        if not isinstance(params, dict):
            return False
        # Parameters keyed by layer type sit one level down, and Transformers can add an
        # outer `rope_type: default` next to them, so check both levels.
        entries = [params, *(value for value in params.values() if isinstance(value, dict))]
        if any(e.get("rope_type", e.get("type", "default")) != "default" for e in entries):
            return False
    return True
