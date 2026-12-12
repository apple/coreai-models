# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Golden logits of the tiny Qwen4 checkpoint, computed by the transformers ``qwen4_moe`` reference.

Two stages, run in two environments:

1. ``build FOLDER`` runs in the repo environment. It writes the tiny checkpoint of
   ``_tiny_qwen4.random_tiny_qwen4`` (seeded) in the reference's key layout: the
   per-projection attention and delta-net names that the loader fuses, and the joined n-gram
   table in shards. Only the layout changes; no value is transformed.
2. ``reference CHECKPOINT OUT --transformers-commit SHA`` runs in an environment with the
   reference transformers, torch and safetensors (no coreai_models). It loads CHECKPOINT with
   ``AutoModelForCausalLM``, runs :data:`GOLDEN_INPUT_IDS` and writes the float32 logits, the
   input ids and the generation metadata to OUT.

``test_qwen4_golden.py`` rebuilds the checkpoint with stage 1, checks its digest against OUT's
metadata, and compares the loader's eager logits with OUT's logits.

Regenerate, with the reference venv built from the transformers tree at the commit given:

    uv run python -m python.tests.test_model_units.test_models.make_qwen4_golden build DIR
    <reference-venv>/bin/python -I make_qwen4_golden.py reference DIR FIXTURE \
        --transformers-commit SHA

where make_qwen4_golden.py is this file and FIXTURE is ``data/qwen4_tiny_golden.safetensors``.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

#: The fixture the unit test compares with.
FIXTURE = Path(__file__).resolve().parent / "data" / "qwen4_tiny_golden.safetensors"

#: The seed of the checkpoint's weights (``random_tiny_qwen4``'s default).
SEED = 0

#: Two sequences of 24 tokens. Row 0 holds the end-of-sequence token (7) once, at position 9, so
#: the n-gram hash's masking after EOS is exercised; row 1 has none.
GOLDEN_INPUT_IDS = [
    [
        12,
        45,
        101,
        3,
        88,
        160,
        19,
        77,
        5,
        7,
        140,
        33,
        9,
        121,
        64,
        199,
        2,
        58,
        97,
        176,
        11,
        130,
        46,
        25,
    ],
    [
        60,
        8,
        150,
        91,
        27,
        143,
        4,
        118,
        39,
        166,
        72,
        13,
        190,
        55,
        103,
        6,
        84,
        29,
        175,
        99,
        17,
        128,
        61,
        36,
    ],
]


def checkpoint_sha256(tensors: dict[str, torch.Tensor]) -> str:
    """A digest of a checkpoint's tensors: each name, dtype, shape and bytes, in name order."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name].detach().contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _share_qk_norms(model) -> None:
    """Make each attention layer's per-head norm copies equal to one shared norm.

    The published layout has one ``q_norm`` and one ``k_norm`` vector per layer, which the loader
    expands over the heads. The random model draws every head's copy separately, so the copies
    are set to the first query head's and the first key head's before the layout is written.
    """
    with torch.no_grad():
        for layer in model.model.layers:
            if layer.layer_type != "full_attention":
                continue
            weight = layer.self_attn.qk_norm.weight
            n_heads = layer.self_attn.n_heads
            weight[:n_heads] = weight[0:1]
            weight[n_heads:] = weight[n_heads : n_heads + 1]


def _unfuse(tensors: dict[str, torch.Tensor], model) -> None:
    """Rewrite the loader's fused attention and delta-net projections as the published names.

    Inverse of the fusions in ``qwen3_5.py`` (``_mutate_state_dict``): the query/gate rows of
    ``qkv_gate_proj`` back into ``q_proj``'s per-head ``[query | gate]``, ``in_proj_all`` back
    into ``in_proj_{qkv,z,b,a}``, and ``conv_weight`` (taps, channels) back into ``conv1d``.
    """
    from ._tiny_qwen4 import HF_STATE_DICT_PREFIX

    config = model.config
    n_heads, n_kv, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    key_dim = config.linear_key_head_dim * config.linear_num_key_heads
    value_dim = config.linear_value_head_dim * config.linear_num_value_heads
    conv_dim = 2 * key_dim + value_dim
    num_v = config.linear_num_value_heads
    for i, layer in enumerate(model.model.layers):
        p = f"{HF_STATE_DICT_PREFIX}layers.{i}."
        if layer.layer_type == "full_attention":
            qkv = tensors.pop(f"{p}self_attn.qkv_gate_proj.weight")
            q_end = n_heads * head_dim
            k_end = q_end + n_kv * head_dim
            v_end = k_end + n_kv * head_dim
            query, key, value, gate = qkv[:q_end], qkv[q_end:k_end], qkv[k_end:v_end], qkv[v_end:]
            q_proj = torch.stack(
                [query.reshape(n_heads, head_dim, -1), gate.reshape(n_heads, head_dim, -1)], dim=1
            )
            tensors[f"{p}self_attn.q_proj.weight"] = q_proj.reshape(2 * q_end, -1).contiguous()
            tensors[f"{p}self_attn.k_proj.weight"] = key.contiguous()
            tensors[f"{p}self_attn.v_proj.weight"] = value.contiguous()
            qk_norm = tensors.pop(f"{p}self_attn.qk_norm.weight")
            tensors[f"{p}self_attn.q_norm.weight"] = qk_norm[0, 0].contiguous()
            tensors[f"{p}self_attn.k_norm.weight"] = qk_norm[n_heads, 0].contiguous()
        else:
            fused = tensors.pop(f"{p}linear_attn.in_proj_all.weight")
            splits = [conv_dim, value_dim, num_v, num_v]
            names = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
            for name, part in zip(names, fused.split(splits, dim=0), strict=True):
                tensors[f"{p}linear_attn.{name}.weight"] = part.contiguous()
            conv = tensors.pop(f"{p}linear_attn.conv_weight")
            tensors[f"{p}linear_attn.conv1d.weight"] = (
                conv.transpose(0, 1).unsqueeze(1).contiguous()
            )


def published_layout(model) -> dict[str, torch.Tensor]:
    """The model's state dict under the published checkpoint's key names.

    ``to_hf_layout`` writes the experts, the n-gram shards and the PLE conv; the attention and
    delta-net projections are unfused here. The indexer's weights (which the loader drops, and
    which the reference reads only to choose blocks past the dense bound) get fixed values.
    """
    from ._tiny_qwen4 import HF_STATE_DICT_PREFIX, to_hf_layout

    _share_qk_norms(model)
    tensors = to_hf_layout(model.state_dict())
    _unfuse(tensors, model)
    generator = torch.Generator().manual_seed(SEED + 1)
    head_dim = model.config.indexer_head_dim
    for i, layer in enumerate(model.model.layers):
        if layer.layer_type != "full_attention":
            continue
        p = f"{HF_STATE_DICT_PREFIX}layers.{i}.self_attn.indexer."
        tensors[f"{p}index_qk_proj.weight"] = 0.05 * torch.randn(
            (model.config.indexer_n_heads + model.config.indexer_kv_heads) * head_dim,
            model.config.hidden_size,
            generator=generator,
        )
        for norm in ("q_layernorm", "k_layernorm"):
            tensors[f"{p}{norm}.weight"] = 0.3 * torch.randn(head_dim, generator=generator)
    return {key: value.contiguous() for key, value in tensors.items()}


def build_golden_checkpoint(folder: Path, seed: int = SEED) -> dict[str, torch.Tensor]:
    """Write the golden checkpoint into ``folder`` (``config.json`` and ``model.safetensors``)
    and return its tensors."""
    from transformers import AutoConfig

    from ._tiny_qwen4 import random_tiny_qwen4, tiny_qwen4_config

    folder.mkdir(parents=True, exist_ok=True)
    model = random_tiny_qwen4(seed)
    tensors = published_layout(model)
    # The published config is the top-level "qwen4_moe" with the text config under "text_config".
    AutoConfig.for_model("qwen4_moe", text_config=tiny_qwen4_config().to_dict()).save_pretrained(
        folder
    )
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    return tensors


def reference_fixture(
    checkpoint: Path, out: Path, transformers_commit: str, seed: int = SEED
) -> None:
    """Load ``checkpoint`` with the reference transformers; write the golden fixture to ``out``."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    tensors = load_file(str(checkpoint / "model.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    ids = torch.tensor(GOLDEN_INPUT_IDS, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=ids).logits.to(torch.float32).contiguous()
    ple = next(layer.ple.ple_embedding for layer in model.model.layers if layer.ple is not None)
    config = AutoConfig.from_pretrained(str(checkpoint)).to_dict()
    for volatile in ("_name_or_path", "transformers_version"):
        config.pop(volatile, None)
    metadata = {
        "generator": "make_qwen4_golden.py",
        "seed": str(seed),
        "checkpoint_sha256": checkpoint_sha256(tensors),
        "transformers_version": transformers.__version__,
        "transformers_commit": transformers_commit,
        "torch_version": torch.__version__,
        "reference_class": type(model).__name__,
        "attn_implementation": "eager",
        "dtype": "float32",
        "config": json.dumps(config, sort_keys=True),
        "reference_ngram_layer_multipliers": json.dumps(ple.layer_multipliers.tolist()),
        "reference_ngram_head_vocab_sizes": json.dumps(ple.ngram_heads_vocab_sizes.tolist()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"logits": logits, "input_ids": ids.to(torch.int32).contiguous()},
        str(out),
        metadata=metadata,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    build = stages.add_parser("build", help="write the tiny checkpoint (repo environment)")
    build.add_argument("folder", type=Path)
    reference = stages.add_parser("reference", help="write the golden fixture (reference env)")
    reference.add_argument("checkpoint", type=Path)
    reference.add_argument("out", type=Path)
    reference.add_argument("--transformers-commit", required=True)
    args = parser.parse_args(argv)
    if args.stage == "build":
        build_golden_checkpoint(args.folder)
    else:
        reference_fixture(args.checkpoint, args.out, args.transformers_commit)


if __name__ == "__main__":
    main()
