# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""HybridAgent-8B-Agentic (togethercomputer/HybridAgent-8B-Agentic) for macOS.

A Qwen3-8B backbone plus *HybridLink*, a residual adapter that maps the last-layer
(post-final-norm) hidden state back into the input-embedding space, so the agent can
keep generating in latent mode without decoding a token. The decoder is the stock
Qwen3 one (token embedding inside the graph) with two extra ``main`` inputs that select
the first-layer input, and a second output ``latent_next = HybridLink(h)``:

  main(input_ids, position_ids, latent_in, use_latent; keyCache, valueCache)
      -> (logits, latent_next)
  prefill(input_ids, position_ids; keyCache, valueCache)  # stock Qwen3, no outputs

``h0 = use_latent ? latent_in : embed_tokens(input_ids)``. A latent step feeds the
previous step's ``latent_next`` with ``use_latent = 1`` and any valid ``input_ids``
(ignored); token chunks (prompt, observations, decoded text) feed ``use_latent = 0``.
"""

from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from typing_extensions import Self, override

from coreai_models._constants import MAIN_GRAPH_NAME
from coreai_models.models.base import EagerState, TraceSpec
from coreai_models.models.macos.qwen3 import Qwen3ForCausalLM, Qwen3Model
from coreai_models.primitives.macos.cache import KVCache

#: Extra ``main`` inputs that select the first-layer input; ``prefill`` omits them.
LATENT_IN_NAME = "latent_in"
USE_LATENT_NAME = "use_latent"

#: HybridLink weights shipped next to the backbone in the HF checkpoint.
HYBRIDLINK_WEIGHTS_FILE = "adapter.pt"


class HybridLink(nn.Module):
    """R(h) = post_ln(h + proj2(GELU(proj1(pre_ln(h))))).

    Same math and parameter names as ``hybrid_agent/hybridlink.py`` in the reference
    implementation (and therefore as ``adapter.pt``). GELU is the exact (erf) form.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(hidden_size, hidden_size)
        self.pre_ln = nn.LayerNorm(hidden_size)
        self.post_ln = nn.LayerNorm(hidden_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.proj2(self.act(self.proj1(self.pre_ln(h))))
        result: torch.Tensor = self.post_ln(h + out)
        return result


class HybridAgentModel(Qwen3Model):
    """Stock Qwen3 decoder stack whose first-layer input can be a latent instead."""

    def forward(  # type: ignore[override]  # latent inputs replace attn_mask
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        cache: KVCache,
        latent_in: torch.Tensor | None = None,
        use_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if latent_in is not None and use_latent is not None:
            # Arithmetic select, exact for a 0/1 flag: x * 1 == x and x * 0 == 0.
            # use_latent [1] and latent_in [1, 1, hidden] broadcast over [1, q, hidden].
            f = use_latent.to(h.dtype)
            h = h * (1 - f) + latent_in * f
        for layer in self.layers:
            h = layer(h, position_ids, cache)
        result: torch.Tensor = self.norm(h)
        return result


class HybridAgentForCausalLM(Qwen3ForCausalLM):
    """Engine-compatible HybridAgent decoder.

    ``main`` outputs ``logits`` [1, q, vocab] (stock Qwen3 convention) and
    ``latent_next`` [1, q, hidden]: HybridLink applied to the final-norm hidden state at
    every query position; the runtime feeds back the last row. A fixed ``[1, 1, hidden]``
    slice of the dynamic-length hidden state would be cheaper on paper, but it makes the
    Core AI encode of ``main`` wait for the GPU, so decode steps cannot be pipelined;
    decode runs ``main`` at q = 1, where both shapes cost the same. ``prefill`` is the
    stock id-only Qwen3 entrypoint.
    """

    # The prefill entrypoint drops `latent_in`/`use_latent`, which a flattened
    # graph-mode model cannot do (see BaseForCausalLM.export_prefill_input_names).
    supports_graph_quantization = False

    @override
    def _init_model(self, config) -> None:
        if self.use_attention_mask:
            # The mask would make the backbone's SDPA non-causal, but `forward` has no
            # attention-mask input to feed it.
            raise ValueError("HybridAgentForCausalLM does not support use_attention_mask=True.")
        self.model = HybridAgentModel(config, use_attention_mask=self.use_attention_mask)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        # Built off the meta device: the backbone loader (`from_hf_memory_efficient`)
        # rejects any parameter still on meta, and adapter.pt is loaded after it.
        with torch.device("cpu"):
            self.hybridlink = HybridLink(config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        latent_in: torch.Tensor | None = None,
        use_latent: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        # latent_in/use_latent default to None only so the prefill trace can omit them
        # (see export_prefill_input_names); the caches are always passed.
        if (latent_in is None) != (use_latent is None):
            raise ValueError("latent_in and use_latent must be passed together.")
        if k_cache is None or v_cache is None:
            raise ValueError("k_cache and v_cache are required.")
        cache = KVCache(k_cache, v_cache)
        h = self.model(input_ids, position_ids, cache, latent_in, use_latent)
        if self.prefill_mode:
            # Empty tuple rather than a bare `return`; see Qwen3ForCausalLM.forward.
            return ()
        logits = self.lm_head(h)
        latent_next = self.hybridlink(h)
        return logits, latent_next

    # ------------------------------------------------------------------
    # Export contract: Qwen3's, plus `latent_in`/`use_latent` inputs on `main`
    # and a second `latent_next` output.
    # ------------------------------------------------------------------

    @override
    def export_input_names(self) -> dict[str, tuple[str, ...]]:
        stock = super().export_input_names()[MAIN_GRAPH_NAME]
        return {MAIN_GRAPH_NAME: (*stock, LATENT_IN_NAME, USE_LATENT_NAME)}

    @override
    def export_prefill_input_names(self) -> tuple[str, ...]:
        return super().export_input_names()[MAIN_GRAPH_NAME]

    @override
    @classmethod
    def export_output_names(cls) -> dict[str, tuple[str, ...]]:
        return {MAIN_GRAPH_NAME: ("logits", "latent_next")}

    @override
    def build_reference_inputs(
        self, config, target_dtype: torch.dtype, spec: TraceSpec
    ) -> dict[str, dict[str, torch.Tensor]]:
        inputs = super().build_reference_inputs(config, target_dtype, spec)[MAIN_GRAPH_NAME]
        k_cache, v_cache = inputs.pop("k_cache"), inputs.pop("v_cache")
        return {
            MAIN_GRAPH_NAME: {
                **inputs,
                LATENT_IN_NAME: torch.randn(
                    spec.batch_size, 1, config.hidden_size, dtype=target_dtype
                ),
                USE_LATENT_NAME: torch.zeros(1, dtype=torch.int32),
                "k_cache": k_cache,
                "v_cache": v_cache,
            }
        }

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, dict]:
        shapes = super().build_dynamic_shapes(config, spec)[MAIN_GRAPH_NAME]
        return {MAIN_GRAPH_NAME: {**shapes, LATENT_IN_NAME: None, USE_LATENT_NAME: None}}

    # ------------------------------------------------------------------
    # Eager scoring (PyTorch-side perplexity and accuracy evals): token mode, logits only.
    # ------------------------------------------------------------------

    @override
    def eager_step(self, input_ids: torch.Tensor, state: EagerState) -> torch.Tensor:
        """Token-mode logits ``[1, query_len, vocab]``, advancing ``state`` past them.

        The caches go by keyword because ``forward`` takes ``latent_in``/``use_latent``
        before them; omitting both runs the stock Qwen3 path.
        """
        input_ids, position_ids, k_cache, v_cache = self.eager_forward_args(input_ids, state)
        logits, _ = self(input_ids, position_ids, k_cache=k_cache, v_cache=v_cache)
        state.offset += input_ids.shape[1]
        result: torch.Tensor = logits.reshape(1, input_ids.shape[1], -1)
        return result

    # ------------------------------------------------------------------
    # Weights
    # ------------------------------------------------------------------

    def load_hybridlink(self, huggingface_model_id: str, target_dtype: torch.dtype) -> None:
        """Load ``adapter.pt`` (the HybridLink state dict) from the HF checkpoint.

        ``huggingface_model_id`` may also be a local checkpoint directory.
        """
        if Path(huggingface_model_id).is_dir():
            model_dir = huggingface_model_id
        else:
            model_dir = snapshot_download(
                huggingface_model_id, allow_patterns=[HYBRIDLINK_WEIGHTS_FILE]
            )
        weights_path = Path(model_dir) / HYBRIDLINK_WEIGHTS_FILE
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"{huggingface_model_id} has no {HYBRIDLINK_WEIGHTS_FILE} (HybridLink weights)."
            )
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        state_dict = {k: v.to(target_dtype) for k, v in state_dict.items()}
        self.hybridlink.load_state_dict(state_dict, strict=True, assign=True)

    @override
    @classmethod
    def from_hf(
        cls,
        huggingface_model_id: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        disable_embedding_quantization: bool = False,
        use_attention_mask: bool = False,
    ) -> Self:
        return cls.from_hf_memory_efficient(
            huggingface_model_id,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            use_attention_mask=use_attention_mask,
        )

    @override
    @classmethod
    def from_hf_memory_efficient(
        cls,
        huggingface_model_id: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        hf_config_attr: str | None = None,
        hf_state_dict_prefix: str = "",
        disable_embedding_quantization: bool = False,
        use_attention_mask: bool = False,
    ) -> Self:
        model = super().from_hf_memory_efficient(
            huggingface_model_id,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            hf_config_attr=hf_config_attr,
            hf_state_dict_prefix=hf_state_dict_prefix,
            use_attention_mask=use_attention_mask,
        )
        model.load_hybridlink(huggingface_model_id, target_dtype)
        return model
