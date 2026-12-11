# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""macOS Qwen4-MoE (Qwen4-35B-A3B) text decoder.

The Qwen3.5-MoE hybrid stack -- three gated-delta-net layers, then one gated
full-attention layer, with a routed-expert MoE on every layer -- reused from
``qwen3_5.py``, plus three new parts:

- **Hyper-connections.** The residual is ``hc_count`` copies of the hidden state,
  concatenated to ``(B, S, hc_count * hidden_size)``. Before every attention and MoE
  block a low-rank gate mixes the copies into the block's input, and the block's output
  is added back into each copy with a learned per-copy weight. There are no pre-norms
  and no final norm: each mixer's grouped RMSNorm takes their place.
- **N-gram per-layer embedding (PLE)** on the layers in ``ple_layer_ids`` (one-based).
  Hashed bigram and trigram ids of each token and the ones before it index a large
  embedding table; the looked-up rows are gated into every residual copy and run
  through a dilated depthwise causal conv. The runtime hashes the ids (they arrive as the
  ``ngram_ids`` input, from the constants in the bundle's ``language.ngram_hash``), and a
  fixed-size state carries the conv window from one call to the next.
- **Attention.** The checkpoint's sparse-attention indexer is not exported: every attention
  layer runs dense causal attention over the whole KV cache. Up to ``indexer_budget +
  indexer_compress_ratio - 1`` tokens (2,051) the reference selects every token, so the two
  agree; past that the reference attends to a budget of tokens, and outputs can differ.

The multi-token-prediction head and the vision tower are not exported.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
import torch.nn as nn
from typing_extensions import Self, override

from coreai_models._constants import (
    CONV_STATES_NAME,
    MAIN_GRAPH_NAME,
    NGRAM_HASH_METADATA_KEY,
    NGRAM_IDS_INPUT_NAME,
    PLE_CONV_STATES_NAME,
    PREFILL_CHUNK_SIZE_METADATA_KEY,
    PREFILL_CHUNK_THRESHOLD_METADATA_KEY,
    RECURRENT_STATES_NAME,
    RUNTIME_KV_CACHE_INITIAL_CAPACITY,
)
from coreai_models.models.base import (
    BaseForCausalLM,
    EagerState,
    FileBackedTensors,
    TraceSpec,
    load_safetensors_mmap,
    write_safetensors_streaming,
)
from coreai_models.models.macos.qwen3_5 import Attention, Qwen3_5ForCausalLM, SparseMoeBlock
from coreai_models.models.macos.qwen3_5 import GatedDeltaNet as _Qwen3_5GatedDeltaNet
from coreai_models.primitives.macos.cache import (
    DeltaNetCache,
    KVCache,
    PerLayerKVCache,
    SSMState,
)
from coreai_models.primitives.macos.rms_norm import GroupedRMSNorm, RMSNormGated

# ---------------------------------------------------------------------------
# N-gram hash parameters. A port of the reference implementation's derivation, which
# the checkpoint also stores as int64 buffers: the multipliers come from splitmix64 of a
# seed, the per-head table sizes are the primes following `ngram_vocab_size_base - 1`.
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def ngram_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """Odd multipliers, one per n-gram position, small enough that ``token * m`` fits int64."""
    multiplier_max = ((1 << 63) - 1) // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def ngram_head_vocab_sizes(ngram_vocab_size_base: int, n_heads: int, first_head: int) -> list[int]:
    """Prime table size of each hash head: head ``h`` gets the ``h + 1``-th prime after
    ``ngram_vocab_size_base - 1``, counting heads across all PLE layers."""
    primes, p = [], ngram_vocab_size_base - 1
    while len(primes) < first_head + n_heads:
        p += 1
        if _is_prime(p):
            primes.append(p)
    return primes[first_head:]


# ---------------------------------------------------------------------------
# Exact 64-bit hashing in int32.
#
# The reference hash is `(t0 * m0) ^ (t1 * m1) [^ (t2 * m2)]` in int64, reduced modulo a
# per-head prime. The Python conversion toolchain (coreai_torch and coreai-core) narrows
# int64 to int32, although the Core AI IR itself allows si64, so int64 products would
# wrap silently. The products are therefore carried as base-2**14 limbs: limb products
# stay below 2**28, the XOR is limb-wise, and the reduction is Horner's rule in 7-bit
# steps, `r * 128 + chunk < 2**31` for primes below 2**24.
# ---------------------------------------------------------------------------

_LIMB_BITS = 14


def _split_limbs(value: int, bits: int = _LIMB_BITS) -> list[int]:
    limbs = []
    while value:
        limbs.append(value & ((1 << bits) - 1))
        value >>= bits
    return limbs or [0]


def _divmod_pow2(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``divmod(x, 2**bits)`` for non-negative int32 ``x``."""
    d = torch.tensor(1 << bits, dtype=torch.int32, device=x.device)
    q = torch.floor_divide(x, d)
    return q, x - q * d


def _mod(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """``x mod p`` for non-negative int32 ``x``; ``p`` broadcasts against it."""
    return torch.remainder(x, p)


class NGramEmbedding(nn.Module):
    """Hashed bigram/trigram lookup: ``heads_per_ngram`` table rows per n-gram order.

    Each order ``n`` (2..ngram_size) hashes the token and the ``n - 1`` before it into
    ``heads_per_ngram`` ids, one per head, each into that head's own prime-sized table.
    The looked-up rows are concatenated to ``ple_embed_dim``.

    The checkpoint stores the heads' tables back to back as one ~20B-parameter table (in
    shards). Here each head is its own ``nn.Embedding``, so quantization works on ~1B
    parameters at a time; as one module it needs float32 temporaries far beyond 64 GB.

    A token never sees past the end-of-sequence token before it: context taken from
    before an EOS is replaced by EOS.
    """

    def __init__(self, config, embedding_dim: int, ple_layer_index: int) -> None:
        super().__init__()
        self.ngram_size = ngram_size = config.ngram_size
        self.context_len = ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        n_heads = (ngram_size - 1) * self.heads_per_ngram
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos
        if ngram_size != 3:
            raise ValueError(
                f"Only ngram_size 3 (bigrams and trigrams) is supported, got {ngram_size}."
            )
        if config.vocab_size >= 1 << 28:
            raise ValueError("The int32 hash assumes token ids below 2**28.")

        self.multipliers = ngram_layer_multipliers(
            config.vocab_size, ngram_size, ple_layer_index, getattr(config, "seed", 1234)
        )
        self.head_vocab_sizes = ngram_head_vocab_sizes(
            config.ngram_vocab_size_base, n_heads, ple_layer_index * n_heads
        )
        if max(self.head_vocab_sizes) >= 1 << 24:
            raise ValueError("The int32 hash reduction assumes per-head primes below 2**24.")
        # Where each head's rows start in the checkpoint's joined table.
        self.head_offsets = [sum(self.head_vocab_sizes[:i]) for i in range(n_heads)]
        self.ngram_tables = nn.ModuleList(
            nn.Embedding(rows, embedding_dim // n_heads) for rows in self.head_vocab_sizes
        )

    def _limb_product(self, tokens: list[torch.Tensor], m: int) -> list[torch.Tensor]:
        """``tokens * m`` as base-2**14 limbs, least significant first."""
        m_limbs = _split_limbs(m)
        n_out = len(tokens) + len(m_limbs)
        limbs, carry = [], None
        for k in range(n_out):
            col = carry
            for a, t in enumerate(tokens):
                b = k - a
                if 0 <= b < len(m_limbs) and m_limbs[b]:
                    term = t * m_limbs[b]
                    col = term if col is None else col + term
            if col is None:
                col = torch.zeros_like(tokens[0])
            carry, limb = _divmod_pow2(col, _LIMB_BITS)
            limbs.append(limb)
        return limbs

    def _reduce(self, limbs: list[torch.Tensor], heads: slice) -> torch.Tensor:
        """The limbs' value modulo each head's prime: ``(B, S, n_heads)`` row ids."""
        device = limbs[0].device
        primes = torch.tensor(self.head_vocab_sizes[heads], dtype=torch.int32, device=device)
        seven = torch.tensor(128, dtype=torch.int32, device=device)
        r = None
        for limb in reversed(limbs):
            hi, lo = _divmod_pow2(limb.unsqueeze(-1), 7)
            r = _mod(hi if r is None else r * seven + hi, primes)
            r = _mod(r * seven + lo, primes)
        return r

    @property
    def n_heads(self) -> int:
        return len(self.head_vocab_sizes)

    def hash_constants(self) -> dict[str, Any]:
        """What a runtime needs to compute :meth:`hash_ids` itself, as JSON-ready ints:
        ``id_i = ((t0*m0) ^ (t1*m1) [^ (t2*m2)]) mod head_primes[i]`` over exact integers,
        bigram heads first; positions before the sequence start read ``initial_history``."""
        return {
            "multipliers": list(self.multipliers),
            "head_primes": list(self.head_vocab_sizes),
            "heads_per_ngram": self.heads_per_ngram,
            "eos_token_id": self.eos_token_id,
            "history_len": self.context_len,
            "initial_history": [self.eos_token_id] * self.context_len,
        }

    def hash_ids(self, history: torch.Tensor) -> torch.Tensor:
        """Per-head row ids ``(B, S, n_heads)`` int32 of the last ``S`` tokens of ``history``.

        ``history`` is ``(B, context_len + S)`` int32 token ids: the ``context_len``
        tokens before this call, then this call's tokens.
        """
        seq_len = history.shape[1] - self.context_len
        torch._check_is_size(seq_len)
        eos = torch.tensor(self.eos_token_id, dtype=torch.int32, device=history.device)
        t0 = history.narrow(1, 2, seq_len)
        t1 = history.narrow(1, 1, seq_len)
        # A trigram's oldest token is masked when the token between is an EOS. (An EOS in
        # either slot already reads as EOS, so no other masking is needed.)
        t2 = torch.where(t1 == eos, eos, history.narrow(1, 0, seq_len))

        def token_limbs(t: torch.Tensor) -> list[torch.Tensor]:
            hi, lo = _divmod_pow2(t, _LIMB_BITS)
            return [lo, hi]

        p0 = self._limb_product(token_limbs(t0), self.multipliers[0])
        p1 = self._limb_product(token_limbs(t1), self.multipliers[1])
        p2 = self._limb_product(token_limbs(t2), self.multipliers[2])
        bigram = [torch.bitwise_xor(a, b) for a, b in zip(p0, p1, strict=True)]
        trigram = [torch.bitwise_xor(a, b) for a, b in zip(bigram, p2, strict=True)]

        h = self.heads_per_ngram
        return torch.cat(
            [self._reduce(bigram, slice(0, h)), self._reduce(trigram, slice(h, 2 * h))], -1
        )

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Embeddings ``(B, S, embedding_dim)`` of per-head row ids ``(B, S, n_heads)``."""
        rows = [table(ids[..., i]) for i, table in enumerate(self.ngram_tables)]
        return torch.cat(rows, dim=-1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Embeddings ``(B, S, embedding_dim)`` of the last ``S`` tokens of ``history``
        (see :meth:`hash_ids`)."""
        return self.lookup(self.hash_ids(history))


class HyperConnection(nn.Module):
    """Mix the ``hc_count`` residual copies into one block input, and add the block's
    output back into each copy."""

    def __init__(self, config, inject: bool = True) -> None:
        super().__init__()
        self.hc_count = hc = config.hc_count
        self.hidden_size = d = config.hidden_size
        self.hc_norm = GroupedRMSNorm(hc * d, d, config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc * d, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc * d, bias=False)
        self.block_inject_weight = nn.Linear(hc * d, hc, bias=False) if inject else None

    def mix(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The block input ``(B, S, hidden)``, and the normalized residual."""
        h_normed = self.hc_norm(h)
        w = nn.functional.silu(self.input_mix_weight_down(h_normed) / self.hc_count)
        w = torch.sigmoid(self.input_mix_weight_up(w))
        # A sum and a scale, not `.mean()`: a mean reduction feeding the 4-bit MoE expert
        # matmuls aborts on the GPU ("scale should be half or float" in MPS's quantized
        # matmul); Qwen3.5's RMSNorm-fed experts never hit it.
        mixed = (w * h_normed).unflatten(-1, (self.hc_count, self.hidden_size)).sum(dim=-2)
        mixed = mixed * (1.0 / self.hc_count)
        return mixed, h_normed

    def forward(
        self, h: torch.Tensor, block: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        mixed, h_normed = self.mix(h)
        inject = 2 * torch.sigmoid(self.block_inject_weight(h_normed) / self.hc_count)
        out = block(mixed)
        return h + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class PLECache:
    """The n-gram PLE conv states, one row per PLE layer: the trailing conv inputs,
    ``(n_ple, batch, conv_state_len, hc_count * hidden)``, channels-last."""

    def __init__(self, conv_states: torch.Tensor) -> None:
        self.conv = SSMState(conv_states)

    @classmethod
    def create_conv_states(cls, config, *, dtype: torch.dtype) -> torch.Tensor:
        n_ple = max(len(config.ple_layer_ids or []), 1)
        conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        return torch.zeros(
            n_ple, 1, conv_state_len, config.hc_count * config.hidden_size, dtype=dtype
        )


class PLELayer(nn.Module):
    """Gate hashed n-gram features into every residual copy, then add local context with a
    dilated depthwise causal conv. Returns ``(B, S, hc_count * hidden)``."""

    def __init__(self, config, ple_layer_index: int) -> None:
        super().__init__()
        self.ple_layer_index = ple_layer_index
        self.hc_count = hc = config.hc_count
        self.hidden_size = d = config.hidden_size
        eps = config.rms_norm_eps
        ple_dim = config.ple_embed_dim
        self.ple_embedding = NGramEmbedding(config, ple_dim, ple_layer_index)
        self.key_proj = nn.Linear(ple_dim, hc * d, bias=False)
        self.value_proj = nn.Linear(ple_dim, d, bias=False)
        self.norm_key = GroupedRMSNorm(hc * d, d, eps)
        self.norm_query = GroupedRMSNorm(hc * d, d, eps)
        self.norm_conv = GroupedRMSNorm(hc * d, d, eps)
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.conv_dilation = config.ngram_size
        self.conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        # Tap-major (kernel, channels), as in the gated delta net (a bare Parameter keeps
        # the quantizer off it). `_mutate_state_dict` converts HF's (channels, 1, kernel).
        self.conv_weight = nn.Parameter(torch.zeros(self.conv_kernel_size, hc * d))

    def _short_conv(self, x: torch.Tensor, cache: PLECache | None) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        state_len = self.conv_state_len
        if cache is not None:
            previous = cache.conv.states[self.ple_layer_index]
        else:
            previous = torch.zeros(batch_size, state_len, channels, dtype=x.dtype, device=x.device)
        conv_input = torch.cat([previous, x], dim=1)
        if cache is not None:
            cache.conv.update_states(
                self.ple_layer_index, conv_input.narrow(1, -state_len, state_len)
            )
        # out[t] = sum_k w[k] * x[t - (K - 1 - k) * dilation]: tap k reads conv_input at
        # t + k * dilation, as the state prepends (K - 1) * dilation earlier inputs.
        out = conv_input.narrow(1, 0, seq_len) * self.conv_weight[0]
        for tap in range(1, self.conv_kernel_size):
            out = (
                out
                + conv_input.narrow(1, tap * self.conv_dilation, seq_len) * self.conv_weight[tap]
            )
        return nn.functional.silu(out)

    def forward(
        self, h: torch.Tensor, cache: PLECache | None, ngram_ids: torch.Tensor
    ) -> torch.Tensor:
        """``ngram_ids`` ``(B, S, n_heads)``: the table row ids of each head (see
        :meth:`NGramEmbedding.hash_ids`)."""
        hc, d = self.hc_count, self.hidden_size
        embeddings = self.ple_embedding.lookup(ngram_ids).to(h.dtype)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (hc, d))
        value = self.value_proj(embeddings)
        query = self.norm_query(h).unflatten(-1, (hc, d))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(d)
        gate = torch.clamp(gate.abs(), min=1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        return gated_value.flatten(-2) + self._short_conv(gated_value_normed, cache)


class GatedDeltaNet(_Qwen3_5GatedDeltaNet):
    """Qwen3.5's gated delta net, with the output gate's activation from the config
    (``output_gate_type``: a sigmoid on Qwen4, SiLU on Qwen3.5). Its ``GatedDeltaUpdate`` runs
    on the runtime's ``gated_delta_update`` kernel. At Qwen4's head dim (128) the kernel is exact
    at every call length; at head dim 16 (the unit-test configs) it is not, for calls longer
    than 63 tokens. The bundle's default call length is :data:`PREFILL_CHUNK_TOKENS`."""

    def __init__(self, config, layer_idx: int, cache_layer_idx: int | None = None) -> None:
        super().__init__(config, layer_idx, cache_layer_idx)
        activation = getattr(config, "output_gate_type", None) or config.hidden_act
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=activation)


def _kv_states_in_place(entries: dict[str, Any], kv_states: Any) -> dict[str, Any]:
    """``entries`` with the stacked ``k_cache`` and ``v_cache`` of the base contract replaced by
    one ``kv_states`` entry, at ``k_cache``'s position, so the dict keeps forward's order."""
    out: dict[str, Any] = {}
    for name, item in entries.items():
        if name == "k_cache":
            out["kv_states"] = kv_states
        elif name != "v_cache":
            out[name] = item
    return out


def _layer_types(config) -> list[str]:
    """``config.layer_types`` with ``indexed_attention`` (the name transformers >= 5.26 gives
    the checkpoint's attention layers) read as Qwen3.5's ``full_attention``, which sizes the KV
    cache. Read through here rather than renaming one config object: the pipeline loads the
    config more than once."""
    return ["full_attention" if t == "indexed_attention" else t for t in config.layer_types]


class TransformerBlock(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        layer_types = _layer_types(config)
        self.layer_type = layer_types[layer_idx]
        # States carry one row per layer of their own type (see qwen3_5.TransformerBlock).
        cache_layer_idx = layer_types[:layer_idx].count(self.layer_type)
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_idx, cache_layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = Attention(config, layer_idx, cache_layer_idx)
        else:
            raise ValueError(f"Unknown layer type {self.layer_type!r}.")
        # gate and up share one GatherMM (`switch_mlp.gate_up_proj`); see `_stack_experts`.
        self.mlp = SparseMoeBlock(config, fuse_gate_up=True)
        # `ple_layer_ids` is one-based.
        ple_ids = list(config.ple_layer_ids or [])
        self.ple = (
            PLELayer(config, ple_ids.index(layer_idx + 1)) if layer_idx + 1 in ple_ids else None
        )
        self.attn_hyper_connection = HyperConnection(config)
        self.mlp_hyper_connection = HyperConnection(config)

    def forward(
        self,
        h: torch.Tensor,
        position_ids: torch.IntTensor,
        kv_cache: KVCache | PerLayerKVCache | None,
        delta_cache: DeltaNetCache | None,
        ple_cache: PLECache | None,
        ngram_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            h = h + self.ple(h, ple_cache, ngram_ids)
        if self.layer_type == "linear_attention":
            h = self.attn_hyper_connection(h, lambda x: self.linear_attn(x, cache=delta_cache))
        else:
            h = self.attn_hyper_connection(
                h, lambda x: self.self_attn(x, position_ids, cache=kv_cache)
            )
        return self.mlp_hyper_connection(h, self.mlp)


class Qwen4Model(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.hyper_connection_mixer = HyperConnection(config, inject=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        kv_cache: KVCache | PerLayerKVCache | None = None,
        delta_cache: DeltaNetCache | None = None,
        ple_cache: PLECache | None = None,
        ngram_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for layer in self.layers:
            h = layer(
                h,
                position_ids,
                kv_cache,
                delta_cache,
                ple_cache,
                ngram_ids,
            )
        mixed, _ = self.hyper_connection_mixer.mix(h)
        return mixed


class Qwen4ForCausalLM(Qwen3_5ForCausalLM):
    """Qwen4-MoE text decoder with dense attention. Inherits Qwen3.5's export contract
    (per-type state sizing, the prefill graph) and weight fusions, keeps the KV cache as one
    state pair per attention layer (:class:`PerLayerKVCache`), and adds the PLE input and state.

    The n-gram hash runs in the runtime: ``main`` and ``prefill`` take ``ngram_ids``
    ``(B, S, n_heads)`` int32, each column a row of one head's table (see
    :meth:`NGramEmbedding.hash_ids`), and only the conv window is a PLE state. The bundle's
    ``language.ngram_hash`` (:func:`qwen4_language_metadata`) carries the hash constants.
    """

    # transformers has no Qwen4 class at the pinned version; the macOS export loads the
    # checkpoint through `from_hf_memory_efficient`, which does not need one.
    _HF_MODEL_CLASS = None
    _EXPECTED_KEY_PREFIXES = (*Qwen3_5ForCausalLM._EXPECTED_KEY_PREFIXES, "hyper_connection_mixer.")

    #: The KV cache is one state pair per layer (`kv_states`, a tuple), which graph-mode
    #: quantization cannot pair with its flat signature.
    supports_graph_quantization = False
    #: The KV cache length the export traces at: the runtime's starting capacity, so the caches'
    #: Dims start where the runtime's growing cache starts.
    trace_kv_cache_seq_len: ClassVar[int] = RUNTIME_KV_CACHE_INITIAL_CAPACITY

    @override
    def _init_model(self, config) -> None:
        if hasattr(config, "text_config"):
            config = config.text_config
            self.config = config
        if len(config.ple_layer_ids or []) != 1:
            raise ValueError(
                "The ngram_ids input carries one PLE layer's ids; this config has "
                f"ple_layer_ids={config.ple_layer_ids}."
            )
        self.model = Qwen4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    @override
    def _count_layer_type(cls, config, layer_type: str) -> int:
        return _layer_types(config)[: config.num_hidden_layers].count(layer_type)

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        ngram_ids: torch.Tensor,
        kv_states: tuple[torch.Tensor, ...],
        conv_states: torch.Tensor,
        recurrent_states: torch.Tensor,
        ple_conv_states: torch.Tensor,
    ) -> torch.Tensor | tuple:
        out = self.model(
            input_ids,
            position_ids,
            PerLayerKVCache(kv_states),
            DeltaNetCache(conv_states, recurrent_states),
            PLECache(ple_conv_states),
            ngram_ids,
        )
        if self.prefill_mode:
            return ()
        return self.lm_head(out)

    # ------------------------------------------------------------------
    # N-gram ids, as the runtime computes them.
    # ------------------------------------------------------------------

    def ngram_embedding(self) -> NGramEmbedding:
        """The (one) PLE layer's n-gram embedding."""
        return next(layer.ple.ple_embedding for layer in self.model.layers if layer.ple)

    def initial_ngram_history(self, batch_size: int = 1) -> torch.Tensor:
        """The token history before a sequence's first token: ``(B, context_len)`` EOS."""
        emb = self.ngram_embedding()
        return torch.full((batch_size, emb.context_len), emb.eos_token_id, dtype=torch.int32)

    # ------------------------------------------------------------------
    # Export contract: Qwen3.5's, with one KV pair per attention layer, `ngram_ids` after
    # `position_ids`, and the PLE state(s) after the delta-net states.
    # ------------------------------------------------------------------

    @override
    def export_input_names(self) -> dict[str, tuple[str, ...]]:
        names = super().export_input_names()[MAIN_GRAPH_NAME]
        return {MAIN_GRAPH_NAME: (*names, NGRAM_IDS_INPUT_NAME)}

    @override
    def export_state_names(self) -> dict[str, tuple[str, ...]]:
        # An instance method: the KV pairs follow this model's config.
        kv = PerLayerKVCache.state_names(self.kv_cache_layer_count(self.config))
        return {
            MAIN_GRAPH_NAME: (
                *kv,
                CONV_STATES_NAME,
                RECURRENT_STATES_NAME,
                PLE_CONV_STATES_NAME,
            )
        }

    @classmethod
    @override
    def create_kv_cache_tensors(
        cls, config, dtype: torch.dtype = torch.float32, seq_len: int | None = None
    ) -> tuple[torch.Tensor, ...]:
        """One ``(key, value)`` pair per full-attention layer, as separate tensors (see
        :class:`PerLayerKVCache`)."""
        return PerLayerKVCache.create_cache_tensors(
            config, n_layers=cls.kv_cache_layer_count(config), dtype=dtype, seq_len=seq_len
        )

    @override
    def new_eager_state(
        self, *, dtype: torch.dtype, device: torch.device | str, max_seq_len: int | None = None
    ) -> EagerState:
        """Empty caches for one sequence of at most ``max_seq_len`` tokens (default: context)."""
        state = super().new_eager_state(dtype=dtype, device=device, max_seq_len=max_seq_len)
        with torch.device(device):
            conv = PLECache.create_conv_states(self.config, dtype=dtype)
        return _NgramEagerState(
            (*state.tensors, conv), history=self.initial_ngram_history().to(device)
        )

    @override
    def eager_forward_args(self, input_ids: torch.Tensor, state: EagerState) -> tuple[Any, ...]:
        args = super().eager_forward_args(input_ids, state)
        # The KV pairs are one tuple argument, `kv_states`, after `position_ids`.
        n_kv = 2 * self.kv_cache_layer_count(self.config)
        args = (*args[:2], tuple(args[2 : 2 + n_kv]), *args[2 + n_kv :])
        assert isinstance(state, _NgramEagerState)
        history = torch.cat([state.history, input_ids.to(torch.int32)], dim=1)
        ngram_ids = self.ngram_embedding().hash_ids(history)
        return (*args[:2], ngram_ids, *args[2:])

    @override
    def eager_step(self, input_ids: torch.Tensor, state: EagerState) -> torch.Tensor:
        logits = super().eager_step(input_ids, state)
        assert isinstance(state, _NgramEagerState)
        history = torch.cat([state.history, input_ids.to(torch.int32)], dim=1)
        state.history = history[:, -state.history.shape[1] :]
        return logits

    @override
    def build_reference_inputs(
        self, config, target_dtype: torch.dtype, spec: TraceSpec
    ) -> dict[str, dict[str, Any]]:
        graphs = super().build_reference_inputs(config, target_dtype, spec)
        conv = PLECache.create_conv_states(config, dtype=target_dtype)
        kv_states = self.create_kv_cache_tensors(
            config, dtype=target_dtype, seq_len=spec.cache_seq_len
        )
        main = _kv_states_in_place(graphs[MAIN_GRAPH_NAME], kv_states)
        # Forward's order: `ngram_ids` right after `position_ids`, before the states.
        n_heads = (config.ngram_size - 1) * config.heads_per_ngram
        ngram_ids = torch.randint(
            0, config.ngram_vocab_size_base, (spec.batch_size, spec.query_len, n_heads)
        ).to(torch.int32)
        items = list(main.items())
        main = dict([*items[:2], ("ngram_ids", ngram_ids), *items[2:]])
        main["ple_conv_states"] = conv
        graphs[MAIN_GRAPH_NAME] = main
        return graphs

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        if spec.max_batch_size is not None:
            raise ValueError("Qwen4 exports batch 1.")
        graphs = super().build_dynamic_shapes(config, spec)
        main = graphs[MAIN_GRAPH_NAME]
        # One Dim per KV state, as the base's k_seq_len / v_seq_len, so the runtime may bind
        # each at its own capacity.
        n_kv = 2 * self.kv_cache_layer_count(config)
        # A static cache pins every state's dims, so each leaf is None: torch.export takes a
        # pytree-shaped dynamic_shapes only, and a bare None for the tuple input raises.
        if spec.caches_are_static:
            kv_states = tuple(None for _ in range(n_kv))
        else:
            kv_states = tuple(
                {
                    PerLayerKVCache.seq_len_dim(): torch.export.Dim(
                        f"kv_seq_len_{j}", min=spec.cache_seq_len, max=spec.max_context_length
                    )
                }
                for j in range(n_kv)
            )
        main = _kv_states_in_place(main, kv_states)
        graphs[MAIN_GRAPH_NAME] = main
        # The same `seq_ids` (and batch) Dims as `input_ids`.
        main["ngram_ids"] = dict(main["input_ids"])
        main["ple_conv_states"] = None
        return graphs

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        self._normalize_keys(state_dict)
        self._stack_experts(state_dict)
        # Fuses the attention / delta-net projections.
        super()._mutate_state_dict(state_dict)
        for key in list(state_dict):
            # Dense attention needs no sparse-attention indexer. The hash buffers are int64,
            # which the loader casts to the compute dtype; NGramEmbedding derives them from the
            # config.
            if ".self_attn.indexer." in key or key.endswith(
                ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
            ):
                del state_dict[key]

        for i, layer in enumerate(self.model.layers):
            if layer.ple is None:
                continue
            prefix = f"model.layers.{i}.ple."
            conv_key = f"{prefix}conv1d.weight"
            if conv_key in state_dict:
                conv = state_dict.pop(conv_key)
                state_dict[f"{prefix}conv_weight"] = conv.squeeze(1).transpose(0, 1).contiguous()
            self._split_ngram_shards(
                state_dict,
                f"{prefix}ple_embedding.",
                layer.ple.ple_embedding,
                spill_dir=self._spill_dir,
                file_backed=self._file_backed,
                layer_index=i,
            )

    def _stack_experts(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Map the expert weights onto ``switch_mlp.{gate_up,down}_proj.weight``.

        ``switch_mlp.gate_up_proj.weight`` is ``(1, E, 2 * I, H)``: gate rows, then up rows,
        which ``SwitchGLU(fuse_gate_up=True)`` splits back apart after one GatherMM.

        The published checkpoint stores the experts fused: ``experts.gate_up_proj``
        ``(E, 2 * I, H)``, already gate then up, and ``experts.down_proj`` ``(E, H, I)``.
        Checkpoints re-saved by transformers ``save_pretrained`` store them per expert
        (``experts.<e>.{gate,up,down}_proj.weight``). Handling both here keeps Qwen3.5's
        loader, which splits ``gate_up_proj``, from seeing them.
        """
        for i, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{i}.mlp."
            out = f"{prefix}switch_mlp."
            for proj in ("gate_up_proj", "down_proj"):
                fused_key = f"{prefix}experts.{proj}"
                if fused_key in state_dict:
                    state_dict[f"{out}{proj}.weight"] = state_dict.pop(fused_key).unsqueeze(0)

            n_experts = layer.mlp.switch_mlp.down_proj.weight.shape[1]
            stacked = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                keys = [f"{prefix}experts.{e}.{proj}.weight" for e in range(n_experts)]
                if keys[0] in state_dict:
                    stacked[proj] = torch.stack([state_dict.pop(k) for k in keys]).unsqueeze(0)
            if "gate_proj" in stacked:
                # (1, E, I, H) each -> (1, E, 2 * I, H), concatenated along the output dim.
                gate_up = torch.cat([stacked.pop("gate_proj"), stacked.pop("up_proj")], dim=-2)
                state_dict[f"{out}gate_up_proj.weight"] = gate_up
            if "down_proj" in stacked:
                state_dict[f"{out}down_proj.weight"] = stacked.pop("down_proj")

    @staticmethod
    def _split_ngram_shards(
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        embedding: NGramEmbedding,
        spill_dir: str | None = None,
        file_backed: FileBackedTensors | None = None,
        layer_index: int | None = None,
    ) -> None:
        """Re-cut ``ngram_embedding.shard_<n>.weight`` into ``ngram_tables.<h>.weight``.

        The shards are equal row ranges of the heads' tables laid back to back (plus
        padding rows no hash reaches), in numeric order. Each head's table is allocated
        untouched (its pages commit as they are written) and each shard is freed once
        copied, so the ~20B-parameter table is never held twice.

        With ``spill_dir`` (stream-weights loads), each head is written straight from the shards to
        ``<spill_dir>/ngram_head_<h>.safetensors`` and reloaded mmap-backed, so no head is held in
        RAM. ``file_backed`` registers the reloaded heads, so the loader does not copy them again.
        The spill files are named by ``layer_index``, so layers never overwrite each other's.
        """
        shard_prefix = f"{prefix}ngram_embedding.shard_"
        shard_keys = sorted(
            (k for k in state_dict if k.startswith(shard_prefix)),
            key=lambda k: int(k.removeprefix(shard_prefix).removesuffix(".weight")),
        )
        if not shard_keys:
            return
        dim, dtype = state_dict[shard_keys[0]].shape[1], state_dict[shard_keys[0]].dtype
        sizes, offsets = embedding.head_vocab_sizes, embedding.head_offsets
        if spill_dir is not None:
            if layer_index is None:
                raise ValueError("Spilling n-gram heads needs the layer index for the file names.")
            _spill_ngram_heads(
                state_dict, prefix, shard_keys, sizes, offsets, spill_dir, file_backed, layer_index
            )
            return
        tables = [torch.empty((rows, dim), dtype=dtype) for rows in sizes]
        start = 0
        for key in shard_keys:
            shard = state_dict.pop(key)
            end = start + shard.shape[0]
            for h, (offset, rows) in enumerate(zip(offsets, sizes, strict=True)):
                lo, hi = max(start, offset), min(end, offset + rows)
                if lo < hi:
                    tables[h][lo - offset : hi - offset].copy_(shard[lo - start : hi - start])
            start = end
            del shard
        if start < offsets[-1] + sizes[-1]:
            raise ValueError(f"n-gram shards cover {start} rows, the heads need more.")
        for h, table in enumerate(tables):
            state_dict[f"{prefix}ngram_tables.{h}.weight"] = table


def _spill_ngram_heads(
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    shard_keys: list[str],
    sizes: list[int],
    offsets: list[int],
    spill_dir: str,
    file_backed: FileBackedTensors | None,
    layer_index: int,
) -> None:
    """Write each n-gram head's rows to its own file, from the shards, and reload it.

    A head's rows are the pieces of the shards that its row range covers. They go to the file as
    views, so no row is copied into RAM: the reloaded head is a view of the file's pages. The
    file is ``layer_<i>_ngram_head_<h>.safetensors``, so two layers with n-gram tables never
    share a file.
    """
    shards = [state_dict.pop(key) for key in shard_keys]
    bounds: list[tuple[int, int]] = []
    start = 0
    for shard in shards:
        bounds.append((start, start + shard.shape[0]))
        start += shard.shape[0]
    if start < offsets[-1] + sizes[-1]:
        raise ValueError(f"n-gram shards cover {start} rows, the heads need more.")
    os.makedirs(spill_dir, exist_ok=True)
    for h, (offset, rows) in enumerate(zip(offsets, sizes, strict=True)):
        pieces = []
        for shard, (shard_lo, shard_hi) in zip(shards, bounds, strict=True):
            lo, hi = max(shard_lo, offset), min(shard_hi, offset + rows)
            if lo < hi:
                pieces.append(shard[lo - shard_lo : hi - shard_lo])
        path = os.path.join(spill_dir, f"layer_{layer_index}_ngram_head_{h}.safetensors")
        write_safetensors_streaming({"weight": pieces}, path)
        table = load_safetensors_mmap(path)["weight"]
        if file_backed is not None:
            file_backed.add(table)
        state_dict[f"{prefix}ngram_tables.{h}.weight"] = table


@dataclass
class _NgramEagerState(EagerState):
    """Eager caches plus the last ``context_len`` token ids, for the ``ngram_ids`` input."""

    history: torch.Tensor = field(default_factory=lambda: torch.empty(1, 0, dtype=torch.int32))


#: The bundle's default prefill call length (``language.prefill_chunk_size``) and the prompt
#: length above which the runtime chunks (``prefill_chunk_threshold``). 512-token calls were
#: checked on the real model (M2 Max, 64 GB): as close to the Hugging Face reference
#: as 63-token calls, no non-finite logits, and a faster prefill. A call's attention scores
#: grow with its length times the context, so longer calls cost more transient memory.
PREFILL_CHUNK_TOKENS = 512


def qwen4_language_metadata(hf_model_id: str, hf_config: Any) -> dict[str, Any]:
    """``ModelEntry.language_metadata`` hook: the prefill chunk size and threshold
    (:data:`PREFILL_CHUNK_TOKENS`), and ``language.ngram_hash``, the constants the runtime needs
    to compute the ``ngram_ids`` input (see :meth:`NGramEmbedding.hash_ids`)."""
    del hf_model_id
    config = getattr(hf_config, "text_config", hf_config)
    metadata: dict[str, Any] = {
        PREFILL_CHUNK_SIZE_METADATA_KEY: PREFILL_CHUNK_TOKENS,
        PREFILL_CHUNK_THRESHOLD_METADATA_KEY: PREFILL_CHUNK_TOKENS,
    }
    ple_ids = list(config.ple_layer_ids or [])
    if len(ple_ids) != 1:
        raise ValueError(f"ngram_hash describes one PLE layer; ple_layer_ids={ple_ids}.")
    with torch.device("meta"):
        embedding = NGramEmbedding(config, (config.ngram_size - 1) * config.heads_per_ngram, 0)
    metadata[NGRAM_HASH_METADATA_KEY] = embedding.hash_constants()
    return metadata
