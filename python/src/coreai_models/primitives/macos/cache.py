# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from collections.abc import Sequence

import torch
from typing_extensions import Self

from coreai_models._constants import KEY_CACHE_NAME, VALUE_CACHE_NAME
from coreai_models.primitives._ops import mutable_cache_update_and_fetch, mutable_slice_update


def _kv_cache_dims(config, seq_len: int | None) -> tuple[int, int, int]:
    """``(n_kv_heads, max_seq_len, head_dim)`` of a KV cache built from ``config``: the cache
    length is ``seq_len`` (default: the config's context) and the head dim the config's, or
    ``hidden_size // num_attention_heads`` when the config has none."""
    n_kv_heads = config.num_key_value_heads
    max_seq_len = config.max_position_embeddings if seq_len is None else seq_len
    if getattr(config, "head_dim", None) is not None:
        head_dim = config.head_dim
    else:
        head_dim = config.hidden_size // config.num_attention_heads
    return n_kv_heads, max_seq_len, head_dim


class KVCache:
    # consts for the HF source model.
    # names start with _ to make sure that the users should ALWAYS
    # interact the caches from the KVCache class APIs.
    HF_K_BUFFER_NAME = "_full_cached_k"
    HF_V_BUFFER_NAME = "_full_cached_v"

    def __init__(
        self: Self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ):
        self._k_cache = k_cache
        self._v_cache = v_cache

    @classmethod
    def seq_len_dim(cls) -> int:
        """
        Get the dimension index for sequence length in the KVCache.
        """
        return 3

    @classmethod
    def create_cache_tensors(
        cls,
        config,
        dtype: torch.dtype = torch.float32,
        seq_len: int | None = None,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create zero-initialized KV cache tensors from a model config.

        Args:
            config: Model config supplying the layer/head dimensions.
            dtype: Cache dtype.
            seq_len: Sequence-dim length; defaults to ``config.max_position_embeddings``.
                Pass explicitly to build a trace-sized cache without mutating config.
            batch_size: Leading request-batch dim (dim 1). Defaults to 1.

        Returns:
            (k_cache, v_cache) of shape (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim).
        """
        n_kv_heads, max_seq_len, head_dim = _kv_cache_dims(config, seq_len)
        shape = (config.num_hidden_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        k_cache = torch.zeros(shape, dtype=dtype)
        v_cache = torch.zeros(shape, dtype=dtype)
        return k_cache, v_cache

    @classmethod
    def from_dimensions(
        cls,
        n_layers: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
    ) -> Self:
        """
        Create a KVCache object with specified dimensions.

        This method creates a standalone KV cache with custom dimensions.
        """
        k_cache = torch.zeros(n_layers, 1, n_kv_heads, max_seq_len, head_dim)
        v_cache = torch.zeros(n_layers, 1, n_kv_heads, max_seq_len, head_dim)
        return cls(k_cache, v_cache)

    def update_and_fetch(
        self: Self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_len: int | None = None,
        query_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # check query size
        if query_len is None:
            query_len = k.shape[-2]
        torch._check_is_size(query_len, message="int query length >= 0")
        torch._check(query_len <= self._k_cache.size(-2), message="query length <= context size")
        torch._check(query_len <= self._v_cache.size(-2), message="query length <= context size")

        # check offset
        torch._check_is_size(offset, message="int offset >= 0")
        torch._check(offset < self._k_cache.size(-2), message="offset < context size")
        torch._check(offset < self._v_cache.size(-2), message="offset < context size")

        # check layer index
        torch._check_is_size(layer_idx, message="int layer index >= 0")
        torch._check(
            layer_idx < self._k_cache.size(0),
            message="layer index < number of transformer layers",
        )
        torch._check(
            layer_idx < self._v_cache.size(0),
            message="layer index < number of transformer layers",
        )

        if seq_len is None:
            seq_len = offset + query_len

        torch._check_is_size(seq_len)
        device = self._k_cache.device

        compute_device = k.device
        cross_device = compute_device != device
        if cross_device:
            k = k.to(device)
            v = v.to(device)

        layer_index = torch.tensor((layer_idx,), dtype=torch.int32, device=device)
        layer_index_end = torch.tensor((layer_idx + 1,), dtype=torch.int32, device=device)

        # update k and fetch its populated prefix in a single fused op
        k_out = mutable_cache_update_and_fetch(
            x=self._k_cache,
            update=k,
            begin=torch.concatenate(
                [
                    layer_index,
                    torch.tensor((0,), dtype=torch.int32, device=device),
                    torch.tensor((0,), dtype=torch.int32, device=device),
                    torch.tensor((offset,), dtype=torch.int32, device=device),
                    torch.tensor((0,), dtype=torch.int32, device=device),
                ]
            ),
            end=torch.cat(
                [
                    layer_index_end,
                    torch.tensor((self._k_cache.size(1),), dtype=torch.int32, device=device),
                    torch.tensor((self._k_cache.size(2),), dtype=torch.int32, device=device),
                    torch.tensor((offset + k.size(-2),), dtype=torch.int32, device=device),
                    torch.tensor((self._k_cache.size(4),), dtype=torch.int32, device=device),
                ]
            ),
            layer_idx=layer_idx,
            seq_dim=-2,
            seq_len=seq_len,
        )

        # update v and fetch its populated prefix in a single fused op
        v_out = mutable_cache_update_and_fetch(
            x=self._v_cache,
            update=v,
            begin=torch.cat(
                [
                    layer_index,
                    torch.tensor((0,), dtype=torch.int32, device=device),
                    torch.tensor((0,), dtype=torch.int32, device=device),
                    torch.tensor((offset,), dtype=torch.int32, device=device),
                    torch.tensor((0,), dtype=torch.int32, device=device),
                ]
            ),
            end=torch.cat(
                [
                    layer_index_end,
                    # Mirror the K path (no ``int()``): wrapping the batch dim in ``int()``
                    # collapses a symbolic batch size to the trace constant, which breaks a
                    # dynamic-batch export. size(2)/size(4) are genuinely static.
                    torch.tensor((self._v_cache.size(1),), dtype=torch.int32, device=device),
                    torch.tensor((int(self._v_cache.size(2)),), dtype=torch.int32, device=device),
                    torch.tensor((offset + v.size(-2),), dtype=torch.int32, device=device),
                    torch.tensor((int(self._v_cache.size(4)),), dtype=torch.int32, device=device),
                ]
            ),
            layer_idx=layer_idx,
            seq_dim=-2,
            seq_len=seq_len,
        )

        if cross_device:
            return k_out.to(compute_device), v_out.to(compute_device)
        return k_out, v_out


class SSMState:
    """
    State Space Model (SSM) state cache for managing hidden states across layers.

    This class provides a mechanism to store and update SSM states (e.g., Mamba states)
    across multiple layers in a neural network. It uses a mutable slice update operation
    to efficiently update states for specific layers while maintaining the full state tensor.

    Attributes:
        _states (torch.Tensor): Internal tensor storing SSM states for all layers.
            Shape: (num_layers, batch_size, *state_dims) where:
                - num_layers: Number of transformer layers
                - batch_size: Batch size (typically 1 for inference)
                - *state_dims: Model-specific state dimensions (e.g., state_size, d_inner, etc.)
    """

    def __init__(
        self: Self,
        states: torch.Tensor,
    ) -> None:
        """
        Initialize the SSMState with a pre-allocated state tensor.

        Args:
            states (torch.Tensor): Pre-allocated tensor to store SSM states across layers.
                Shape: (num_layers, batch_size, *state_dims)
                - First dimension must correspond to the number of layers
                - Second dimension is typically batch_size (usually 1 for inference)
                - Remaining dimensions are model-specific state dimensions
        """
        self._states = states

    @property
    def states(self) -> torch.Tensor:
        """
        Get the full SSM state tensor.

        Returns:
            torch.Tensor: The complete state tensor containing states for all layers.
                Shape: (num_layers, batch_size, *state_dims)
        """
        return self._states

    def update_states(
        self: Self,
        layer_idx: int,
        new_state: torch.Tensor,
    ) -> None:
        """
        Update the SSM state for a specific layer.

        This method updates the state cache for a given layer using a mutable slice
        update operation. The update is performed in-place (conceptually) on the
        internal state tensor.

        Args:
            layer_idx (int): Index of the layer to update. Must be >= 0 and < num_layers.
            new_state (torch.Tensor): New state tensor for the specified layer.
                Shape: (batch_size, *state_dims)
                Should match the state dimensions excluding the layer dimension.

        Raises:
            RuntimeError: If layer_idx is out of bounds (>= number of layers).

        Note:
            The update operation uses torch.export-compatible size checking to ensure
            the layer index is valid. The new_state is automatically unsqueezed to add
            the layer dimension before updating.
        """
        cache = self._states

        # size checking for torch.export
        torch._check_is_size(layer_idx)
        torch._check(
            layer_idx < self._states.size(0),
        )

        if new_state.device != cache.device:
            new_state = new_state.to(cache.device)

        # use the slice_update to update the cache
        layer_index = torch.tensor((layer_idx,), dtype=torch.int32)
        layer_index_end = torch.tensor((layer_idx + 1,), dtype=torch.int32)

        mutable_slice_update(
            x=cache,
            update=new_state.unsqueeze(0),
            begin=torch.concatenate(
                [
                    layer_index,
                    *[torch.tensor((0,), dtype=torch.int32) for _ in range(cache.dim() - 1)],
                ]
            ),
            end=torch.cat(
                [
                    layer_index_end,
                    *[
                        torch.tensor((cache.size(i),), dtype=torch.int32)
                        for i in range(1, cache.dim())
                    ],
                ]
            ),
        )


def ring_window_causal_mask(
    query_len: int,
    capacity: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sliding-window causal mask for a ring-buffer KV cache.

    Reconstructs each slot's absolute position from the ring layout and applies
    causal + window + validity predicates. Companion to
    :meth:`RingKVCache.update_and_fetch`, i.e. the new K/V is assumed to be
    already written into the ring. Only correct for ``query_len == 1``; for
    multi-token steps use :func:`concat_window_causal_mask` instead.

    Args:
        query_len: number of query positions in this forward call
        capacity: ring buffer size (number of physical slots)
        offset: absolute position of the first query token
        window_size: sliding window size (typically == capacity)
        device: target device

    Returns:
        Boolean mask [query_len, capacity] — True means "attend to this slot"
    """
    row = torch.arange(query_len, device=device)
    q_pos = row.unsqueeze(-1) + offset  # (query_len, 1)

    slot = torch.arange(capacity, device=device)  # (capacity,)
    last_pos = offset + query_len - 1

    # Reconstruct absolute position stored in each slot.
    # Avoids tensor aten.remainder (unsupported in CoreAI MLIR).
    # last_pos % capacity is a scalar symint (sympy Mod) — legal.
    r = last_pos % capacity
    diff = r - slot  # (capacity,), range (-capacity, capacity)
    ring_back = torch.where(diff >= 0, diff, diff + capacity)
    k_pos = last_pos - ring_back  # (capacity,)
    k_pos = k_pos.unsqueeze(0)  # (1, capacity)

    causal = k_pos <= q_pos
    in_window = (q_pos - k_pos) < window_size
    nonneg = k_pos >= 0
    return causal & in_window & nonneg


def concat_window_causal_mask(
    query_len: int,
    capacity: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sliding-window causal mask for ``[cached ring ++ new keys]``, before the write.

    Companion to :meth:`RingKVCache.fetch_and_concat`: ``capacity`` ring slots at
    positions ``< offset``, then ``query_len`` new keys at ``offset..``. Reading
    before writing is what keeps a multi-token step correct.

    Returns a bool mask ``[query_len, capacity + query_len]`` (True = attend);
    columns ``[0, capacity)`` are ring slots, the rest are the new keys.
    """
    row = torch.arange(query_len, device=device)
    q_pos = row.unsqueeze(-1) + offset  # (query_len, 1)

    # Reconstruct each ring slot's absolute position by walking back from offset-1
    # (scalar modulo only, no tensor remainder; +capacity keeps it non-negative at offset 0).
    slot = torch.arange(capacity, device=device)  # (capacity,)
    last_pos = offset - 1
    r = (offset + capacity - 1) % capacity  # == last_pos % capacity
    diff = r - slot  # (capacity,), range (-capacity, capacity)
    ring_back = torch.where(diff >= 0, diff, diff + capacity)
    k_pos = (last_pos - ring_back).unsqueeze(0)  # (1, capacity)

    # Cached positions are all < offset, so causality is implicit; drop unwritten slots.
    ring_mask = ((q_pos - k_pos) < window_size) & (k_pos >= 0)

    new_pos = (row + offset).unsqueeze(0)  # (1, query_len)
    new_mask = (new_pos <= q_pos) & ((q_pos - new_pos) < window_size)

    return torch.cat([ring_mask, new_mask], dim=-1)


def linear_window_causal_mask(
    query_len: int,
    key_len: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sliding-window causal mask for a linear KV cache that holds positions ``0..key_len-1``.

    Companion to :class:`KVCache` reads, where SDPA's own ``window_size`` is not used: row ``i``
    is the query at ``offset + i`` and it attends key ``p`` iff ``0 <= q - p < window_size`` (the
    window includes the query). Every operand is a tensor (one ``arange`` and a ``narrow``): the
    bundled runtime's sub kernel rejects a tensor minus a sym int, which SDPA's window builds.

    Returns a bool mask ``[query_len, key_len]`` (True = attend).
    """
    positions = torch.arange(key_len, device=device)
    q_pos = positions.narrow(0, offset, query_len).unsqueeze(-1)  # (query_len, 1)
    k_pos = positions.unsqueeze(0)  # (1, key_len)
    diff = q_pos - k_pos
    return (diff >= 0) & (diff < window_size)


class RingKVCache:
    """Fixed-size ring KV cache for sliding-window layers; writes at position % capacity.

    Two patterns: ``fetch_and_concat`` -> attend -> ``update`` (read before write,
    any query_len, uses :func:`concat_window_causal_mask`); or ``update_and_fetch``
    -> attend (write first, cheaper, uses :func:`ring_window_causal_mask`; a
    multi-token step is correct only while ``offset + query_len <= capacity``).
    """

    def __init__(self, k_cache: torch.Tensor, v_cache: torch.Tensor) -> None:
        self._k_cache = k_cache
        self._v_cache = v_cache

    def capacity(self) -> int:
        return self._k_cache.shape[3]

    def fetch_and_concat(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached window with ``k``/``v`` appended (does not mutate; call
        :meth:`update` after attention). Pairs with concat_window_causal_mask.
        """
        torch._check_is_size(layer_idx)
        torch._check(layer_idx < self._k_cache.size(0))

        cached_k = self._k_cache.narrow(0, layer_idx, 1).squeeze(0)
        cached_v = self._v_cache.narrow(0, layer_idx, 1).squeeze(0)
        # cat copies, so results don't alias the cache (safe across update()).
        return torch.cat([cached_k, k], dim=-2), torch.cat([cached_v, v], dim=-2)

    def update(
        self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
        query_len: int | None = None,
    ) -> None:
        """Write K/V into the ring at ``offset % capacity``. Must not wrap:
        ``offset % capacity + query_len <= capacity``. Decode always holds; Swift
        splits prefill chunks at ring boundaries. Can't branch on the bound --
        ``offset`` is a symint under torch.export, so the exported graph does not
        check it.

        Raises:
            RuntimeError: in eager mode, if the write would wrap the ring.
        """
        if query_len is None:
            query_len = k.shape[-2]
        torch._check_is_size(query_len)
        torch._check_is_size(layer_idx)
        torch._check(layer_idx < self._k_cache.size(0))

        device = self._k_cache.device
        capacity = self.capacity()

        # Ring slot: offset % capacity (scalar symint, no tensor remainder)
        write_start = offset % capacity

        layer_index = torch.tensor((layer_idx,), dtype=torch.int32, device=device)
        layer_index_end = torch.tensor((layer_idx + 1,), dtype=torch.int32, device=device)

        for cache, update in ((self._k_cache, k), (self._v_cache, v)):
            mutable_slice_update(
                x=cache,
                update=update.unsqueeze(0),
                begin=torch.cat(
                    [
                        layer_index,
                        torch.tensor((0,), dtype=torch.int32, device=device),
                        torch.tensor((0,), dtype=torch.int32, device=device),
                        torch.tensor((write_start,), dtype=torch.int32, device=device),
                        torch.tensor((0,), dtype=torch.int32, device=device),
                    ]
                ),
                end=torch.cat(
                    [
                        layer_index_end,
                        torch.tensor((cache.size(1),), dtype=torch.int32, device=device),
                        torch.tensor((cache.size(2),), dtype=torch.int32, device=device),
                        torch.tensor((write_start + query_len,), dtype=torch.int32, device=device),
                        torch.tensor((cache.size(4),), dtype=torch.int32, device=device),
                    ]
                ),
            )

    def update_and_fetch(
        self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
        query_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write K/V at the ring position, then return the full cache for this layer.

        Only correct for ``query_len == 1`` — see the class docstring. Prefer
        :meth:`fetch_and_concat` + :meth:`update` for multi-token steps.

        Raises:
            RuntimeError: If the write would wrap around the ring buffer.
        """
        self.update(layer_idx, offset, k, v, query_len=query_len)
        k_out = self._k_cache.narrow(0, layer_idx, 1).squeeze(0)
        v_out = self._v_cache.narrow(0, layer_idx, 1).squeeze(0)
        return k_out, v_out


class PerLayerKVCache:
    """One KV cache per layer, each ``(1, batch, n_kv_heads, max_seq, head_dim)``: a model whose
    stacked cache would pass 2**31 elements at its longest context keeps every state below it
    (GPU slices and gathers compute 32-bit offsets). Same ``update_and_fetch`` as KVCache; the
    layer index picks the state pair."""

    def __init__(self: Self, states: Sequence[torch.Tensor]) -> None:
        """``states`` is the interleaved ``(k_0, v_0, k_1, v_1, ...)`` pairs."""
        if len(states) % 2:
            raise ValueError(f"A KV state is a (key, value) pair; got {len(states)} tensors.")
        self._layers = [KVCache(states[2 * i], states[2 * i + 1]) for i in range(len(states) // 2)]

    @classmethod
    def seq_len_dim(cls) -> int:
        """The dimension index of the token rows, as for KVCache."""
        return KVCache.seq_len_dim()

    @classmethod
    def state_names(cls, n_layers: int) -> tuple[str, ...]:
        """``keyCache0, valueCache0, keyCache1, ...``: the names of the ``n_layers`` pairs."""
        return tuple(
            name
            for i in range(n_layers)
            for name in (f"{KEY_CACHE_NAME}{i}", f"{VALUE_CACHE_NAME}{i}")
        )

    @classmethod
    def create_cache_tensors(
        cls,
        config,
        *,
        n_layers: int,
        dtype: torch.dtype = torch.float32,
        seq_len: int | None = None,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        """``2 * n_layers`` zero tensors, ``(key, value)`` per layer, each shaped as a one-layer
        ``KVCache``'s (``KVCache.create_cache_tensors`` reads the same config fields)."""
        n_kv_heads, max_seq_len, head_dim = _kv_cache_dims(config, seq_len)
        shape = (1, batch_size, n_kv_heads, max_seq_len, head_dim)
        return tuple(torch.zeros(shape, dtype=dtype) for _ in range(2 * n_layers))

    def update_and_fetch(
        self: Self,
        layer_idx: int,
        offset: int,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_len: int | None = None,
        query_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._layers[layer_idx].update_and_fetch(
            0, offset, k, v, seq_len=seq_len, query_len=query_len
        )

    def __len__(self: Self) -> int:
        return len(self._layers)


class DeltaNetCache:
    """Conv and recurrent state for gated-delta (linear attention) layers.

    Two ``SSMState`` tensors, both indexed by layer:

    - ``conv_states``: the trailing ``conv_kernel_size`` tokens feeding the depthwise
      causal conv, ``(n_layers, batch, conv_kernel_size, conv_dim)``.
    - ``recurrent_states``: ``(n_layers, batch, num_v_heads, head_k_dim, head_v_dim)``
      — the gated-delta rule's carried state.

    In a hybrid decoder ``n_layers`` counts the linear-attention layers, so the leading
    dim is indexed by position among *those* layers. Unlike ``KVCache`` neither grows
    with sequence length, so both are traced and exported at fixed shape.
    """

    def __init__(self: Self, conv_states: torch.Tensor, recurrent_states: torch.Tensor) -> None:
        self._conv_state = SSMState(conv_states)
        self._recurrent_state = SSMState(recurrent_states)

    @classmethod
    def create_cache_tensors(
        cls,
        config,
        *,
        n_layers: int,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create zero-initialized DeltaNet cache tensors from a model config.

        The conv window is stored channels-last, ``(..., conv_kernel_size, conv_dim)``:
        the ``(batch, seq, conv_dim)`` layout the fused input projection emits, so the
        conv reads and writes the state with plain slices.

        Args:
            config: Model config supplying the head dimensions.
            n_layers: Number of state rows: the count of linear-attention layers.
            dtype: State dtype.

        Returns:
            ``(conv_states, recurrent_states)`` tensors.
        """
        batch_size = 1
        num_v_heads = config.linear_num_value_heads
        num_k_heads = config.linear_num_key_heads
        head_k_dim = config.linear_key_head_dim
        head_v_dim = config.linear_value_head_dim
        key_dim = head_k_dim * num_k_heads
        value_dim = head_v_dim * num_v_heads
        conv_dim = key_dim * 2 + value_dim
        conv_kernel_size = config.linear_conv_kernel_dim

        conv_states = torch.zeros(n_layers, batch_size, conv_kernel_size, conv_dim, dtype=dtype)
        recurrent_states = torch.zeros(
            n_layers, batch_size, num_v_heads, head_k_dim, head_v_dim, dtype=dtype
        )
        return conv_states, recurrent_states

    def update_conv_state(self: Self, layer_idx: int, new_state: torch.Tensor) -> None:
        self._conv_state.update_states(layer_idx, new_state)

    def update_recurrent_state(self: Self, layer_idx: int, new_state: torch.Tensor) -> None:
        self._recurrent_state.update_states(layer_idx, new_state)

    @property
    def conv_states(self) -> torch.Tensor:
        return self._conv_state.states

    @property
    def recurrent_states(self) -> torch.Tensor:
        return self._recurrent_state.states
