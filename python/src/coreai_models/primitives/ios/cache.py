# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import torch
from torch import nn
from typing_extensions import Self

from coreai_models.primitives._ops import mutable_cache_update_and_fetch


class KVCacheHandler:
    """
    KV Cache for iOS.

    For iOS, the layout of the KV cache is required to be different than on macOS.
    On iOS we must update on dim 4, whereas on macOS we use dim 3.
    The cache shape is: [n_layers, batch_size, n_kv_heads*head_dim, 1, max_seq_len]
    """

    @staticmethod
    def get_kv_cache_from_hf(
        config, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dim = config.hidden_size
        n_heads = config.num_attention_heads
        # Some HF configs (e.g. recent MistralConfig) declare `head_dim` but
        # leave it as None when not explicitly set. `getattr`'s default only
        # fires when the attribute is missing, not when it exists-but-is-None,
        # so we use `or` to fall back in both cases.
        head_dim = getattr(config, "head_dim", None) or (dim // n_heads)

        num_hidden_layers = config.num_hidden_layers
        num_key_value_heads = config.num_key_value_heads
        max_position_embeddings = config.max_position_embeddings

        key_cache = torch.zeros(
            (
                num_hidden_layers,
                1,
                num_key_value_heads * head_dim,
                1,
                max_position_embeddings,
            ),
            dtype=dtype,
        )
        value_cache = torch.zeros(
            (
                num_hidden_layers,
                1,
                num_key_value_heads * head_dim,
                1,
                max_position_embeddings,
            ),
            dtype=dtype,
        )
        return key_cache, value_cache

    def register_kv_cache(self, key_cache: torch.Tensor, value_cache: torch.Tensor):
        assert isinstance(key_cache, torch.Tensor), (
            f"Invalid key_cache type!, expected torch.Tensor, got {type(key_cache)}"
        )
        assert isinstance(value_cache, torch.Tensor), (
            f"Invalid value_cache type!, expected torch.Tensor, got {type(value_cache)}"
        )

        assert key_cache.shape == value_cache.shape, (
            f"key and value cache tensors must have the same shape, "
            f"got key: {key_cache.shape}, value: {value_cache.shape}"
        )

        self._k_cache = key_cache
        self._v_cache = value_cache

    def __init__(self: Self, n_layers: int, hidden_size: int):
        self._k_cache = None
        self._v_cache = None

        # Register constant buffers to the owner of this object for use in indexing the kv cache
        with torch.device("cpu"):
            self._zero = nn.Buffer(torch.zeros(1, dtype=torch.int32), persistent=False)
            self._one = nn.Buffer(torch.ones(1, dtype=torch.int32), persistent=False)
            self._hidden_size = nn.Buffer(
                torch.tensor([hidden_size], dtype=torch.int32), persistent=False
            )
            self._layer_indices = nn.Buffer(
                torch.arange(n_layers, dtype=torch.int32).unsqueeze(1), persistent=False
            )
            self._layer_indices_end = nn.Buffer(
                torch.arange(1, n_layers + 1, dtype=torch.int32).unsqueeze(1),
                persistent=False,
            )

    def gen_slice_args(
        self, layer_idx: int, offset: torch.IntTensor, num_token_updates: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_index = self._layer_indices[layer_idx].to(offset.device)
        layer_index_end = self._layer_indices_end[layer_idx].to(offset.device)
        begin = torch.cat(
            [
                layer_index,
                self._zero.to(offset.device),
                self._zero.to(offset.device),
                self._zero.to(offset.device),
                offset,
            ]
        )
        end = torch.cat(
            [
                layer_index_end,
                self._one.to(offset.device),
                self._hidden_size.to(offset.device),
                self._one.to(offset.device),
                offset + num_token_updates,
            ]
        )
        return begin, end

    def update_and_fetch(
        self: Self,
        layer_idx: int,
        offset: torch.IntTensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_token_updates: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the KV cache for a specific layer and return the updated cache for that layer.

        Args:
            layer_idx: Index of the transformer layer
            offset: Starting position in the sequence dimension for the update
            k: New key tensor to insert into the cache
            v: New value tensor to insert into the cache
            num_token_updates: Number of tokens being updated

        Returns:
            Tuple of (key_cache, value_cache) for the specified layer
        """

        assert self._k_cache is not None and self._v_cache is not None, (
            "Cannot call update_and_fetch before registering key/value cache!"
        )

        torch._check_is_size(layer_idx, message="int layer index >= 0")
        torch._check(
            layer_idx < self._k_cache.size(0),
            message="layer index < number of transformer layers",
        )
        torch._check(
            layer_idx < self._v_cache.size(0),
            message="layer index < number of transformer layers",
        )

        begin, end = self.gen_slice_args(layer_idx, offset, num_token_updates)

        # update k and fetch the full layer row in a single fused op.
        k_out = mutable_cache_update_and_fetch(
            x=self._k_cache,
            update=k,
            begin=begin,
            end=end,
            layer_idx=layer_idx,
            seq_dim=-1,
            seq_len=None,
        )

        # update v and fetch the full layer row in a single fused op
        v_out = mutable_cache_update_and_fetch(
            x=self._v_cache,
            update=v,
            begin=begin,
            end=end,
            layer_idx=layer_idx,
            seq_dim=-1,
            seq_len=None,
        )

        return k_out, v_out

    @property
    def k_cache(self) -> torch.Tensor:
        return self._k_cache

    @property
    def v_cache(self) -> torch.Tensor:
        return self._v_cache


class SinglePositionKVCacheHandler(KVCacheHandler):
    """KV cache for one query position at any offset, written as a whole-row rewrite.

    A Neural Engine slice update along the sequence axis of the interleaved iOS cache needs an
    aligned offset (a multiple of 4 positions on the devices measured), so a one-position write
    at an arbitrary ``in_step`` fails at run time. This handler blends the new key and value into
    the layer's cached row with a one-hot mask, ``row * (1 - onehot) + new * onehot``, and writes
    the whole row at offset 0. The result is exact (the blend multiplies by 0 and 1). The one-hot
    comes from the additive causal mask: ``exp(mask)`` is 1 up to the query position and 0 after
    it, so its difference with itself shifted by one position is 1 only at the query position.

    Call :meth:`set_write_position` with the causal mask before ``update_and_fetch``.
    """

    def set_write_position(self: Self, causal_mask: torch.Tensor) -> None:
        """Derive the write one-hot from a ``(1, max_seq, 1, 1)`` additive causal mask."""
        valid = torch.exp(causal_mask.reshape(1, 1, 1, -1))
        shifted = torch.cat([valid[..., 1:], torch.zeros_like(valid[..., :1])], dim=-1)
        self._write_onehot = valid - shifted

    @property
    def write_onehot(self: Self) -> torch.Tensor:
        """``(1, 1, 1, max_seq)``: 1 at the position being written, 0 elsewhere."""
        return self._write_onehot

    def update_and_fetch(
        self: Self,
        layer_idx: int,
        offset: torch.IntTensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_token_updates: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_token_updates != 1:
            raise ValueError(f"writes one position per call, got {num_token_updates}")
        onehot = self._write_onehot.to(k.dtype)
        keep = 1.0 - onehot
        k_row = self._k_cache[layer_idx] * keep + k * onehot
        v_row = self._v_cache[layer_idx] * keep + v * onehot
        max_seq = self._k_cache.shape[-1]
        return super().update_and_fetch(layer_idx, torch.zeros_like(offset), k_row, v_row, max_seq)


def causal_mask(
    max_context_length: int,
    query_len: int,
    offset: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Additive mask in the iOS layout ``(1, key, 1, query)``: query ``i`` sees keys to
    ``offset + i``.
    """
    keys = torch.arange(max_context_length, device=device).view(1, -1, 1, 1)
    queries = torch.arange(query_len, device=device).view(1, 1, 1, -1)
    mask = torch.zeros(1, max_context_length, 1, query_len, dtype=dtype, device=device)
    return mask.masked_fill(keys > offset + queries, float("-inf"))
