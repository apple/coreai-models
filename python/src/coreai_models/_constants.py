# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Graph and runner contract constants.

A leaf module: imported by both ``models/`` and ``export/``, imports nothing from
either.
"""

# Graph name for the decode macOS export, which also serves prefill when no prefill
# graph is exported. iOS uses its own entrypoint names.
MAIN_GRAPH_NAME = "main"

# Optional second macOS entrypoint: the prefill graph. Same inputs and states as `main`,
# but no LM head and no outputs -- it only fills the KV cache. Emitted for models that opt
# in via `BaseForCausalLM.exports_prefill_graph`; the Swift runner uses it when present.
PREFILL_GRAPH_NAME = "prefill"

# KV cache names used by the Swift runner
KEY_CACHE_NAME = "keyCache"
VALUE_CACHE_NAME = "valueCache"

# Sliding (ring buffer) KV cache names — fixed-size states classified as .slidingCache
SLIDING_KEY_CACHE_NAME = "slidingKeyCache"
SLIDING_VALUE_CACHE_NAME = "slidingValueCache"

# Function name of the Gemma 4 draft head's program (one `draft_step_<n>` function per context
# bucket, plus the `draft_step.json` sidecar and the `draft_step.aimodel` asset).
DRAFT_STEP_FUNCTION_NAME = "draft_step"

# SSM state names for hybrid attention+SSM models (e.g. Qwen3.5)
CONV_STATES_NAME = "convStates"
RECURRENT_STATES_NAME = "recurrentStates"

# Qwen4 n-gram PLE state: the dilated short-conv window.
PLE_CONV_STATES_NAME = "pleConvStates"
# Qwen4's n-gram hash runs in the runtime: the `(B, S, n_heads)` int32 per-head table row ids
# input, and the metadata.json `language` field holds the hash constants the runtime computes
# them from.
NGRAM_IDS_INPUT_NAME = "ngram_ids"
NGRAM_HASH_METADATA_KEY = "ngram_hash"
# The metadata.json `language` fields that set the runtime's default prefill chunk size and the
# prompt length above which it chunks (`LanguageConfig.prefillChunkSize` and
# `prefillChunkThreshold`); a run's own `--chunk-size` / `--chunk-threshold` still win.
PREFILL_CHUNK_SIZE_METADATA_KEY = "prefill_chunk_size"
PREFILL_CHUNK_THRESHOLD_METADATA_KEY = "prefill_chunk_threshold"
# Trace-time KV cache sequence length, to bound peak trace memory. At inference the
# cache size is dynamic.
TRACE_KV_CACHE_SEQ_LEN = 2048
# The runtime's starting capacity (token rows) for a growing KV cache (`KVCacheStrategy.growing`).
RUNTIME_KV_CACHE_INITIAL_CAPACITY = 256

# Trace-time `input_ids` length and `position_ids` offset for export/quantization
QUANT_TRACE_QUERY_LEN = 16
QUANT_TRACE_OFFSET = 8

# Default max context length for iOS exports. Users can raise it via
# --max-context-length (up to the model's max_position_embeddings).
IOS_DEFAULT_MAX_CONTEXT_LENGTH = 4096


# ---------------------------------------------------------------------------
# iOS graph I/O names (must match what the Swift runner expects)
# ---------------------------------------------------------------------------

LOAD_EMBEDDINGS_FUNCTION_NAME = "load_embeddings"
GATHER_EMBEDDINGS_FUNCTION_NAME = "gather_embeddings"
EXTEND_FUNCTION_NAME = "extend"
PROMPT_OPT_FUNCTION_NAME = "prompt_opt"

EMBEDDING_TABLE_INPUT_NAME = "embedding_table"
LOAD_EMBEDDINGS_OUTPUT_NAME = "embedding_table"
TOKEN_IDS_INPUT_NAME = "in_new_token_ids"
GATHERED_EMBEDDINGS_OUTPUT_NAME = "gathered_embeddings"

TRANSFORMER_INPUT_NAME = "transformer_input"
POSITION_IDS_INPUT_NAME = "position_ids"
# Precomputed RoPE rows, `(1, q, width)`, for graphs that take cos/sin instead of `position_ids`
# (Gemma 4's dual table, Qwen3.5's multimodal RoPE with `--host-rope`).
ROPE_COS_INPUT_NAME = "rope_cos"
ROPE_SIN_INPUT_NAME = "rope_sin"
IN_STEP_INPUT_NAME = "in_step"
CAUSAL_MASK_INPUT_NAME = "causal_mask"
KEY_CACHE_INPUT_NAME = "key_cache"
VALUE_CACHE_INPUT_NAME = "value_cache"
KEY_CACHE_OUTPUT_NAME = "new_k_cache"
VALUE_CACHE_OUTPUT_NAME = "new_v_cache"
OUTPUT_LOGITS_NAME = "out_logits"

# Whether exports embed debug information into .aimodel. Off by default, which puts
# the converter in RELEASE mode and embeds minimum debug information. The
# --include-debug-info flag turns it on (DEBUG mode).
DEFAULT_INCLUDE_DEBUG_INFO = False

# Additive attention bias of a masked key in the Neural Engine embedding graphs; 0.0 attends.
MASK_NEG = -30000.0

# Max of the dynamic batch dim for `--attention-mask batched` exports when
# --dynamic-batch-size is not given.
DEFAULT_DYNAMIC_MAX_BATCH_SIZE = 8

# metadata.json schema version (default for all bundle kinds).
METADATA_VERSION = "0.2"
# Batched LLM bundles use 0.3 (adds the max_batch_size field).
METADATA_VERSION_BATCHED = "0.3"
# LLM bundles with a `language.ngram_hash` field use 0.4 (0.3 plus that field).
METADATA_VERSION_NGRAM_HASH = "0.4"

# Core AI GPU gathers from a single constant return wrong/zero rows for rows
# starting at or past this element (apple/coreai-models#313). Tables this large are split.
MAX_GATHER_CONSTANT_ELEMENTS = 2**31
