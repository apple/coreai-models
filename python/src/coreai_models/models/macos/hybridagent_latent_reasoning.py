# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The ``language.latent_reasoning`` block of a HybridAgent bundle's metadata.json.

The Swift latent-reasoning runner reads it to drive latent mode: the anchor token ids,
the EOS set, the reference engine's inference defaults, the system prompt and the
decoder input contract (``decoder_inputs: "ids_or_latent"``, see ``hybridagent.py``).
The export pipeline writes it through the registry entry's ``language_metadata`` hook.
"""

from typing import Any

from transformers import AutoTokenizer, GenerationConfig

#: ``language.latent_reasoning.decoder_inputs``: ``main`` takes token ids or a latent.
DECODER_INPUTS = "ids_or_latent"

LATENT_OPEN = "<latent>"
LATENT_CLOSE = "</latent>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Decode policy of the reference batch runner: the `hybrid_inference/run_batch.py` defaults
# (togethercomputer/HybridAgent 1b41ceb), consumed by the Swift latent-reasoning runner. Every
# field is written to metadata.json, so no Swift-side fallback decides a bundle's behavior.
# The paper's evaluation (arXiv 2610.18861, App. H.3 "Inference Setups") uses the same
# sampling but other limits: 16-256 latent steps per latent span, at most 10 tool calls per
# trajectory, and a generation budget (text tokens plus latent steps) of 4,096 for math and
# knowledge-intensive search tasks and 24,000 for challenging agentic reasoning tasks.
HYBRID_AGENT_RUNTIME_DEFAULTS: dict[str, Any] = {
    "min_latent_steps": 4,
    "max_latent_steps": 200,
    "max_response_tokens": 4096,
    "max_tool_calls": 5,
    "max_python_calls": 5,
    "max_search_calls": 5,
    # run_batch.py ends a sample at the tool cap unless --continue_on_tool_cap.
    "terminate_on_tool_cap": True,
    "max_turns": 30,
    "tool_stop_tags": ["</python>", "</search>"],
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "repetition_penalty": 1.1,
    "think_guards": True,
    "reject_fabricated_result": True,
}

# Copied verbatim from hybrid_agent/prompts.py (SYSTEM_PROMPT) of the HybridAgent
# reference implementation, https://github.com/togethercomputer/HybridAgent (1b41ceb),
# under its MIT license:
#
# MIT License
#
# Copyright (c) 2026 The HybridAgent Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
SYSTEM_PROMPT = r"""You are a helpful assistant that solves the given question step by step with the help of a wikipedia search tool and a python interpreter tool. Given a question, you first think about the reasoning process and then provide the final answer, invoking the search tool for factual information and the python interpreter tool for calculations whenever needed.

Format:
- <think> ... </think>: your reasoning. Start every round with <think>; close it with </think> and then output exactly one of: a <search> call, a <python> call, or the final <answer>.
- <latent> ... </latent>: latent reasoning, allowed only inside <think> ... </think>. Put routine internal reasoning (planning, recalling, restating, routine double-checking) in latent mode. Outside <latent>, write only the few decisive steps - key facts, decisions, and conclusions - as plain text. Always start and end the think block with plain text: open with a brief plain-text step (e.g. what the question or the latest result tells you), and close with the plain-text decision or conclusion that leads to your next action.
- <search> query </search>: call the wikipedia search tool.
- <python> code </python>: call the python interpreter tool; use print() to show the output.
- <result> ... </result>: the tool output, inserted by the system after your </search> or </python>. Never write <result> yourself. After each result, start the next round with <think> - or, if the result directly settles the question, give the final <answer> immediately. If a result is empty, an error, or a tool-limit notice, do not repeat the same call - adjust your approach or give your best final answer.
- <answer> ... </answer>: the final response, with the exact final answer enclosed in \boxed{} in latex format.

Format example:
<think>
This is a key first step.<latent>This is the latent reasoning process.</latent>This is a key reasoning step.
</think><search>search query here</search><result>search result here</result><think>
This is a key first step.<latent>This is the latent reasoning process.</latent>This is the key decision step.
</think><python>python code here</python><result>python interpreter result here</result><think>
This is a key first step.<latent>This is the latent reasoning process.</latent>This is the key conclusion.
</think><answer>\boxed{answer here}</answer>"""  # noqa: E501


def _token_id(tokenizer, token: str) -> int:
    tok_id = tokenizer.convert_tokens_to_ids(token)
    unk_id = tokenizer.unk_token_id
    if tok_id is None or (unk_id is not None and tok_id == unk_id):
        raise ValueError(f"tokenizer has no id for {token!r}")
    return int(tok_id)


def collect_eos_ids(tokenizer, hf_config, generation_config) -> list[int]:
    """EOS ids exactly as the reference engine's ``_collect_eos_ids`` gathers them."""
    candidates = [
        tokenizer.eos_token_id,
        getattr(hf_config, "eos_token_id", None),
        getattr(getattr(hf_config, "text_config", None), "eos_token_id", None),
        getattr(generation_config, "eos_token_id", None),
    ]
    eos: set[int] = set()
    for cand in candidates:
        if cand is None:
            continue
        for tok in cand if isinstance(cand, (list, tuple)) else [cand]:
            if tok is not None:
                eos.add(int(tok))
    vocab = tokenizer.get_vocab()
    if "<|endoftext|>" in vocab:
        eos.add(int(vocab["<|endoftext|>"]))
    return sorted(eos)


def build_latent_reasoning_metadata(tokenizer, hf_config, generation_config) -> dict[str, Any]:
    """The ``language.latent_reasoning`` block of metadata.json."""
    return {
        "latent_open_token_id": _token_id(tokenizer, LATENT_OPEN),
        "latent_close_token_id": _token_id(tokenizer, LATENT_CLOSE),
        "think_open_token_id": _token_id(tokenizer, THINK_OPEN),
        "think_close_token_id": _token_id(tokenizer, THINK_CLOSE),
        "eos_token_ids": collect_eos_ids(tokenizer, hf_config, generation_config),
        **HYBRID_AGENT_RUNTIME_DEFAULTS,
        "system_prompt": SYSTEM_PROMPT,
        "decoder_inputs": DECODER_INPUTS,
    }


def latent_reasoning_language_metadata(hf_model_id: str, hf_config: Any) -> dict[str, Any]:
    """``ModelEntry.language_metadata`` hook: the ``latent_reasoning`` field of ``language``."""
    return {
        "latent_reasoning": build_latent_reasoning_metadata(
            AutoTokenizer.from_pretrained(hf_model_id),
            hf_config,
            GenerationConfig.from_pretrained(hf_model_id),
        )
    }
