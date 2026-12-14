# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Pins the ``language.latent_reasoning`` block against the Swift reader.

``swift/Tests/LanguageModelsTests/Resources/hybridagent_latent_reasoning.json`` is what
``build_latent_reasoning_metadata`` writes for the fake HybridAgent tokenizer below. The Swift
``LatentReasoningDecoderTests`` decode the same file into ``LatentReasoningConfig`` and check
its keys against ``CodingKeys``, so a key renamed on either side fails one of the two suites.
Regenerate the fixture from ``_block()`` after an intended change to the block.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from coreai_models.models.macos import hybridagent_latent_reasoning as latent_reasoning

_FIXTURE = (
    Path(__file__).resolve().parents[4]
    / "swift/Tests/LanguageModelsTests/Resources/hybridagent_latent_reasoning.json"
)

_VOCAB = {
    "<|endoftext|>": 151643,
    "<|im_end|>": 151645,
    "<think>": 151667,
    "</think>": 151668,
    "<latent>": 151669,
    "</latent>": 151670,
}


def _block() -> dict:
    tokenizer = SimpleNamespace(
        eos_token_id=151645,
        unk_token_id=None,
        convert_tokens_to_ids=_VOCAB.get,
        get_vocab=lambda: _VOCAB,
    )
    return latent_reasoning.build_latent_reasoning_metadata(
        tokenizer,
        SimpleNamespace(eos_token_id=151643),
        SimpleNamespace(eos_token_id=[151643, 151645]),
    )


def test_swift_fixture_matches_builder() -> None:
    assert json.loads(_FIXTURE.read_text()) == _block()
