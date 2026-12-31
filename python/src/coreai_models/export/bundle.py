# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Create model bundles from exported .aimodel files."""

import fcntl
import json
import logging
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from coreai_models._constants import (
    METADATA_VERSION,
    METADATA_VERSION_BATCHED,
    METADATA_VERSION_NGRAM_HASH,
    NGRAM_HASH_METADATA_KEY,
)
from coreai_models.export.chat_template import make_chat_template_swift_safe
from coreai_models.hub import (
    SNAPSHOT_PATTERNS,
    BackendName,
    resolve_checkpoint_dir,
    resolve_local,
)

logger = logging.getLogger(__name__)


@contextmanager
def staged_bundle_dir(output_dir: Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Build a bundle atomically while rejecting overlapping exports."""
    with (
        _bundle_lock(Path(output_dir)),
        _staged_bundle_dir_locked(output_dir, overwrite=overwrite) as staged,
    ):
        yield staged


@contextmanager
def _bundle_lock(output_dir: Path) -> Iterator[None]:
    lock_path = output_dir.with_name(f".{output_dir.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(f"{output_dir} export already in progress") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


@contextmanager
def _staged_bundle_dir_locked(output_dir: Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Yield an empty sibling directory to build a bundle in; on success it replaces
    ``output_dir``.

    The bundle is built in ``.<name>.partial-*`` next to ``output_dir``. When the ``with`` body
    returns and the staged directory holds ``metadata.json``, an existing ``output_dir`` is moved
    aside to ``.<name>.old-*``, the staged directory is renamed to ``output_dir``, and the old one
    is removed. When the body raises, or writes no ``metadata.json``, the staged directory is
    removed and ``output_dir`` is left as it was.

    A process that is killed mid-export leaves these hidden directories behind, so each call first
    removes stale ``.<name>.partial-*`` directories and, when ``output_dir`` is missing and exactly
    one ``.<name>.old-*`` exists, moves it back to ``output_dir``.

    Raises:
        FileExistsError: if ``output_dir`` exists and ``overwrite`` is False.
        RuntimeError: if the body returns without writing ``metadata.json``, or if the staged
            bundle cannot be moved into place and the previous bundle cannot be restored (the
            message names where the previous bundle was left).
    """
    out = Path(output_dir)
    _recover_interrupted_bundle(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists (pass --overwrite)")
    token = uuid.uuid4().hex[:8]
    staged = out.with_name(f".{out.name}.partial-{token}")
    staged.mkdir(parents=True)
    try:
        yield staged
        if not (staged / "metadata.json").is_file():
            raise RuntimeError(f"the export wrote no metadata.json to {staged}")
        old = out.with_name(f".{out.name}.old-{token}") if out.exists() else None
        if old is not None:
            os.replace(out, old)
        try:
            os.replace(staged, out)
        except BaseException as err:
            if old is not None:
                try:
                    os.replace(old, out)
                except OSError as rollback_err:
                    raise RuntimeError(
                        f"could not move the new bundle to {out}, and could not restore the "
                        f"previous one ({rollback_err}); previous bundle left at {old}"
                    ) from err
                old = None
            raise
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def _recover_interrupted_bundle(out: Path) -> None:
    """Remove staged directories and restore a moved-aside bundle left by a killed export."""
    for stale in out.parent.glob(f".{out.name}.partial-*"):
        logger.warning("removing %s left by an interrupted export", stale)
        shutil.rmtree(stale, ignore_errors=True)
    aside = sorted(out.parent.glob(f".{out.name}.old-*"))
    if aside and not out.exists():
        if len(aside) == 1:
            logger.warning("restoring %s left by an interrupted export to %s", aside[0], out)
            os.replace(aside[0], out)
        else:
            logger.warning("previous bundles left by interrupted exports: %s", aside)


def bundle_llm_asset(
    bundle_path: Path,
    hf_model_id: str,
    hf_config: Any,
    compression: str,
    name: str,
    tokenizer_model_id: str | None = None,
    tokenizer_subfolder: str | None = None,
    drafter_name: str | None = None,
    speculative_config: dict[str, Any] | None = None,
    max_batch_size: int = 1,
    backend: BackendName = "huggingface",
    extra_language: dict[str, Any] | None = None,
) -> None:
    """Add tokenizer and metadata.json to an LLM bundle.

    Expects ``{name}.aimodel`` to already exist inside bundle_path.
    When *drafter_name* is set, ``{drafter_name}.aimodel`` must also exist;
    the metadata will list both assets under ``"main"`` and ``"drafter"``
    and include a ``"speculative"`` block.

    Args:
        tokenizer_model_id: HF model ID to download the tokenizer from.
            Defaults to *hf_model_id* when ``None``.  Useful for drafters
            whose checkpoint has no tokenizer (they share the target's).
        tokenizer_subfolder: Subfolder of the tokenizer repo to load the tokenizer from.
        drafter_name: Base name of the drafter ``.aimodel`` inside the bundle.
            When ``None``, no drafter is included.
        speculative_config: Runtime config for speculative decoding (e.g.
            ``{"num_draft_tokens": 5, "shared_embeddings": True}``).
            Written as the ``"speculative"`` key in metadata.json.
        max_batch_size: Upper bound on the request batch the graph serves;
            > 1 selects the 0.3 schema (adds the ``max_batch_size`` field).
        backend: Model download backend (see ``coreai_models.hub``).
        extra_language: Model-specific fields added to the ``"language"`` block
            (``ModelEntry.language_metadata``); may not replace a standard field.
    """
    tok_id = tokenizer_model_id or hf_model_id
    write_tokenizer(
        bundle_path / "tokenizer", tok_id, backend=backend, subfolder=tokenizer_subfolder
    )
    _write_metadata(
        bundle_path,
        hf_model_id,
        hf_config,
        compression,
        name,
        drafter_name=drafter_name,
        speculative_config=speculative_config,
        max_batch_size=max_batch_size,
        extra_language=extra_language,
    )


def write_tokenizer(
    dest: Path,
    hf_model_id: str,
    backend: BackendName = "huggingface",
    subfolder: str | None = None,
) -> None:
    if subfolder is None:
        logger.info(f"Saving tokenizer from {hf_model_id}...")
        source = resolve_local(hf_model_id, backend, SNAPSHOT_PATTERNS)
    else:
        # Load the subfolder by path: `from_pretrained(..., subfolder=)` also looks for a
        # config.json inside it, which a tokenizer-only folder does not have.
        logger.info(f"Saving tokenizer from {hf_model_id}/{subfolder}...")
        root = resolve_checkpoint_dir(hf_model_id, backend, allow_patterns=[f"{subfolder}/*"])
        source = str(Path(root) / subfolder)
    tokenizer = AutoTokenizer.from_pretrained(source)
    make_chat_template_swift_safe(tokenizer)
    tokenizer.save_pretrained(str(dest))


# Every field `_write_metadata` may put in `language`, whether or not this call writes it.
_STANDARD_LANGUAGE_KEYS = frozenset(
    {
        "tokenizer",
        "vocab_size",
        "max_context_length",
        "embedded_tokenizer",
        "function_map",
        "max_batch_size",
    }
)


def _llm_metadata_version(language: dict[str, Any], is_batched: bool) -> str:
    """The oldest schema version that has every field of this bundle's ``language``."""
    if NGRAM_HASH_METADATA_KEY in language:
        return METADATA_VERSION_NGRAM_HASH
    return METADATA_VERSION_BATCHED if is_batched else METADATA_VERSION


def _write_metadata(
    bundle_path: Path,
    hf_model_id: str,
    hf_config: Any,
    compression: str,
    name: str,
    drafter_name: str | None = None,
    speculative_config: dict[str, Any] | None = None,
    max_batch_size: int = 1,
    extra_language: dict[str, Any] | None = None,
) -> None:
    assets: dict[str, str] = {"main": f"{name}.aimodel"}
    if drafter_name is not None:
        assets["drafter"] = f"{drafter_name}.aimodel"

    is_batched = max_batch_size > 1
    language: dict[str, Any] = {
        "tokenizer": hf_model_id,
        "vocab_size": getattr(hf_config, "vocab_size", None),
        "max_context_length": getattr(hf_config, "max_position_embeddings", None),
        "embedded_tokenizer": True,
        "function_map": {"main": ["main"]},
    }
    if is_batched:
        language["max_batch_size"] = max_batch_size
    if extra_language:
        if clash := _STANDARD_LANGUAGE_KEYS & extra_language.keys():
            raise ValueError(f"extra_language would replace language fields {sorted(clash)}")
        language.update(extra_language)

    metadata: dict[str, Any] = {
        "metadata_version": _llm_metadata_version(language, is_batched),
        "kind": "llm",
        "name": name,
        "assets": assets,
        "language": language,
        "source": {
            "model_definition": "torch",
            "hf_model_id": hf_model_id,
        },
        "compression": compression if compression != "none" else None,
        "compilation": {
            "date": datetime.now().astimezone().isoformat(),
            "targets": [],
        },
    }
    if speculative_config is not None:
        metadata["speculative"] = speculative_config

    metadata_path = bundle_path / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Wrote metadata to {metadata_path}")
