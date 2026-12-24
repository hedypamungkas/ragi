"""ragi/vectorstore/_base -- what every backend shares: ``add``, ``sync`` and ``delete``.

A backend stores rows; this class decides which rows to write. Each row carries a mark: a hash of the
chunk's text, metadata and embedding model, so unchanged chunks are neither embedded nor written again,
and the corpus name given to ``sync``, so ``sync`` can tell its own rows from all others.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ragi.ingest.doc_ids import check_unique_ids
from ragi.types import Chunk

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_logger = logging.getLogger(__name__)

#: Metadata keys that hold the mark in persistent backends. Removed again on search.
HASH_KEY = "_ragi_hash"
CORPUS_KEY = "_ragi_corpus"


@dataclass(frozen=True)
class SyncResult:
    """What ``add`` or ``sync`` did, in number of chunks."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    outdated: int = 0  # add: the stored row differs and was kept
    failed: int = 0  # no embedding; a row stored earlier is kept, and sync deletes nothing
    unmarked: int = 0  # sync: rows left alone because sync did not write them


@dataclass(frozen=True)
class Mark:
    """What a stored row says about itself. Rows from ragi 1.1.0 and earlier, or other tools, say nothing."""

    hash: str | None = None
    corpus: str | None = None  # set only by sync

    def as_metadata(self) -> dict[str, str]:
        pairs = {HASH_KEY: self.hash, CORPUS_KEY: self.corpus}
        return {k: v for k, v in pairs.items() if v is not None}


@dataclass(frozen=True)
class StoredRow:
    mark: Mark
    content: str | None = None  # read only for rows without a hash


def without_mark(metadata: dict) -> dict:
    return {k: v for k, v in metadata.items() if k not in (HASH_KEY, CORPUS_KEY)}


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms > 1e-20 else 0.0


class BaseVectorStore(ABC):
    _embedder: EmbeddingClient | None
    _add_replaces = True

    @abstractmethod
    def _stored(self, ids: list[str] | None) -> dict[str, StoredRow]:
        """Rows with these IDs, or every row for ``None``."""

    @abstractmethod
    def _write(self, chunks: list[Chunk], marks: list[Mark]) -> None:
        """Insert the embedded chunks, replacing rows that have the same ID."""

    @abstractmethod
    def _delete(self, ids: list[str]) -> None:
        """Delete rows that are known to exist."""

    async def add(self, chunks: list[Chunk]) -> SyncResult:
        """Index chunks. No row is deleted; whether a changed one is replaced depends on the backend."""
        check_unique_ids(chunks)
        stored = self._stored([c.id for c in chunks]) if chunks else {}
        new: list[Chunk] = []
        changed: list[Chunk] = []
        for c in chunks:
            row = stored.get(c.id)
            if row is None:
                new.append(c)
            elif row.mark.hash != self._hash(c) and (
                self._add_replaces or row.mark.hash is not None or row.content != c.content
            ):  # a row without a hash may come from another embedding model, so it is replaced if allowed
                changed.append(c)
        pending = new + changed if self._add_replaces else new
        ready = await self._embed_and_write(pending, {i: row.mark.corpus for i, row in stored.items()})
        added = sum(c.id not in stored for c in ready)
        return SyncResult(
            added=added,
            updated=len(ready) - added,
            unchanged=len(chunks) - len(new) - len(changed),
            outdated=0 if self._add_replaces else len(changed),
            failed=len(pending) - len(ready),
        )

    async def sync(self, chunks: list[Chunk], *, corpus: str, replace_unmarked: bool = False) -> SyncResult:
        """Make the rows of ``corpus`` match these chunks: replace changed rows and DELETE removed ones.

        Only rows that an earlier ``sync`` wrote for the same corpus name are replaced or deleted. All
        others are kept and counted as ``unmarked``: rows from ``add``, from ragi 1.1.0 and earlier, or
        from another tool. ``replace_unmarked=True`` replaces and deletes those too. Rows of another
        corpus name are never touched.

        Nothing is deleted unless every chunk has been stored.
        """
        if not isinstance(corpus, str) or not corpus.strip():
            raise ValueError("sync() needs a corpus name, which marks the rows it may replace and delete later")
        if not chunks:
            raise ValueError("sync() with no chunks would delete every row; call delete() if that is intended")
        check_unique_ids(chunks)
        stored = self._stored(None)
        ids = {c.id for c in chunks}
        if foreign := [i for i, r in stored.items() if i in ids and r.mark.corpus not in (None, corpus)]:
            raise ValueError(
                f"{len(foreign)} chunk IDs, e.g. {foreign[0]!r}, are already used by another corpus in this "
                "store. Use a separate collection or table"
            )
        unmarked = {i for i, r in stored.items() if r.mark.corpus is None}
        pending = [
            c
            for c in chunks
            if c.id not in stored or (replace_unmarked if c.id in unmarked else stored[c.id].mark.hash != self._hash(c))
        ]
        ready = await self._embed_and_write(pending, {c.id: corpus for c in pending})
        failed = len(pending) - len(ready)
        gone = [i for i, r in stored.items() if i not in ids and r.mark.corpus == corpus]
        if replace_unmarked:
            gone += unmarked - ids
        if gone and failed:
            _logger.warning(
                "sync: %d chunks could not be embedded, so %d rows of removed documents were kept", failed, len(gone)
            )
            gone = []
        if gone:
            _logger.warning("sync: deleting %d rows that are not in corpus %r, e.g. %r", len(gone), corpus, gone[0])
            self._delete(gone)
        added = sum(c.id not in stored for c in ready)
        left = 0 if replace_unmarked else len(unmarked)
        return SyncResult(
            added=added,
            updated=len(ready) - added,
            unchanged=len(chunks) - len(pending) - (0 if replace_unmarked else len(unmarked & ids)),
            deleted=len(gone),
            failed=failed,
            unmarked=left,
        )

    async def delete(self, ids: list[str]) -> int:
        """Delete rows by chunk ID. Returns how many existed."""
        existing = list(self._stored(list(ids))) if ids else []
        if existing:
            self._delete(existing)
        return len(existing)

    def _hash(self, chunk: Chunk) -> str:
        parts = [getattr(self._embedder, "cache_key", None), chunk.doc_id, chunk.content, chunk.metadata]
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    async def _embed_and_write(self, chunks: list[Chunk], corpora: dict[str, str | None]) -> list[Chunk]:
        """Store the chunks that have an embedding, and return them. If embedding raises, nothing is written."""
        await self._embed(chunks)
        ready = [c for c in chunks if c.embedding is not None]
        if ready:
            self._write(ready, [Mark(self._hash(c), corpora.get(c.id)) for c in ready])
        return ready

    async def _embed(self, chunks: list[Chunk]) -> None:
        missing = [c for c in chunks if c.embedding is None]
        if missing and self._embedder is not None:
            vectors = await self._embedder.embed_batch([c.content for c in missing])
            for c, v in zip(missing, vectors, strict=True):
                c.embedding = v
