"""ragi/embeddings/cache -- process-level shared embedding index.

Lifted near-verbatim from ``koboi/rag/retriever.py`` (``_EmbeddingIndexCache``)
and decoupled: zero ``koboi.*`` imports; stdlib only (a ``TYPE_CHECKING`` import
of :class:`Chunk` annotates the signature helper).

Retrievers built from the same corpus and embedding model reuse one
embedding pass instead of each re-embedding every chunk. This makes semantic /
hybrid retrieval affordable for multi-session deployments: the corpus is embedded
once per process, not per retriever/session.

Only successful builds are cached; an unavailable embedding endpoint yields a miss
that is NOT stored, so a later retry once it recovers still works. Concurrency:
one :class:`asyncio.Lock` per signature dedupes concurrent first-builds.

Entries are keyed by corpus content **and** embedder identity. An embedder declares its identity
with a ``cache_key`` string (:class:`OpenAIEmbeddingClient` uses endpoint, model and dimensions).
One without a ``cache_key`` shares entries only within the same instance and is never written to
disk, because nothing says which model produced its vectors.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ragi.embeddings._batch import iter_batches

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient
    from ragi.types import Chunk

_logger = logging.getLogger(__name__)

# Only signatures with this prefix go to disk. Bump it when the signature changes: older entries
# (1.1.0 and earlier, which did not record the model) are then ignored and dropped on the next save.
_DISK_PREFIX = "v2:"


class _EmbeddingIndexCache:
    """Process-level shared embedding index, keyed by corpus + embedder (see module docstring)."""

    def __init__(self, cache_path: str | None = None) -> None:
        self._index: dict[str, dict[str, list[float]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        # Embedders identified by id(): held so a freed id cannot be reused by another embedder.
        self._instances: dict[int, EmbeddingClient] = {}
        # Opt-in on-disk persistence (JSON). None = in-memory only (default).
        self._cache_path: str | None = cache_path
        self._disk_loaded = False

    def _signature(self, chunks: list[Chunk], embedder: EmbeddingClient) -> str:
        declared = getattr(embedder, "cache_key", None)
        if declared:
            prefix, identity = _DISK_PREFIX, str(declared)
        else:
            self._instances[id(embedder)] = embedder
            prefix, identity = "instance:", str(id(embedder))
        h = hashlib.sha256()
        h.update(identity.encode())
        h.update(b"\0")
        for c in chunks:
            h.update(c.id.encode())
            h.update(b"\0")
            h.update(c.content.encode())
            h.update(b"\0")
        return prefix + h.hexdigest()

    def _load_disk(self) -> None:
        """Lazy-load the JSON on-disk cache into the in-memory index (once)."""
        if self._disk_loaded:
            return
        self._disk_loaded = True
        if not self._cache_path:
            return
        p = Path(self._cache_path)
        if not p.exists():
            return
        try:
            with p.open(encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for sig, emb_map in data.items():
                    if sig.startswith(_DISK_PREFIX) and isinstance(emb_map, dict) and sig not in self._index:
                        self._index[sig] = emb_map
        except (OSError, ValueError) as exc:  # corrupt/unreadable cache -> start empty
            _logger.warning("Embedding cache load failed (%s); starting empty", exc)

    def _save_disk(self) -> None:
        """Persist the in-memory index to JSON (atomic temp-replace)."""
        if not self._cache_path:
            return
        try:
            p = Path(self._cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump({k: v for k, v in self._index.items() if k.startswith(_DISK_PREFIX)}, f)
            tmp.replace(p)
        except OSError as exc:  # best-effort; never block retrieval on a save failure
            _logger.warning("Embedding cache save failed: %s", exc)

    async def get_or_build(
        self,
        chunks: list[Chunk],
        embedder: EmbeddingClient,
    ) -> tuple[dict[str, list[float]] | None, bool]:
        """Return ``(id -> embedding, ok)``. ``ok=False`` means unavailable.

        ``ok=False`` is returned when any chunk could not be embedded (endpoint unavailable)
        or the vectors differ in dimension; the miss is NOT cached so a later retry once the
        endpoint recovers still works. The corpus is embedded with ``embed_batch`` in bounded
        batches.
        """
        self._load_disk()
        sig = self._signature(chunks, embedder)
        cached = self._index.get(sig)
        if cached is not None:
            return cached, True
        # dict.setdefault is atomic in a single-threaded asyncio loop, so the
        # lock is created safely before any await.
        lock = self._locks.setdefault(sig, asyncio.Lock())
        async with lock:
            cached = self._index.get(sig)  # double-check after acquiring lock
            if cached is not None:
                return cached, True
            vectors: list[list[float]] = []
            for batch in iter_batches([c.content for c in chunks]):
                embedded = [v for v in await embedder.embed_batch(batch) if v is not None]
                if len(embedded) != len(batch):
                    return None, False  # endpoint unavailable; do not cache
                vectors.extend(embedded)
            if len({len(v) for v in vectors}) > 1:
                _logger.warning("Embedder returned vectors of different dimensions; not indexing")
                return None, False
            emb_map = {c.id: v for c, v in zip(chunks, vectors, strict=True)}
            self._index[sig] = emb_map
            self._save_disk()
            return emb_map, True

    def clear(self) -> None:
        self._index.clear()
        self._locks.clear()
        self._instances.clear()


#: Process-wide shared embedding index (see :class:`_EmbeddingIndexCache`).
_EMBEDDING_CACHE = _EmbeddingIndexCache()


def clear_embedding_cache() -> None:
    """Reset the shared in-memory embedding index (test isolation / forced rebuild)."""
    _EMBEDDING_CACHE.clear()


def set_embedding_cache_path(path: str | None) -> None:
    """Set the on-disk embedding cache path (opt-in) and force a reload.

    When set, successful corpus embeddings persist to JSON across process restarts
    so a redeploy does not re-embed the whole corpus. ``None`` = in-memory only
    (the default).
    """
    _EMBEDDING_CACHE._cache_path = path
    _EMBEDDING_CACHE._disk_loaded = False  # force reload on next get_or_build
