"""ragi/vectorstore/memory -- in-memory cosine VectorStore (pure stdlib).

The always-available backend (no extra). Holds an :class:`EmbeddingClient`; embeds chunks
lazily on ``add``. The cosine math mirrors :mod:`ragi.retrieval.retriever` (dot/norm
with a 1e-10 epsilon). For corpora beyond ~100k chunks use a real ANN backend
(faiss/chroma/pgvector) -- this one is O(n) per query, fine for eval-scale corpora.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ragi.ingest.filters import matches_filter
from ragi.types import Chunk, RetrievalResult, check_top_k
from ragi.vectorstore._base import BaseVectorStore, Mark, StoredRow, cosine

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_METHOD = "vectorstore:memory"


class InMemoryVectorStore(BaseVectorStore):
    """Pure-stdlib cosine VectorStore. Holds an embedder; embeds on ``add``."""

    def __init__(self, embedder: EmbeddingClient | None = None):
        self._embedder = embedder
        self._rows: dict[str, tuple[Chunk, Mark]] = {}

    def _stored(self, ids: list[str] | None) -> dict[str, StoredRow]:
        return {i: StoredRow(self._rows[i][1]) for i in (self._rows if ids is None else ids) if i in self._rows}

    def _write(self, chunks: list[Chunk], marks: list[Mark]) -> None:
        self._rows.update({c.id: (c, mark) for c, mark in zip(chunks, marks, strict=True)})

    def _delete(self, ids: list[str]) -> None:
        for i in ids:
            del self._rows[i]

    async def search(
        self,
        query,
        *,
        top_k: int = 5,
        filter: dict | None = None,
    ) -> list[RetrievalResult]:
        top_k = check_top_k(top_k)
        if isinstance(query, str):
            if self._embedder is None:
                return []
            query = await self._embedder.embed(query)
        if query is None:
            return []
        scored = [
            (cosine(query, chunk.embedding), chunk)
            for chunk, _ in self._rows.values()
            if chunk.embedding is not None and matches_filter(chunk.metadata, filter)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [RetrievalResult(chunk=c, score=s, retrieval_method=_METHOD) for s, c in scored[:top_k]]

    @property
    def count(self) -> int:
        return len(self._rows)
