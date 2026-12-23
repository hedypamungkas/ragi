"""ragi/retrieval/vectorstore_retriever -- Retriever over a pluggable VectorStore.

The scale path. Unlike :class:`SemanticRetriever` (in-memory cosine via the process embedding
cache), this delegates indexing + ANN search to a :class:`VectorStore` backend
(memory/faiss/chroma/pgvector). Built specially by ``build_pipeline`` (it needs a store
constructed from the ``vectorstore:`` config, so it is NOT registered via the standard
registry path) -- see ``registry.build_pipeline``'s ``vectorstore`` branch.

Indexes lazily on the first ``retrieve()`` (keeps ``build_pipeline`` sync); the store embeds
the corpus once via ``embed_batch``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ragi.fallback import fallback
from ragi.ingest.doc_ids import check_unique_ids
from ragi.retrieval.retriever import BaseRetriever
from ragi.types import Chunk, RetrievalResult, check_top_k
from ragi.vectorstore._base import SyncResult

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_logger = logging.getLogger(__name__)
_HOW_TO_SYNC = (
    "Use a new collection or table, or give the corpus a name with 'sync:' under 'vectorstore:' to replace "
    "changed rows and delete removed ones"
)


class VectorStoreRetriever(BaseRetriever):
    """Lazily index chunks into a VectorStore; embed the query per call."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: EmbeddingClient | None = None,
        store: Any = None,
        sync: str | None = None,
        replace_unmarked: bool = False,
    ):
        check_unique_ids(chunks)
        self._chunks = chunks
        self._embedder = embedder
        self._store = store
        self._sync = sync  # corpus name; None only adds
        self._replace_unmarked = replace_unmarked
        self._indexed = False

    async def _ensure_indexed(self) -> None:
        if not self._indexed:
            if self._store is None:
                raise ValueError(
                    "VectorStoreRetriever needs a store; build one via ragi.vectorstore.build_store(config, embedder)"
                )
            if self._embedder is None:
                fallback(_logger, "VectorStoreRetriever: no embedder provided -- every query returns no results")
            if self._sync:
                result = await self._store.sync(
                    self._chunks, corpus=self._sync, replace_unmarked=self._replace_unmarked
                )
            else:
                result = await self._store.add(self._chunks)
            if isinstance(result, SyncResult):
                failed, outdated, unmarked = result.failed, result.outdated, result.unmarked
            else:  # a custom store
                failed, outdated, unmarked = sum(c.embedding is None for c in self._chunks), 0, 0
            if self._embedder is not None and failed:
                fallback(
                    _logger,
                    "VectorStoreRetriever: %d of %d chunks could not be embedded and are not searchable",
                    failed,
                    len(self._chunks),
                )
            if outdated:
                fallback(
                    _logger,
                    "VectorStoreRetriever: %d rows hold an older version of their document, which searches return. "
                    + _HOW_TO_SYNC,
                    outdated,
                )
            extra = self._store.count - len(self._chunks)
            if unmarked:
                fallback(
                    _logger,
                    "VectorStoreRetriever: %d rows were not written by 'sync', so it left them as they are, and "
                    "searches can return them. If nothing else uses this collection or table, set "
                    "'replace_unmarked: true' under 'vectorstore:' once to replace or delete them",
                    unmarked,
                )
            elif extra > 0:
                fallback(
                    _logger,
                    "VectorStoreRetriever: the store holds %d rows that are not in the current documents, and "
                    "searches can return them. " + _HOW_TO_SYNC,
                    extra,
                )
            self._indexed = True

    async def retrieve(self, query: str, top_k: int = 5, metadata_filter: dict | None = None) -> list[RetrievalResult]:
        top_k = check_top_k(top_k)
        await self._ensure_indexed()
        if self._embedder is None:
            return []
        qv = await self._embedder.embed(query)
        if qv is None:
            fallback(_logger, "VectorStoreRetriever: query embedding returned None; returning no results")
            return []
        return await self._store.search(qv, top_k=top_k, filter=metadata_filter)
