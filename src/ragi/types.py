"""ragi/types -- core data types for the RAG pipeline."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    doc_id: str
    content: str
    metadata: dict = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class Document:
    id: str
    title: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    retrieval_method: str  # "keyword" | "bm25" | "semantic" | "hybrid" | "rerank:<provider>(<base>)"


def check_top_k(top_k: int) -> int:
    """Return ``top_k`` as an int, or raise.

    A negative value would slice from the end and return almost the whole corpus.
    """
    k = operator.index(top_k)  # TypeError for floats and strings
    if k < 1:
        raise ValueError(f"top_k must be at least 1, got {k}")
    return k


def citation(chunk: Chunk) -> str:
    """The name to cite a chunk by: its source, or the longer path when only that is unique."""
    return chunk.metadata.get("source_path") or chunk.metadata.get("source", chunk.doc_id)
