"""Every retriever ragi ships accepts the same ``retrieve()`` call and rejects the same ``top_k``."""

from __future__ import annotations

import inspect

import pytest

from ragi.protocols import Retriever
from ragi.retrieval.rerank import CrossEncoderReranker, MockReranker
from ragi.retrieval.retriever import (
    BaseRetriever,
    BM25Retriever,
    HybridRetriever,
    KeywordRetriever,
    SemanticRetriever,
)
from ragi.retrieval.rewrite import RewritingRetriever
from ragi.retrieval.vectorstore_retriever import VectorStoreRetriever
from ragi.types import Chunk
from ragi.vectorstore.memory import InMemoryVectorStore

CLASSES = [
    KeywordRetriever,
    BM25Retriever,
    SemanticRetriever,
    HybridRetriever,
    CrossEncoderReranker,
    RewritingRetriever,
    VectorStoreRetriever,
]


class _Embedder:
    async def embed(self, text):
        return [1.0, 0.5]

    async def embed_batch(self, texts):
        return [[1.0, 0.5] for _ in texts]


def _build(cls):
    chunks = [Chunk(id=f"c{i}", doc_id="d", content=f"widget gear {i}") for i in range(20)]
    if cls is CrossEncoderReranker:
        return cls(KeywordRetriever(chunks), MockReranker())
    if cls is RewritingRetriever:
        return cls(KeywordRetriever(chunks))
    if cls is VectorStoreRetriever:
        return cls(chunks, embedder=_Embedder(), store=InMemoryVectorStore(_Embedder()))
    if cls in (SemanticRetriever, HybridRetriever):
        return cls(chunks, embedder=_Embedder())
    return cls(chunks)


@pytest.mark.parametrize("cls", CLASSES)
def test_signature_matches_the_base_class_and_the_protocol_default(cls):
    signature = inspect.signature(cls.retrieve)
    assert signature == inspect.signature(BaseRetriever.retrieve)
    assert signature.parameters["top_k"].default == inspect.signature(Retriever.retrieve).parameters["top_k"].default


@pytest.mark.parametrize("cls", CLASSES)
async def test_positional_keyword_and_default_top_k(cls):
    r = _build(cls)
    assert len(await r.retrieve("widget gear", 4)) == 4
    assert len(await r.retrieve("widget gear", top_k=4)) == 4
    assert len(await r.retrieve("widget gear")) == 5
    assert len(await r.retrieve("widget gear", top_k=10**9)) == 20


@pytest.mark.parametrize("top_k", [0, -1, -100])
@pytest.mark.parametrize("cls", CLASSES)
async def test_top_k_below_one_is_rejected(cls, top_k):
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        await _build(cls).retrieve("widget gear", top_k=top_k)


@pytest.mark.parametrize("cls", CLASSES)
async def test_top_k_must_be_an_integer(cls):
    with pytest.raises(TypeError):
        await _build(cls).retrieve("widget gear", top_k=2.5)


async def test_memory_store_rejects_negative_top_k():
    with pytest.raises(ValueError, match="top_k"):
        await InMemoryVectorStore().search([1.0], top_k=-1)
