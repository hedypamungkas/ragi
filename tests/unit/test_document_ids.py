"""Documents that share a file name keep separate IDs, index entries, filters and citations (#7)."""

from __future__ import annotations

import logging
import sys
import types

import pytest

import ragi
from ragi.ingest import sources
from ragi.ingest.doc_ids import assign_doc_ids
from ragi.retrieval.retriever import BM25Retriever, HybridRetriever, KeywordRetriever, SemanticRetriever
from ragi.retrieval.vectorstore_retriever import VectorStoreRetriever
from ragi.types import Chunk
from ragi.vectorstore.memory import InMemoryVectorStore

ragi.register_builtins()


class _Embedder:
    async def embed(self, text):
        return [1.0, float("Bluebird" in text)]

    async def embed_batch(self, texts):
        return [await self.embed(t) for t in texts]


def _corpus(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _build(*documents, retriever="keyword", **extra):
    config = {"chunker": "paragraph", "retriever": retriever, "documents": list(documents), **extra}
    return ragi.build_pipeline(config, embedder=_Embedder())


def _ids(retriever):
    return [c.doc_id for c in retriever._chunks]


@pytest.mark.parametrize("name", ["keyword", "bm25", "semantic", "hybrid", "vectorstore"])
async def test_same_file_name_in_two_folders(tmp_path, name):
    _corpus(tmp_path, {"team_a/notes.md": "Falcon launches in March.", "team_b/notes.md": "Bluebird closes in July."})
    results = await _build({"path": str(tmp_path)}, retriever=name).retrieve("Bluebird")
    assert (results[0].chunk.doc_id, results[0].chunk.content) == ("team_b/notes", "Bluebird closes in July.")
    if name in ("keyword", "bm25"):
        assert len(results) == 1  # the Falcon file does not match


async def test_filter_does_not_return_the_other_format(tmp_path):
    _corpus(tmp_path, {"public/notes.md": "PUBLIC widgets", "private/notes.html": "<body>PRIVATE widgets</body>"})
    results = await _build({"path": str(tmp_path)}).retrieve("widgets", metadata_filter={"source_format": "html"})
    assert [r.chunk.doc_id for r in results] == ["private/notes"]


def test_flat_files_keep_their_old_ids_and_metadata(tmp_path):
    _corpus(tmp_path, {"a.md": "one", "b.tar.txt": "two"})
    retriever = _build({"path": str(tmp_path)})
    assert [c.id for c in retriever._chunks] == ["a_c0", "b.tar_c0"]
    assert all("source_path" not in c.metadata for c in retriever._chunks)


def test_source_metadata_stays_the_file_name(tmp_path):
    """Filters on ``source`` written for earlier versions still match."""
    _corpus(tmp_path, {"team_a/notes.md": "one"})
    metadata = _build({"path": str(tmp_path)})._chunks[0].metadata
    assert (metadata["source"], metadata["source_path"]) == ("notes", "team_a/notes")


def test_ids_are_relative_to_the_folder_or_the_fixed_part_of_a_glob(tmp_path):
    _corpus(tmp_path, {"docs/x/one.md": "one"})
    assert _ids(_build({"path": str(tmp_path / "docs")})) == ["x/one"]
    assert _ids(_build(str(tmp_path / "docs" / "**" / "*.md"))) == ["x/one"]
    assert _ids(_build(str(tmp_path / "docs" / "x" / "one.md"))) == ["one"]


def test_same_name_with_two_extensions(tmp_path, caplog):
    _corpus(tmp_path, {"notes.md": "one", "notes.txt": "two", "other.md": "three"})
    with caplog.at_level(logging.WARNING):
        assert _ids(_build({"path": str(tmp_path)})) == ["notes.md", "notes.txt", "other"]
    assert "share the ID 'notes'" in caplog.text


def test_same_name_from_two_entries(tmp_path):
    _corpus(tmp_path, {"team_a/notes.md": "one", "team_b/notes.md": "two"})
    entries = [str(tmp_path / "team_a"), str(tmp_path / "team_b")]
    ids = _ids(_build(*entries))
    assert len(set(ids)) == 2
    assert all(i.startswith("notes.md-") for i in ids)
    assert _ids(_build(*reversed(entries))) == ids[::-1]  # the ID does not depend on the order


def test_a_file_listed_twice_is_loaded_once(tmp_path):
    _corpus(tmp_path, {"sub/a.md": "one"})
    assert _ids(_build(str(tmp_path), str(tmp_path / "sub" / "a.md"))) == ["sub/a"]


def test_http_documents_with_the_same_name(monkeypatch):
    monkeypatch.setattr(sources, "fetch_http", lambda url, **kw: url.encode())
    urls = ["https://h/a/index.html?token=hidden", "https://h/b/index.html"]
    ids = _ids(_build(*[{"source": "http", "url": u, "format": "text"} for u in urls]))
    assert len(set(ids)) == 2
    assert not any("hidden" in i for i in ids)


def test_s3_ids_are_relative_to_the_prefix(monkeypatch, tmp_path):
    keys = ["docs/a/notes.txt", "docs/b/notes.txt"]
    client = types.SimpleNamespace(
        get_paginator=lambda name: types.SimpleNamespace(
            paginate=lambda **kw: iter([{"Contents": [{"Key": k} for k in keys]}])
        ),
        get_object=lambda Bucket, Key: {"Body": types.SimpleNamespace(read=lambda n: Key.encode())},  # noqa: N803
    )
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **kw: client))
    entry = {"source": "s3", "bucket": "b", "key": "docs/"}
    for _ in range(2):  # fetched, then from the document cache
        assert _ids(_build(entry, document_cache_path=str(tmp_path))) == ["a/notes", "b/notes"]


def test_crawled_pages_with_the_same_name(monkeypatch):
    pages = [{"markdown": u, "metadata": {"sourceURL": u}} for u in ("https://s/a/", "https://s/b/", "https://s/c/faq")]
    monkeypatch.setattr(sources, "_check_url_ssrf", lambda url: None)
    monkeypatch.setattr(sources, "_firecrawl_crawl", lambda *a: pages)
    ids = _ids(_build({"source": "firecrawl", "url": "https://s", "api_key": "k"}))
    assert len(set(ids)) == 3
    assert ids[2] == "faq"


def test_crawled_pages_without_a_url_are_all_kept(monkeypatch):
    monkeypatch.setattr(sources, "_check_url_ssrf", lambda url: None)
    monkeypatch.setattr(sources, "_firecrawl_crawl", lambda *a: [{"markdown": "one"}, {"markdown": "two"}])
    assert len(set(_ids(_build({"source": "firecrawl", "url": "https://s", "api_key": "k"})))) == 2


def test_an_added_extension_that_is_already_taken():
    ids = assign_doc_ids([("notes.md", "1"), ("notes.html", "2"), ("notes.md.txt", "3")])
    assert len(set(ids)) == 3


@pytest.mark.parametrize(
    "cls", [KeywordRetriever, BM25Retriever, SemanticRetriever, HybridRetriever, VectorStoreRetriever]
)
def test_repeated_chunk_ids_are_an_error(cls):
    with pytest.raises(ValueError, match="'x'"):
        cls([Chunk("x", "d1", "one"), Chunk("x", "d2", "two")])


async def test_rows_from_an_earlier_index_are_reported(caplog):
    store = InMemoryVectorStore(_Embedder())
    await store.add([Chunk("notes_c0", "notes", "old")])
    chunks = [Chunk("team_a/notes_c0", "team_a/notes", "new")]
    with caplog.at_level(logging.WARNING):
        await VectorStoreRetriever(chunks, embedder=_Embedder(), store=store).retrieve("q")
    assert "1 rows that are not in the current documents" in caplog.text
    with ragi.strict(), pytest.raises(ragi.FallbackError):
        await VectorStoreRetriever(chunks, embedder=_Embedder(), store=store).retrieve("q")


async def test_a_chunk_without_an_embedding_is_not_reported_as_an_old_row(caplog):
    class _Partial(_Embedder):
        async def embed_batch(self, texts):
            return [None if t == "bad" else [1.0, 0.0] for t in texts]

    chunks = [Chunk("a", "a", "good"), Chunk("b", "b", "bad")]
    with caplog.at_level(logging.WARNING):
        await VectorStoreRetriever(chunks, embedder=_Partial(), store=InMemoryVectorStore(_Partial())).retrieve("q")
    assert "could not be embedded" in caplog.text
    assert "not in the current documents" not in caplog.text


async def test_citations_tell_the_files_apart(tmp_path):
    from ragi.adapters._dispatch import dispatch_search_async

    _corpus(tmp_path, {"team_a/notes.md": "widgets one", "team_b/notes.md": "widgets two"})
    text = await dispatch_search_async(_build({"path": str(tmp_path)}), "widgets")
    assert "[Source: team_a/notes]" in text
    assert "[Source: team_b/notes]" in text


async def test_a_gold_doc_with_the_old_id_is_reported(tmp_path, caplog):
    from ragi.eval.runner import StandaloneEvalRunner
    from ragi.eval.types import GoldenDataset, GoldenQrel

    _corpus(tmp_path, {"team_a/notes.md": "widgets"})
    dataset = GoldenDataset(name="d", qrels=[GoldenQrel(query="widgets", gold_doc="notes", gold_needles=["widgets"])])
    with caplog.at_level(logging.WARNING):
        await StandaloneEvalRunner().run(_build({"path": str(tmp_path)}), dataset)
    assert "'notes' is now 'team_a/notes'" in caplog.text


async def test_eval_scores_a_citation_that_differs_from_the_file_name(tmp_path):
    from ragi.eval.mock_chat import MockChatClient
    from ragi.eval.runner import EndToEndEvalRunner
    from ragi.eval.scorers import CitationScorer
    from ragi.eval.types import GoldenDataset, GoldenQrel

    _corpus(tmp_path, {"team_a/notes.md": "widgets"})
    dataset = GoldenDataset(name="d", qrels=[GoldenQrel(query="widgets", gold_needles=["widgets"])])
    for source, expected in {"team_a/notes": 1.0, "notes": 0.0}.items():
        runner = EndToEndEvalRunner(MockChatClient(default=f"Widgets [Source: {source}]."), [CitationScorer()])
        report = await runner.run(_build({"path": str(tmp_path)}), dataset)
        assert report.aggregate["citation_precision"].mean == expected


def test_a_document_listed_twice_does_not_change_the_corpus_hash(tmp_path):
    entry = {"path": str(_corpus(tmp_path, {"team_a/notes.md": "widgets"}))}
    once, twice = _build(entry), _build(entry, entry)
    assert once.pipeline_info.corpus_hash == twice.pipeline_info.corpus_hash
