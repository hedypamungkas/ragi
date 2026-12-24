"""One set of tests for every vector store, so the backends cannot drift apart.

Chroma and FAISS run when installed. pgvector needs ``RAGI_TEST_PGVECTOR_DSN``. CI provides all three.
"""

from __future__ import annotations

import importlib.util
import math
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

import ragi
from ragi.ingest.filters import matches_filter
from ragi.retrieval.vectorstore_retriever import VectorStoreRetriever
from ragi.types import Chunk
from ragi.vectorstore import SyncResult, build_store
from ragi.vectorstore._base import Mark

DSN = os.getenv("RAGI_TEST_PGVECTOR_DSN")
VECTORS = {"north": [0.0, 3.0], "northeast": [2.0, 2.0], "east": [5.0, 0.0], "south": [0.0, -1.0]}


class Embedder:
    """The first word of a text selects its vector. The vectors are deliberately not unit length."""

    def __init__(self, cache_key="model-a"):
        self.cache_key = cache_key
        self.embedded: list[str] = []

    async def embed(self, text):
        return VECTORS.get(text.split()[0])

    async def embed_batch(self, texts):
        self.embedded += texts
        return [await self.embed(t) for t in texts]


def _needs(module):
    return pytest.mark.skipif(importlib.util.find_spec(module) is None, reason=f"{module} is not installed")


PERSISTENT = [
    pytest.param("chroma", marks=_needs("chromadb")),
    pytest.param("pgvector", marks=pytest.mark.skipif(not DSN, reason="RAGI_TEST_PGVECTOR_DSN is not set")),
]
ALL = ["memory", pytest.param("faiss", marks=_needs("faiss")), *PERSISTENT]


@pytest.fixture
def make(tmp_path):
    """``make(backend, embedder)`` opens a store; calling it again reopens the same data."""
    table = f"ragi_test_{uuid.uuid4().hex}"
    stores = []

    def _make(backend, embedder=None):
        conf = {"backend": backend, "path": str(tmp_path / "db"), "collection": "docs", "dsn": DSN, "table": table}
        store = build_store(conf, embedder=embedder or Embedder())
        stores.append(store)
        return store

    yield _make
    connections = [s._conn for s in stores if hasattr(s, "_conn")]
    for conn in connections[1:]:
        conn.close()
    for conn in connections[:1]:
        conn.rollback()
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.commit()
        conn.close()


def chunk(cid, content, **metadata):
    return Chunk(cid, cid.split("_")[0], content, metadata=metadata)


async def texts(store, query="north", **kwargs):
    return [r.chunk.content for r in await store.search(VECTORS[query], **{"top_k": 10, **kwargs})]


@pytest.mark.parametrize("backend", ALL)
async def test_scores_are_cosine_similarity(make, backend):
    store = make(backend)
    await store.add([chunk(f"{name}_c0", name) for name in VECTORS])
    results = await store.search(VECTORS["north"], top_k=4)
    assert [r.chunk.content for r in results] == ["north", "northeast", "east", "south"]
    assert [r.score for r in results] == pytest.approx([1.0, math.sqrt(0.5), 0.0, -1.0], abs=1e-5)
    assert len(await store.search(VECTORS["north"], top_k=2)) == 2


@pytest.mark.parametrize("backend", ALL)
async def test_ids_and_metadata_survive(make, backend):
    store = make(backend)
    await store.add([Chunk("a/b_c0", "a/b", "north", metadata={"source": "b", "year": 2024, "draft": True})])
    [result] = await store.search(VECTORS["north"], top_k=1)
    assert (result.chunk.id, result.chunk.doc_id) == ("a/b_c0", "a/b")
    assert result.chunk.metadata == {"source": "b", "year": 2024, "draft": True}
    assert result.retrieval_method == f"vectorstore:{backend}"


YEARS = [
    chunk("y1_c0", "north 999", year=999, kind="memo", price=1.5),
    chunk("y2_c0", "north 2024", year=2024, kind="policy", price=2),
    chunk("y3_c0", "north 10000", year=10000, kind="policy", price=2.5),
    chunk("y4_c0", "north text", year="2024", kind="memo"),
    chunk("y5_c0", "north none", kind="memo"),
]


@pytest.mark.parametrize(
    "filt",
    [
        None,
        {},
        {"year": 2024},
        {"year": "2024"},
        {"year": {"$gte": 1000}},
        {"year": {"$lt": 2024}},
        {"year": {"$gte": 1000, "$lt": 5000}},
        {"kind": "policy", "year": {"$gte": 5000}},
        {"kind": {"$gte": "n"}},
        {"kind": {"$in": ["policy", "other"]}},
        {"year": {"$in": [999, "2024"]}},
        {"year": {"$in": []}},
        {"price": {"$gt": 1.5}},
        {"price": 2.0},
        {"price": {"$in": [2.0, 1.5]}},
        {"year": {"$regex": ".*"}},
        {"year": None},
        {"missing": 1},
    ],
    ids=str,
)
@pytest.mark.parametrize("backend", ALL)
async def test_filters_match_the_reference(make, backend, filt):
    store = make(backend)
    await store.add(YEARS)
    expected = {c.content for c in YEARS if matches_filter(c.metadata, filt)}
    assert set(await texts(store, filter=filt)) == expected


@pytest.mark.parametrize("backend", ALL)
async def test_a_filter_does_not_reduce_the_number_of_results(make, backend):
    """The best matches overall fail the filter; the ones that pass it must still be found."""
    store = make(backend)
    close = [chunk(f"n{i}_c0", f"north {i}", kind="other") for i in range(120)]
    await store.add([*close, *[chunk(f"s{i}_c0", f"south {i}", kind="wanted") for i in range(5)]])
    assert len(await texts(store, top_k=5, filter={"kind": "wanted"})) == 5
    assert len(await texts(store, top_k=100)) == 100


async def sync(store, *chunks, corpus="docs", **kwargs):
    return await store.sync(list(chunks), corpus=corpus, **kwargs)


def write_unmarked(store, *contents):
    """Rows as ragi 1.1.0 and earlier, or another tool, wrote them: without a mark."""
    chunks = [chunk(cid, content) for cid, content in contents]
    for c in chunks:
        c.embedding = VECTORS[c.content.split()[0]]
    store._write(chunks, [Mark()] * len(chunks))


@pytest.mark.parametrize("backend", ALL)
async def test_sync_replaces_edits_and_deletes_removed_chunks(make, backend, caplog):
    store = make(backend)
    await sync(store, chunk("a_c0", "north old"), chunk("a_c1", "east"), chunk("b_c0", "south"))
    result = await sync(store, chunk("a_c0", "north new"), chunk("b_c0", "south"), chunk("c_c0", "northeast"))
    assert sorted(await texts(store)) == ["north new", "northeast", "south"]
    assert result == SyncResult(added=1, updated=1, unchanged=1, deleted=1)
    assert "deleting 1 rows" in caplog.text


@pytest.mark.parametrize("backend", ALL)
async def test_sync_embeds_only_what_changed(make, backend):
    embedder = Embedder()
    store = make(backend, embedder)
    await sync(store, chunk("a_c0", "north"), chunk("b_c0", "south"))
    embedder.embedded.clear()
    await sync(store, chunk("a_c0", "north"), chunk("b_c0", "east"))
    assert embedder.embedded == ["east"]


@pytest.mark.parametrize("backend", ALL)
async def test_sync_notices_new_metadata(make, backend):
    store = make(backend)
    await sync(store, chunk("a_c0", "north", year=2023))
    assert (await sync(store, chunk("a_c0", "north", year=2024))).updated == 1
    assert await texts(store, filter={"year": 2024}) == ["north"]


@pytest.mark.parametrize("backend", ALL)
async def test_add_never_deletes(make, backend):
    store = make(backend)
    await sync(store, chunk("a_c0", "north"), chunk("b_c0", "south"))
    await store.add([chunk("c_c0", "east")])
    await store.add([])
    assert store.count == 3


@pytest.mark.parametrize("backend", ALL)
async def test_sync_leaves_rows_it_did_not_write(make, backend):
    store = make(backend)
    write_unmarked(store, ("a_c0", "north old"), ("user_row", "south"))
    await store.add([chunk("added_c0", "east")])
    result = await sync(store, chunk("a_c0", "north new"), chunk("b_c0", "northeast"))
    assert result == SyncResult(added=1, unmarked=3)
    assert sorted(await texts(store)) == ["east", "north old", "northeast", "south"]


@pytest.mark.parametrize("backend", ALL)
async def test_replace_unmarked_takes_over_the_store_once(make, backend, caplog):
    store = make(backend)
    write_unmarked(store, ("a_c0", "north old"), ("gone_c0", "south"))
    result = await sync(store, chunk("a_c0", "north new"), replace_unmarked=True)
    assert result == SyncResult(updated=1, deleted=1)
    assert "deleting 1 rows" in caplog.text
    assert await texts(store) == ["north new"]
    assert await sync(store, chunk("a_c0", "north new")) == SyncResult(unchanged=1)


@pytest.mark.parametrize("replace_unmarked", [False, True])
@pytest.mark.parametrize("backend", ALL)
async def test_sync_never_touches_another_corpus(make, backend, replace_unmarked):
    store = make(backend)
    await sync(store, chunk("a_c0", "north"), corpus="first")
    await sync(store, chunk("b_c0", "south"), corpus="second", replace_unmarked=replace_unmarked)
    assert await texts(store) == ["north", "south"]
    with pytest.raises(ValueError, match="another corpus"):
        await sync(store, chunk("a_c0", "east"), corpus="second", replace_unmarked=replace_unmarked)
    assert await texts(store) == ["north", "south"]


@pytest.mark.parametrize("backend", ALL)
async def test_an_added_edit_stays_part_of_its_corpus(make, backend):
    store = make(backend)
    await sync(store, chunk("a_c0", "north"), chunk("b_c0", "south"))
    await store.add([chunk("a_c0", "east")])
    result = await sync(store, chunk("b_c0", "south"))
    assert (result.deleted, result.unmarked) == (1, 0)


@pytest.mark.parametrize("backend", ALL)
async def test_sync_with_nothing_is_refused(make, backend):
    store = make(backend)
    await sync(store, chunk("a_c0", "north"))
    with pytest.raises(ValueError, match="delete"):
        await sync(store)
    with pytest.raises(ValueError, match="corpus name"):
        await sync(store, chunk("a_c0", "north"), corpus=" ")
    assert store.count == 1


class _Failing(Embedder):
    async def embed_batch(self, texts):
        raise RuntimeError("provider down")


@pytest.mark.parametrize("backend", ALL)
async def test_sync_changes_nothing_when_the_embedder_raises(make, backend):
    store = make(backend)
    await sync(store, chunk("old_c0", "north"), chunk("old_c1", "south"))
    store._embedder = _Failing()
    with pytest.raises(RuntimeError):
        await sync(store, chunk("new_c0", "north"), chunk("new_c1", "east"), replace_unmarked=True)
    assert await texts(store) == ["north", "south"]


@pytest.mark.parametrize("replace_unmarked", [False, True])
@pytest.mark.parametrize("backend", ALL)
async def test_sync_deletes_nothing_when_some_chunks_have_no_embedding(make, backend, replace_unmarked, caplog):
    store = make(backend)
    await sync(store, chunk("a_c0", "north old"), chunk("gone_c0", "south"))
    write_unmarked(store, ("other_c0", "east"))
    chunks = [chunk("a_c0", "unknown words"), chunk("b_c0", "northeast")]
    result = await sync(store, *chunks, replace_unmarked=replace_unmarked)
    assert (result.added, result.failed, result.deleted) == (1, 1, 0)
    assert sorted(await texts(store)) == ["east", "north old", "northeast", "south"]
    assert "were kept" in caplog.text


@pytest.mark.parametrize("backend", ALL)
async def test_sync_deletes_nothing_when_storing_fails(make, backend, monkeypatch):
    store = make(backend)
    await sync(store, chunk("old_c0", "north"))

    def fail(chunks, marks):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "_write", fail)
    with pytest.raises(RuntimeError):
        await sync(store, chunk("new_c0", "east"))
    assert await texts(store) == ["north"]


@pytest.mark.parametrize("backend", ALL)
async def test_delete(make, backend):
    store = make(backend)
    assert await store.delete(["a_c0"]) == 0
    await store.add([chunk("a_c0", "north"), chunk("b_c0", "south"), chunk("c_c0", "east")])
    assert await store.delete(["a_c0", "not there"]) == 1
    assert await store.delete([]) == 0
    assert (store.count, await texts(store)) == (2, ["east", "south"])


@pytest.mark.parametrize("backend", ALL)
async def test_adding_twice_does_not_duplicate(make, backend):
    store = make(backend)
    for _ in range(2):
        await store.add([chunk("a_c0", "north")])
    assert (store.count, await texts(store)) == (1, ["north"])


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_reopened_store_is_searchable_and_not_embedded_again(make, backend):
    await make(backend).add([chunk("a_c0", "north"), chunk("b_c0", "south")])
    embedder = Embedder()
    store = make(backend, embedder)
    assert (store.count, await texts(store)) == (2, ["north", "south"])
    result = await store.add([chunk("a_c0", "north"), chunk("b_c0", "south")])
    assert (result.unchanged, embedder.embedded) == (2, [])


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_another_embedding_model_makes_rows_outdated(make, backend):
    await sync(make(backend), chunk("a_c0", "north"))
    embedder = Embedder("model-b")
    assert (await sync(make(backend, embedder), chunk("a_c0", "north"))).updated == 1
    assert embedder.embedded == ["north"]


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_sync_embeds_rows_from_an_earlier_version_once(make, backend):
    """Those rows do not say which model they were embedded with, so equal text is not enough."""
    store = make(backend)
    if backend == "pgvector":
        store._create_table(2)
    write_unmarked(store, ("a_c0", "north"))
    embedder = Embedder()
    for _ in range(2):
        await sync(make(backend, embedder), chunk("a_c0", "north"), replace_unmarked=True)
    assert embedder.embedded == ["north"]


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_retriever_reports_leftovers_and_changes_nothing_by_itself(make, backend, caplog):
    await make(backend).add([chunk("a_c0", "north"), chunk("gone_c0", "south")])
    chunks = [chunk("a_c0", "north"), chunk("new_c0", "east")]
    retriever = VectorStoreRetriever(chunks, embedder=Embedder(), store=make(backend))
    assert "south" in [r.chunk.content for r in await retriever.retrieve("north")]
    assert "1 rows that are not in the current documents" in caplog.text
    with ragi.strict(), pytest.raises(ragi.FallbackError):
        await VectorStoreRetriever(chunks, embedder=Embedder(), store=make(backend)).retrieve("north")


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_retriever_with_sync_searches_only_the_current_documents(make, backend, caplog):
    write_unmarked(make(backend), ("a_c0", "north old"), ("gone_c0", "south"))

    def retriever(**kwargs):
        chunks = [chunk("a_c0", "north new")]
        return VectorStoreRetriever(chunks, embedder=Embedder(), store=make(backend), sync="docs", **kwargs)

    assert len(await retriever().retrieve("north")) == 2
    assert "2 rows were not written by 'sync'" in caplog.text
    with ragi.strict(), pytest.raises(ragi.FallbackError, match="replace_unmarked"):
        await retriever().retrieve("north")
    with ragi.strict():
        assert [r.chunk.content for r in await retriever(replace_unmarked=True).retrieve("north")] == ["north new"]
        assert [r.chunk.content for r in await retriever().retrieve("north")] == ["north new"]


@_needs("chromadb")
async def test_chroma_add_keeps_an_edited_row_and_the_retriever_reports_it(make, caplog):
    await make("chroma").add([chunk("a_c0", "north old")])
    retriever = VectorStoreRetriever([chunk("a_c0", "north new")], embedder=Embedder(), store=make("chroma"))
    assert [r.chunk.content for r in await retriever.retrieve("north")] == ["north old"]
    assert "1 rows hold an older version" in caplog.text


@_needs("chromadb")
async def test_chroma_collection_from_an_earlier_version(make, tmp_path):
    """Earlier versions created collections with Chroma's default distance and without content hashes."""
    import chromadb

    old = chromadb.PersistentClient(path=str(tmp_path / "db")).create_collection("docs")
    old.add(
        ids=["n", "ne", "e"],
        embeddings=[VECTORS["north"], VECTORS["northeast"], VECTORS["east"]],
        documents=["north", "northeast", "east"],
        metadatas=[{"doc_id": "n"}, {"doc_id": "ne"}, {"doc_id": "e"}],
    )
    embedder = Embedder()
    store = make("chroma", embedder)
    assert [r.score for r in await store.search(VECTORS["north"], top_k=3)] == pytest.approx(
        [1, math.sqrt(0.5), 0], abs=1e-5
    )
    assert (await store.add([chunk("n", "north")])).unchanged == 1
    assert embedder.embedded == []


async def test_a_failed_download_never_leads_to_deleted_rows(tmp_path):
    config = {
        "chunker": "paragraph",
        "retriever": "vectorstore",
        "vectorstore": {"backend": "memory", "sync": "docs"},
        "documents": [{"path": str(tmp_path / "missing.md")}],
    }
    with pytest.raises(ragi.FallbackError, match="does not exist"):
        ragi.build_pipeline(config, embedder=Embedder())


@pytest.mark.parametrize(("sync", "expected"), [("docs", "docs"), (False, None), (None, None)])
def test_sync_is_off_unless_the_config_names_the_corpus(tmp_path, sync, expected):
    (tmp_path / "a.md").write_text("north")
    store = {"backend": "memory"} if sync is None else {"backend": "memory", "sync": sync}
    config = {"chunker": "paragraph", "retriever": "vectorstore", "documents": [{"path": str(tmp_path)}]}
    retriever = ragi.build_pipeline({**config, "vectorstore": store}, embedder=Embedder())
    assert (retriever._sync, retriever._replace_unmarked) == (expected, False)
    with pytest.raises(ValueError, match="must be a name"):
        ragi.build_pipeline({**config, "vectorstore": {"backend": "memory", "sync": True}}, embedder=Embedder())


def test_sync_refuses_a_source_that_can_be_incomplete(monkeypatch):
    def fetch(*args):
        raise AssertionError("fetched")

    monkeypatch.setattr("ragi.ingest.sources.fetch_firecrawl_entry", fetch)
    config = {
        "chunker": "paragraph",
        "retriever": "vectorstore",
        "vectorstore": {"backend": "memory", "sync": "docs"},
        "documents": ["a.md", {"source": "Firecrawl", "url": "https://example.com"}],
    }
    with pytest.raises(ValueError, match="cannot be used with a firecrawl source"):
        ragi.build_pipeline(config, embedder=Embedder())


@pytest.mark.parametrize("backend", PERSISTENT[1:])
async def test_create_index_builds_one_index(make, backend):
    store = make(backend)
    await store.add([chunk("a_c0", "north")])
    store.create_index()
    make(backend).create_index()

    def indexes():
        sql = "SELECT count(*) FROM pg_indexes WHERE tablename = %s AND indexdef LIKE '%%hnsw%%'"
        return store._conn.execute(sql, (store._table,)).fetchone()[0]

    assert indexes() == 1
    store._conn.execute(f"DROP INDEX {store._table}_embedding_idx")
    assert indexes() == 0
    store.create_index()
    assert indexes() == 1


@pytest.mark.parametrize("backend", PERSISTENT[1:])
def test_several_workers_can_create_the_table_at_once(make, backend):
    stores = [make(backend) for _ in range(6)]
    start = threading.Barrier(len(stores))

    def create(store):
        start.wait()
        store._create_table(2)

    with ThreadPoolExecutor(len(stores)) as pool:
        list(pool.map(create, stores))


@pytest.mark.parametrize("backend", PERSISTENT)
async def test_sync_sees_rows_written_after_the_store_was_opened(make, backend):
    first, second = make(backend), make(backend)
    await sync(first, chunk("a_c0", "north"), corpus="first")
    with pytest.raises(ValueError, match="another corpus"):
        await sync(second, chunk("a_c0", "south"), corpus="second")
    assert await texts(first) == ["north"]
