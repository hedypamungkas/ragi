"""Unit tests for the embedding index cache."""

from __future__ import annotations

import asyncio
import json

from ragi.embeddings._batch import MAX_BATCH_CHARS, MAX_BATCH_TEXTS, iter_batches
from ragi.embeddings.cache import (
    _EMBEDDING_CACHE,
    _EmbeddingIndexCache,
    clear_embedding_cache,
    set_embedding_cache_path,
)
from ragi.types import Chunk


class _Embedder:
    """Counts requests; ``cache_key=None`` models a client that declares no identity."""

    def __init__(self, cache_key="model-a", dim=2, result="vector"):
        self.cache_key, self.dim, self.result = cache_key, dim, result
        self.batches: list[int] = []

    async def embed(self, text):
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts):
        self.batches.append(len(texts))
        return [None if self.result is None else [float(len(t))] * self.dim for t in texts]


_embed = _Embedder()
_embed_none = _Embedder(result=None)


def test_cache_builds_then_hits():
    clear_embedding_cache()
    chunks = [Chunk("c1", "d1", "hello"), Chunk("c2", "d2", "world")]
    emb, ok = asyncio.run(_EMBEDDING_CACHE.get_or_build(chunks, _embed))
    assert ok is True
    assert emb is not None and set(emb.keys()) == {"c1", "c2"}
    # Second call over the same signature is a cache hit.
    emb2, ok2 = asyncio.run(_EMBEDDING_CACHE.get_or_build(chunks, _embed))
    assert ok2 is True and emb2 is not None


def test_cache_ok_false_when_embed_returns_none():
    clear_embedding_cache()
    chunks = [Chunk("c1", "d1", "hello")]
    emb, ok = asyncio.run(_EMBEDDING_CACHE.get_or_build(chunks, _embed_none))
    assert ok is False  # miss NOT cached (retry-after-recovery works)


def test_clear_resets():
    clear_embedding_cache()
    chunks = [Chunk("c1", "d1", "hello")]
    asyncio.run(_EMBEDDING_CACHE.get_or_build(chunks, _embed))
    clear_embedding_cache()
    # index is empty after clear; a fresh build re-runs embed_fn
    emb, ok = asyncio.run(_EMBEDDING_CACHE.get_or_build(chunks, _embed))
    assert ok is True and emb is not None


class TestSignature:
    def test_signature_is_content_based_and_stable(self):
        chunks = [Chunk("c1", "d1", "hello"), Chunk("c2", "d2", "world")]
        cache = _EmbeddingIndexCache()
        a = cache._signature(chunks, _Embedder())
        b = cache._signature(chunks, _Embedder())  # another instance, same declared identity
        assert a == b and a.startswith("v2:")

    def test_signature_changes_with_content(self):
        a = _EmbeddingIndexCache()._signature([Chunk("c1", "d1", "hello")], _embed)
        b = _EmbeddingIndexCache()._signature([Chunk("c1", "d1", "goodbye")], _embed)
        assert a != b


class TestBatching:
    def test_corpus_is_embedded_in_bounded_batches(self):
        """Issue #15: one request per batch, not one per chunk."""
        embedder = _Embedder()
        chunks = [Chunk(f"c{i}", "d", f"text {i}") for i in range(MAX_BATCH_TEXTS * 2 + 5)]
        emb, ok = asyncio.run(_EmbeddingIndexCache().get_or_build(chunks, embedder))
        assert ok and len(emb) == len(chunks)
        assert embedder.batches == [MAX_BATCH_TEXTS, MAX_BATCH_TEXTS, 5]

    def test_batches_are_bounded_by_characters_and_keep_order(self):
        big = "x" * (MAX_BATCH_CHARS + 1)
        texts = ["a", big, "b", "c"]
        assert list(iter_batches(texts)) == [["a"], [big], ["b", "c"]]

    def test_mixed_dimensions_are_not_cached(self):
        class _Mixed(_Embedder):
            async def embed_batch(self, texts):
                return [[1.0] * (i + 1) for i in range(len(texts))]

        cache = _EmbeddingIndexCache()
        chunks = [Chunk("c1", "d", "a"), Chunk("c2", "d", "b")]
        assert asyncio.run(cache.get_or_build(chunks, _Mixed())) == (None, False)
        assert cache._index == {}


class TestDiskPersistence:
    def test_save_then_load_roundtrip(self, tmp_path):
        path = tmp_path / "emb.json"
        cache = _EmbeddingIndexCache(cache_path=str(path))
        chunks = [Chunk("c1", "d1", "hello")]
        asyncio.run(cache.get_or_build(chunks, _embed))
        assert path.exists()  # _save_disk wrote it

        # a fresh cache reading the same file hits without re-embedding
        cache2 = _EmbeddingIndexCache(cache_path=str(path))
        same_model = _Embedder()
        emb, ok = asyncio.run(cache2.get_or_build(chunks, same_model))
        assert ok is True and emb is not None
        assert same_model.batches == []  # served from disk, no re-embed

        # Issue #10: a different model must not be served the old model's vectors after a restart
        other = _Embedder(cache_key="model-b", dim=3)
        emb, _ = asyncio.run(_EmbeddingIndexCache(cache_path=str(path)).get_or_build(chunks, other))
        assert other.batches == [1] and len(emb["c1"]) == 3

    def test_entries_without_a_model_identity_are_ignored_and_dropped(self, tmp_path):
        path = tmp_path / "emb.json"
        path.write_text(json.dumps({"a" * 64: {"c1": [0.1]}}), encoding="utf-8")  # 1.0.x format
        cache = _EmbeddingIndexCache(cache_path=str(path))
        chunks = [Chunk("c1", "d1", "hello")]
        asyncio.run(cache.get_or_build(chunks, _Embedder(cache_key=None)))
        assert json.loads(path.read_text()) == {}  # an undeclared model is not persisted either

    def test_load_missing_file_is_noop(self, tmp_path):
        cache = _EmbeddingIndexCache(cache_path=str(tmp_path / "absent.json"))
        cache._load_disk()
        assert cache._index == {}

    def test_load_corrupt_json_starts_empty(self, tmp_path, caplog):
        path = tmp_path / "bad.json"
        path.write_text("{not valid json", encoding="utf-8")
        cache = _EmbeddingIndexCache(cache_path=str(path))
        with caplog.at_level("WARNING"):
            cache._load_disk()
        assert cache._index == {}
        assert any("load failed" in r.message.lower() for r in caplog.records)

    def test_load_non_dict_top_level_skipped(self, tmp_path):
        path = tmp_path / "list.json"
        path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
        cache = _EmbeddingIndexCache(cache_path=str(path))
        cache._load_disk()
        assert cache._index == {}

    def test_load_skips_non_dict_emb_map(self, tmp_path):
        path = tmp_path / "mixed.json"
        path.write_text(json.dumps({"v2:good_sig": {"cid": [0.1]}, "v2:bad_sig": "notdict"}), encoding="utf-8")
        cache = _EmbeddingIndexCache(cache_path=str(path))
        cache._load_disk()
        assert "v2:good_sig" in cache._index and "v2:bad_sig" not in cache._index

    def test_load_is_lazy_and_runs_once(self, tmp_path):
        path = tmp_path / "emb.json"
        path.write_text(json.dumps({"sig": {"cid": [0.1]}}), encoding="utf-8")
        cache = _EmbeddingIndexCache(cache_path=str(path))
        cache._load_disk()
        # mutate the file after first load; second call must NOT re-read
        path.write_text(json.dumps({"sig2": {"cid": [0.9]}}), encoding="utf-8")
        cache._load_disk()
        assert "sig2" not in cache._index

    def test_save_failure_is_swallowed(self, tmp_path, monkeypatch, caplog):
        path = tmp_path / "emb.json"
        cache = _EmbeddingIndexCache(cache_path=str(path))

        def boom(*a, **kw):
            raise OSError("disk full")

        monkeypatch.setattr("ragi.embeddings.cache.Path.mkdir", boom)
        with caplog.at_level("WARNING"):
            cache._save_disk()
        assert any("save failed" in r.message.lower() for r in caplog.records)

    def test_save_skipped_when_no_path(self):
        cache = _EmbeddingIndexCache(cache_path=None)
        cache._save_disk()  # no raise, no-op


class TestSetEmbeddingCachePath:
    def test_set_path_forces_reload_flag(self, tmp_path):
        set_embedding_cache_path(str(tmp_path / "x.json"))
        assert _EMBEDDING_CACHE._cache_path == str(tmp_path / "x.json")
        assert _EMBEDDING_CACHE._disk_loaded is False
        # reset to default to avoid leaking state into other tests
        set_embedding_cache_path(None)
        assert _EMBEDDING_CACHE._cache_path is None
