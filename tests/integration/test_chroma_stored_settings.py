"""Real chromadb: no stored embedding setting is ever built through ragi. Needs [vectorstore-chroma].

The foreign setting is a marker class that only records that it was built.
"""

from __future__ import annotations

import contextlib
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

chromadb = pytest.importorskip("chromadb")
if tuple(int(n) for n in chromadb.__version__.split(".")[:3]) < (1, 0, 12):
    pytest.skip("before 1.0 nothing is stored; ragi refuses 1.0.0 to 1.0.11", allow_module_level=True)

from chromadb.api import collection_configuration  # noqa: E402
from chromadb.api.client import Client  # noqa: E402
from chromadb.utils import embedding_functions  # noqa: E402
from chromadb.utils.embedding_functions import register_embedding_function  # noqa: E402

from ragi.errors import LLMInvalidRequestError  # noqa: E402
from ragi.types import Chunk  # noqa: E402
from ragi.vectorstore.chroma import ChromaVectorStore, _require_own_settings  # noqa: E402

BUILT: list[str] = []


class MarkerEmbedding(chromadb.EmbeddingFunction):
    def __init__(self):
        BUILT.append("built")

    def __call__(self, input):
        BUILT.append("called")
        return [[0.0, 0.0, 1.0] for _ in input]

    @staticmethod
    def name():
        return "ragi_test_marker"

    @staticmethod
    def build_from_config(config):
        return MarkerEmbedding()

    def get_config(self):
        return {}


register_embedding_function(MarkerEmbedding)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [str(Path(sys.executable).parent / "chroma"), "run", "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(
        [*cmd, "--path", str(tmp_path_factory.mktemp("server"))], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        for _ in range(100):
            try:
                chromadb.HttpClient(host="127.0.0.1", port=port)
                break
            except Exception:  # noqa: BLE001 -- not listening yet
                time.sleep(0.2)
        else:
            pytest.fail("chroma server did not start")
        yield port
    finally:
        proc.terminate()
        proc.wait()


@pytest.fixture(params=["memory", "disk", "http"])
def store(request, tmp_path):
    """(path for ragi, a separate client on the same storage, a fresh collection name)."""
    name = f"ragi-{uuid.uuid4().hex[:8]}"
    if request.param == "memory":
        return None, chromadb.EphemeralClient(), name
    if request.param == "disk":
        return str(tmp_path), chromadb.PersistentClient(path=str(tmp_path)), name
    port = request.getfixturevalue("server")
    return f"http://127.0.0.1:{port}", chromadb.HttpClient(host="127.0.0.1", port=port), name


async def _round_trip(vs):
    before = vs.count
    await vs.add([Chunk(id="c1", doc_id="d1", content="text", metadata={"k": "v"}, embedding=[0.1, 0.2, 0.3])])
    results = await vs.search([0.1, 0.2, 0.3], top_k=1, filter={"k": "v"})
    assert [r.chunk.doc_id for r in results] == ["d1"]
    assert vs.count == before + 1


async def test_foreign_setting_is_refused_before_it_is_built(store):
    path, other, name = store
    other.create_collection(name, embedding_function=MarkerEmbedding())
    BUILT.clear()
    with pytest.raises(LLMInvalidRequestError, match="not created by ragi"):
        ChromaVectorStore(path=path, collection=name)
    assert BUILT == []


async def test_opening_a_collection_never_looks_up_its_embedding_function(store, monkeypatch):
    """Checked for Chroma's own call and for ragi's check on their own, so a change in either one shows."""
    path, other, name = store
    other.create_collection(name, embedding_function=MarkerEmbedding())

    class Recorder(dict):
        def __getitem__(self, key):
            BUILT.append(f"looked up {key}")
            return super().__getitem__(key)

        def get(self, key, default=None):
            BUILT.append(f"looked up {key}")
            return super().get(key, default)

    known = Recorder(embedding_functions.known_embedding_functions)
    monkeypatch.setattr(embedding_functions, "known_embedding_functions", known)
    monkeypatch.setattr(collection_configuration, "known_embedding_functions", known)
    BUILT.clear()
    collection = other.get_collection(name, embedding_function=None)
    assert BUILT == []
    with pytest.raises(LLMInvalidRequestError):
        _require_own_settings(collection, name)
    assert BUILT == []
    with contextlib.suppress(Exception):
        collection.add(ids=["x"], documents=["text"])  # Chroma builds it here, which proves that this test notices
    assert BUILT


@pytest.mark.parametrize("foreign", [False, True])
async def test_collection_created_by_another_process_while_opening(store, monkeypatch, foreign):
    path, other, name = store
    get_collection = Client.get_collection
    calls = []

    def missing_at_first(self, *args, **kwargs):
        calls.append(name)
        if len(calls) > 1:
            return get_collection(self, *args, **kwargs)
        other.create_collection(name, embedding_function=MarkerEmbedding() if foreign else None)
        BUILT.clear()
        raise ValueError("does not exist")

    monkeypatch.setattr(Client, "get_collection", missing_at_first)
    if foreign:
        with pytest.raises(LLMInvalidRequestError, match="not created by ragi"):
            ChromaVectorStore(path=path, collection=name)
    else:
        await _round_trip(ChromaVectorStore(path=path, collection=name))
    assert (len(calls), BUILT) == (2, [])


async def test_collection_from_ragi_1_0_1_keeps_working(store):
    path, other, name = store
    other.get_or_create_collection(name=name)  # exactly what ragi 1.0.1 calls
    await _round_trip(ChromaVectorStore(path=path, collection=name))


async def test_new_collection_stores_no_embedding_setting(store):
    path, other, name = store
    await _round_trip(ChromaVectorStore(path=path, collection=name))
    stored = other.get_collection(name, embedding_function=None).configuration_json
    assert stored.get("embedding_function") is None
    await _round_trip_again(path, name)


async def _round_trip_again(path, name):
    vs = ChromaVectorStore(path=path, collection=name)
    assert len(await vs.search([0.1, 0.2, 0.3], top_k=1)) == 1


async def test_setting_swapped_after_opening_is_not_built(store):
    """Chroma works from the settings read when the collection was opened, so there is no gap."""
    path, other, name = store
    vs = ChromaVectorStore(path=path, collection=name)
    other.delete_collection(name)
    other.create_collection(name, embedding_function=MarkerEmbedding())
    BUILT.clear()
    try:
        await _round_trip(vs)
    except Exception as exc:  # noqa: BLE001 -- the opened collection is gone: an error is fine
        assert "ragi_test_marker" not in str(exc)
    assert BUILT == []
