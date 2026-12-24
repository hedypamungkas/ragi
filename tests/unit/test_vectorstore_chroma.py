"""Unit tests for the Chroma client selection (fake ``chromadb``; no extra needed)."""

from __future__ import annotations

import base64
import types

import pytest

from ragi.errors import LLMInvalidRequestError
from ragi.vectorstore import chroma


@pytest.fixture
def clients(monkeypatch):
    """Replace ``chromadb`` and record which client was built, and with what."""
    built = []

    def make(kind):
        def factory(**kwargs):
            built.append((kind, kwargs))
            return types.SimpleNamespace(
                get_collection=lambda name, embedding_function: name, get_max_batch_size=lambda: 100
            )

        return factory

    fake = types.SimpleNamespace(**{k: make(k) for k in ("HttpClient", "PersistentClient", "EphemeralClient")})
    monkeypatch.setattr(chroma, "chromadb", fake)
    monkeypatch.setattr(chroma, "_HAS_CHROMA", True)
    return built


@pytest.mark.parametrize(
    ("url", "host", "port", "ssl"),
    [
        ("http://chroma.example:9000", "http://chroma.example:9000", 9000, False),
        ("https://chroma.example", "https://chroma.example:443", 443, True),
        ("http://chroma.example/", "http://chroma.example:80", 80, False),
        ("https://chroma.example:8443/team/a/", "https://chroma.example:8443/team/a", 8443, True),
        ("HTTP://chroma.example:9000", "http://chroma.example:9000", 9000, False),
        ("http://[2001:db8::1]:9000", "http://[2001:db8::1]:9000", 9000, False),
    ],
)
def test_configured_server_url_is_used(clients, url, host, port, ssl):
    chroma.ChromaVectorStore(path=url)
    assert clients == [("HttpClient", {"host": host, "port": port, "ssl": ssl, "headers": None})]


def test_url_credentials_become_basic_auth_and_leave_the_url(clients):
    chroma.ChromaVectorStore(path="https://user:p%40ss@chroma.example:8443")
    kwargs = clients[0][1]
    assert kwargs["host"] == "https://chroma.example:8443"
    assert kwargs["headers"] == {"Authorization": "Basic " + base64.b64encode(b"user:p@ss").decode()}


@pytest.mark.parametrize(
    "path",
    [
        "http://",
        "http://:9000",
        "http://chroma.example:notaport",
        "http://chroma.example:99999",
        "http://chroma.example?tenant=a",
        "http://chroma.example#a",
        "ftp://chroma.example",
        "chroma.example:8000",  # scheme forgotten: would otherwise become a local folder
    ],
)
def test_invalid_url_is_rejected(clients, path):
    with pytest.raises(LLMInvalidRequestError, match="Chroma server URL"):
        chroma.ChromaVectorStore(path=path)
    assert clients == []


def test_error_does_not_repeat_credentials(clients):
    with pytest.raises(LLMInvalidRequestError) as err:
        chroma.ChromaVectorStore(path="http://user:hunter2@chroma.example:notaport")
    assert "hunter2" not in str(err.value)
    assert err.value.__cause__ is None


def test_local_paths_are_unchanged(clients):
    chroma.ChromaVectorStore(path="data/chroma")
    chroma.ChromaVectorStore()
    assert clients == [("PersistentClient", {"path": "data/chroma"}), ("EphemeralClient", {})]
