"""Stored embedding settings that ragi did not create are refused before Chroma builds them."""

from __future__ import annotations

import types

import pytest

from ragi.errors import LLMInvalidRequestError
from ragi.vectorstore import chroma

FOREIGN = {"type": "known", "name": "other_tool", "config": {}}
DEFAULT = {"type": "known", "name": "default", "config": {}}


def _vector(ef):
    return {"float_list": {"vector_index": {"config": {"embedding_function": ef}}}}


def _open(monkeypatch, configuration=None, schema=None, exists=True):
    opened = {}

    class Collection:
        def __init__(self):
            self.configuration_json = configuration
            self._model = types.SimpleNamespace(serialized_schema=schema)

        def _builds(self):
            raise AssertionError("builds the stored embedding function")

        configuration = property(_builds)
        schema = property(_builds)

    def get_collection(**kwargs):
        opened["get"] = kwargs
        if not exists:
            raise ValueError("not found")
        return Collection()

    def create_collection(**kwargs):
        opened["create"] = kwargs
        return Collection()

    client = types.SimpleNamespace(
        get_collection=get_collection, create_collection=create_collection, get_max_batch_size=lambda: 100
    )
    monkeypatch.setattr(chroma, "chromadb", types.SimpleNamespace(EphemeralClient=lambda: client))
    monkeypatch.setattr(chroma, "_HAS_CHROMA", True)
    chroma.ChromaVectorStore()
    return opened


@pytest.mark.parametrize(
    "stored",
    [
        {"configuration": {"embedding_function": FOREIGN}},
        {"configuration": {"embedding_function": {"unexpected": "shape"}}},
        {"schema": {"defaults": _vector(FOREIGN)}},
        {"schema": {"keys": {"#embedding": _vector(FOREIGN)}}},
        {"configuration": {"embedding_function": DEFAULT}, "schema": {"keys": {"text": _vector(FOREIGN)}}},
    ],
)
@pytest.mark.parametrize("exists", [True, False])
def test_foreign_settings_are_refused(monkeypatch, stored, exists):
    with pytest.raises(LLMInvalidRequestError, match="not created by ragi"):
        _open(monkeypatch, **stored, exists=exists)


@pytest.mark.parametrize(
    "stored",
    [
        {},  # chromadb before 1.0 stores nothing
        {"configuration": {"embedding_function": None}},
        {"configuration": {"embedding_function": DEFAULT}, "schema": {"defaults": _vector(DEFAULT)}},  # ragi 1.0.1
        {"configuration": {"embedding_function": {"type": "legacy"}}},  # Chroma builds nothing for these
        {"schema": {"keys": {"embedding_function": {"string": {}}}}},  # a metadata field with that name
    ],
)
@pytest.mark.parametrize("exists", [True, False])
def test_own_and_empty_settings_are_accepted(monkeypatch, stored, exists):
    opened = _open(monkeypatch, **stored, exists=exists)
    assert set(opened) == ({"get"} if exists else {"get", "create"})
    assert all(kwargs["embedding_function"] is None for kwargs in opened.values())


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("0.6.3", True),
        ("1.0.0", False),
        ("1.0.9", False),
        ("1.0.11", False),
        ("1.0.12", True),
        ("1.0.21", True),
        ("1.5.9", True),
    ],
)
def test_versions_that_build_settings_on_open_are_refused(monkeypatch, version, supported):
    monkeypatch.setattr(chroma, "chromadb", types.SimpleNamespace(__version__=version))
    monkeypatch.setattr(chroma, "_HAS_CHROMA", True)
    if supported:
        chroma._require_chroma()
    else:
        with pytest.raises(LLMInvalidRequestError, match="not supported"):
            chroma._require_chroma()


def test_the_original_error_is_raised_when_opening_fails_for_good():
    def get_collection(**kwargs):
        raise ValueError("not found")

    def create_collection(**kwargs):
        raise RuntimeError("disk full")

    client = types.SimpleNamespace(get_collection=get_collection, create_collection=create_collection)
    with pytest.raises(RuntimeError, match="disk full"):
        chroma._open_or_create(client, "docs")
