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


def _open(monkeypatch, configuration=None, schema=None):
    opened = {}

    class Collection:
        def __init__(self):
            self.configuration_json = configuration
            self._model = types.SimpleNamespace(serialized_schema=schema)

        def _builds(self):
            raise AssertionError("builds the stored embedding function")

        configuration = property(_builds)
        schema = property(_builds)

    def get_or_create_collection(**kwargs):
        opened.update(kwargs)
        return Collection()

    client = types.SimpleNamespace(get_or_create_collection=get_or_create_collection)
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
def test_foreign_settings_are_refused(monkeypatch, stored):
    with pytest.raises(LLMInvalidRequestError, match="not created by ragi"):
        _open(monkeypatch, **stored)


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
def test_own_and_empty_settings_are_accepted(monkeypatch, stored):
    assert _open(monkeypatch, **stored)["embedding_function"] is None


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
