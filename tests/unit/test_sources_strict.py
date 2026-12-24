"""Inside ``ragi.strict()`` a document that cannot be loaded raises, so an eval never runs on part of a corpus."""

from __future__ import annotations

import sys
import types

import pytest

import ragi
from ragi.ingest import sources

ragi.register_builtins()

S3 = {"source": "s3", "bucket": "b"}
CRAWL = {"source": "firecrawl", "url": "https://s", "api_key": "k"}


def _boom(*args, **kwargs):
    raise RuntimeError("boom")


def _s3(monkeypatch, contents, body=b"way-too-large"):
    client = types.SimpleNamespace(
        get_paginator=lambda name: types.SimpleNamespace(paginate=lambda **kw: iter([{"Contents": contents}])),
        get_object=lambda **kw: {"Body": types.SimpleNamespace(read=lambda n: body[:n])} if body else _boom(),
    )
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **kw: client))


def _http_error(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "fetch_http", _boom)
    return {"source": "http", "url": "https://h/f.txt"}


def _s3_unreachable(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=_boom))
    return S3


def _s3_empty(monkeypatch, tmp_path):
    _s3(monkeypatch, [])
    return S3


def _s3_bad_object(monkeypatch, tmp_path):
    _s3(monkeypatch, [{"Key": "a.txt", "Size": 3}], body=b"")
    return S3


def _s3_too_large(monkeypatch, tmp_path):
    _s3(monkeypatch, [{"Key": "a.txt", "Size": 10**9}])
    return S3


def _s3_no_bucket(monkeypatch, tmp_path):
    _s3(monkeypatch, [])
    return {"source": "s3"}


def _crawl_error(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_check_url_ssrf", lambda url: None)
    monkeypatch.setattr(sources, "_firecrawl_crawl", _boom)
    return CRAWL


def _crawl_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_check_url_ssrf", lambda url: None)
    monkeypatch.setattr(sources, "_firecrawl_crawl", lambda *a: [])
    return CRAWL


def _crawl_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    return {"source": "firecrawl", "url": "https://s"}


def _file_too_large(monkeypatch, tmp_path):
    (tmp_path / "big.txt").write_bytes(b"x" * (1024 * 1024 + 1))
    return {"path": str(tmp_path / "big.txt")}


def _file_unreadable(monkeypatch, tmp_path):
    (tmp_path / "a.txt").write_text("text")

    def _denied(self):
        raise PermissionError("denied")

    monkeypatch.setattr("pathlib.Path.read_bytes", _denied)
    return {"path": str(tmp_path)}


@pytest.mark.parametrize(
    "failure",
    [
        _http_error,
        _s3_unreachable,
        _s3_empty,
        _s3_bad_object,
        _s3_too_large,
        _s3_no_bucket,
        _crawl_error,
        _crawl_empty,
        _crawl_no_key,
        _file_too_large,
        _file_unreadable,
    ],
)
def test_a_document_that_cannot_be_loaded(failure, monkeypatch, tmp_path):
    config = {
        "chunker": "fixed",
        "retriever": "keyword",
        "max_document_size_mb": 1,
        "documents": [failure(monkeypatch, tmp_path)],
    }
    assert ragi.build_pipeline(config) is None  # serving: warn and carry on
    with ragi.strict(), pytest.raises(ragi.FallbackError):
        ragi.build_pipeline(config)
