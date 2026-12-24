"""A document that yields no usable text must not silently shrink the corpus."""

from __future__ import annotations

import io
import logging

import pytest

import ragi
from ragi.ingest import parsers

SCANNED = b"%PDF-1.4 no text layer"


def _build(path, **entry):
    return ragi.build_pipeline(
        {"chunker": "paragraph", "retriever": "keyword", "documents": [{"path": str(path), **entry}]}
    )


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "good.md").write_text("widgets")
    return tmp_path


class _Parser:
    result: str | Exception = ""

    def extract(self, name, data):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result, {"source_format": "pdf"}


@pytest.fixture
def pdf_parser(monkeypatch):
    """``pdf_parser(result)`` installs a PDF parser; ``pdf_parser(None)`` removes it."""
    entry = type("Entry", (), {"cls": _Parser})
    original = parsers.parser_registry.get

    def use(result):
        monkeypatch.setattr(_Parser, "result", result)
        found = None if result is None else entry
        monkeypatch.setattr(parsers.parser_registry, "get", lambda key: found if key == "pdf" else original(key))

    return use


@pytest.mark.parametrize(
    ("result", "message"),
    [("", "no text found in report.pdf"), (ValueError("corrupt"), "failed on 'report.pdf'"), (None, "No parser")],
    ids=["scanned", "parser fails", "parser missing"],
)
def test_an_unreadable_document_is_reported(folder, pdf_parser, caplog, result, message):
    pdf_parser(result)
    (folder / "report.pdf").write_bytes(SCANNED)
    assert [c.content for c in _build(folder)._chunks] == ["widgets"]  # and never the raw PDF bytes
    assert message in caplog.text
    with ragi.strict(), pytest.raises(ragi.FallbackError, match=message):
        _build(folder)


def test_a_real_pdf_without_text_is_reported(folder):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(100, 100)
    buffer = io.BytesIO()
    writer.write(buffer)
    (folder / "scan.pdf").write_bytes(buffer.getvalue())
    with ragi.strict(), pytest.raises(ragi.FallbackError, match="no text found in scan.pdf"):
        _build(folder)


def test_a_text_file_that_looks_binary_is_reported(folder):
    (folder / "utf16.txt").write_text("widgets", encoding="utf-16")
    with ragi.strict(), pytest.raises(ragi.FallbackError, match="no text found in utf16.txt"):
        _build(folder)


@pytest.mark.parametrize("content", [b"", b" \n"])
def test_an_empty_file_is_harmless(folder, caplog, content):
    for name in ("empty.md", "empty.pdf", "empty.html"):
        (folder / name).write_bytes(content)
    with caplog.at_level(logging.WARNING), ragi.strict():
        assert len(_build(folder)._chunks) == 1
    assert "empty" not in caplog.text


def test_an_image_in_a_scanned_folder_only_warns(folder, caplog):
    image = folder / "logo.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    with ragi.strict():
        assert len(_build(folder)._chunks) == 1
    assert "skipping logo.png: not a document type" in caplog.text
    with ragi.strict(), pytest.raises(ragi.FallbackError, match="logo.png"):
        _build(image)  # asked for by name
