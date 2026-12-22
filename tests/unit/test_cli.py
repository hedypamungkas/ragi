"""Unit tests for the ``ragi`` CLI subcommands (offline, no key).

Exercises ingest / eval (Mode A, synthetic) / compare / export-tool-schema / serve(error) /
end_to_end(no-key) via ``main([...])``. Covers ``workbench/cli.py`` end-to-end.
"""

from __future__ import annotations

import json

import pytest

from ragi.workbench.cli import main

BM25 = "configs/bm25_baseline.yaml"
KEYWORD = "configs/keyword_baseline.yaml"


def test_ingest(capsys):
    rc = main(["ingest", BM25])
    out = capsys.readouterr().out
    assert rc == 0
    assert "chunkers:" in out and "retrievers:" in out
    assert "BM25Retriever" in out


def test_eval_mode_a_synthetic(capsys):
    rc = main(["eval", BM25, "--dataset", "synthetic", "--show-cases", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "EvalReport" in out and "retrieval_recall" in out


def test_eval_strict_exits_nonzero_when_rubric_fails(capsys):
    # synthetic n=5 < min_n=120 -> rubric FAILs -> --strict exits 1.
    rc = main(["eval", BM25, "--dataset", "synthetic", "--strict"])
    assert rc == 1


def test_compare(capsys):
    rc = main(["compare", KEYWORD, BM25, "--dataset", "synthetic", "--metric", "recall@10"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "A/B comparison" in out


@pytest.mark.parametrize("fmt", ["base", "mcp", "openai", "anthropic"])
def test_export_tool_schema_formats(capsys, fmt):
    rc = main(["export-tool-schema", "--format", fmt])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    if fmt == "openai":
        assert data["type"] == "function" and "parameters" in data["function"]
    elif fmt == "mcp":
        assert "inputSchema" in data
    elif fmt == "anthropic":
        assert "input_schema" in data
    else:
        assert data["name"] == "search"


def test_eval_end_to_end_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main(["eval", BM25, "--dataset", "synthetic", "--mode", "end_to_end"])


def test_serve_missing_config_returns_error(capsys):
    rc = main(["serve", "/nonexistent/config.yaml"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "ERROR" in err


def test_no_subcommand_errors(capsys):
    with pytest.raises(SystemExit):
        main([])


class TestCorpusSelection:
    """``--corpus`` > the dataset's ``corpus_dir`` > the config's ``documents``."""

    @pytest.fixture
    def files(self, tmp_path):
        for name, text in {"cfg": "unrelated words", "ds": "alpha needle", "flag": "alpha needle"}.items():
            (tmp_path / name).mkdir()
            (tmp_path / name / "doc.txt").write_text(text, encoding="utf-8")
        config = tmp_path / "c.yaml"
        config.write_text(f"retriever: bm25\ndocuments:\n  - path: {tmp_path / 'cfg'}\n", encoding="utf-8")

        def qrels(corpus_dir=None):
            path = tmp_path / "q.json"
            data = {"qrels": [{"query": "alpha", "gold_needles": ["needle"]}], "corpus_dir": corpus_dir}
            path.write_text(json.dumps(data), encoding="utf-8")
            return ["eval", str(config), "--dataset", "byo", "--qrels", str(path)]

        return tmp_path, qrels

    @staticmethod
    def _recall(capsys):
        line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("retrieval_recall"))
        return float(line.split()[1])

    def test_flag_overrides_everything(self, files, capsys):
        root, qrels = files
        assert main([*qrels(str(root / "cfg")), "--corpus", str(root / "flag")]) == 0
        assert self._recall(capsys) == 1.0

    def test_dataset_corpus_dir_overrides_config(self, files, capsys):
        root, qrels = files
        assert main(qrels(str(root / "ds"))) == 0
        assert self._recall(capsys) == 1.0

    def test_missing_dataset_corpus_dir_warns_and_uses_config(self, files, capsys):
        root, qrels = files
        assert main(qrels(str(root / "absent"))) == 0
        captured = capsys.readouterr()
        assert "not found; using the config's documents" in captured.err

    def test_config_documents_are_the_default(self, files, capsys):
        _, qrels = files
        assert main(qrels()) == 0
        assert self._recall(capsys) == 0.0

    def test_compare_uses_the_flag(self, files, capsys):
        root, qrels = files
        _, config, *rest = qrels()
        assert main(["compare", config, config, *rest, "--corpus", str(root / "flag")]) == 0
        assert "mean = 1.000" in capsys.readouterr().out

    def test_unusable_flag_is_rejected(self, files):
        root, qrels = files
        with pytest.raises(SystemExit, match="not a directory"):
            main([*qrels(), "--corpus", str(root / "absent")])
        with pytest.raises(SystemExit, match="needs a real dataset"):
            main(["eval", BM25, "--corpus", str(root / "flag")])


@pytest.mark.parametrize("dataset", ["msmarco", "tydi-id"])
def test_unbuilt_dataset_explains_how_to_build_it(dataset, tmp_path, capsys):
    assert main(["eval", BM25, "--dataset", dataset, "--qrels", str(tmp_path / "none.json")]) == 1
    assert "python scripts/build_" in capsys.readouterr().err


def test_synthetic_runs_leave_no_temp_dirs(monkeypatch, tmp_path):
    """Issue #17."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    assert main(["compare", KEYWORD, BM25]) == 0
    assert list(tmp_path.iterdir()) == []


def test_single_query_compare_reports_an_interval_containing_the_delta(tmp_path, capsys):
    """Issue #17: BM25 without stopwords finds the passage, an over-filtered stack does not."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("alpha needle", encoding="utf-8")
    qrels = tmp_path / "q.json"
    data = {"corpus_dir": str(tmp_path / "docs"), "qrels": [{"query": "alpha", "gold_needles": ["needle"]}]}
    qrels.write_text(json.dumps(data), encoding="utf-8")
    worse = tmp_path / "worse.yaml"
    worse.write_text("retriever: bm25\nstopwords: [alpha]\n", encoding="utf-8")
    assert main(["compare", BM25, str(worse), "--dataset", "byo", "--qrels", str(qrels)]) == 0
    out = capsys.readouterr().out
    assert "= -1.000  95% CI [-1.000, +1.000]" in out and "not significant" in out
