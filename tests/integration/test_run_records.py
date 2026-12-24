"""``ragi eval --output`` / ``--baseline``: what a record contains and when the gate fails."""

from __future__ import annotations

import json

import pytest

import ragi
from ragi.eval.record import compare_to_baseline
from ragi.provenance import REDACTED, redact
from ragi.workbench.cli import main

N = 30


@pytest.fixture
def project(tmp_path):
    """A corpus where every query matches one passage; returns a runner for ``ragi eval``."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(N):
        (docs / f"d{i}.txt").write_text(f"topic{i} fact{i}", encoding="utf-8")
    qrels = [{"query": f"private topic{i}", "gold_needles": [f"fact{i}"]} for i in range(N)]
    (tmp_path / "q.json").write_text(json.dumps({"corpus_dir": str(docs), "qrels": qrels}), encoding="utf-8")

    def run(config: str, *extra: str) -> int:
        path = tmp_path / "c.yaml"
        path.write_text(config, encoding="utf-8")
        return main(["eval", str(path), "--dataset", "byo", "--qrels", str(tmp_path / "q.json"), *extra])

    run.root = tmp_path
    return run


def _record(project, config="retriever: bm25\n", name="r.json"):
    out = project.root / name
    assert project(config, "--output", str(out)) == 0
    return json.loads(out.read_text())


def _drop(n: int) -> str:
    """A config that cannot match the first ``n`` queries."""
    return f"retriever: bm25\nstopwords: {json.dumps([f'topic{i}' for i in range(n)])}\n"


def test_record_contents(project):
    record = _record(project)
    assert record["config"]["retriever"] == "bm25"
    assert record["config"]["k1"] == 1.5  # a default the config file does not mention
    assert record["metrics"]["retrieval_recall"]["mean"] == 1.0
    assert record["settings"]["k"] == 10
    assert "python" in record["versions"]
    assert len({c["id"] for c in record["cases"]}) == N
    assert "private topic" not in json.dumps(record)  # queries are hashed


def test_config_hash_covers_config_corpus_and_queries(project):
    base = _record(project)["config_hash"]
    assert _record(project)["config_hash"] == base  # reproducible
    assert _record(project, "retriever: bm25\nk1: 1.5\n")["config_hash"] == base  # explicit default
    assert _record(project, "retriever: bm25\nk1: 0.1\n")["config_hash"] != base
    (project.root / "docs" / "extra.txt").write_text("new passage", encoding="utf-8")
    assert _record(project)["config_hash"] != base


def test_corpus_hash_ignores_chunking_but_config_hash_does_not(project):
    a, b = _record(project), _record(project, "retriever: bm25\nchunker: sentence\n")
    assert a["corpus"] == b["corpus"] and a["config_hash"] != b["config_hash"]


def test_secrets_never_reach_the_record(project):
    config = """
retriever: bm25
rerank: {provider: local, api_key: s3cret-a}
vectorstore: {backend: pgvector, dsn: "postgres://user:s3cret-b@host/db"}
embedder: {base_url: "https://user:s3cret-c@gw.example/v1?sig=s3cret-d", api_key_env: GATEWAY_KEY}
documents:
  - {source: http, url: "https://host/doc?token=s3cret-e", headers: {Authorization: s3cret-f}}
"""
    ragi.register_builtins()
    import yaml

    text = json.dumps(redact(yaml.safe_load(config)))
    assert "s3cret" not in text and REDACTED in text
    assert "https://gw.example/v1" in text and "GATEWAY_KEY" in text
    assert redact({"max_tokenizer": 3, "k1": 1.5}) == {"max_tokenizer": 3, "k1": 1.5}


def test_file_locations_never_reach_the_record(project):
    root = str(project.root)
    config = f"""
retriever: bm25
documents: [{{path: "{root}/docs"}}]
document_cache_path: "{root}/cache"
vectorstore: {{backend: chroma, path: "{root}/chroma"}}
"""
    record = _record(project, config)
    assert root not in json.dumps(record)
    assert "documents" not in record["config"] and "document_cache_path" not in record["config"]
    assert record["config"]["vectorstore"]["path"] == "chroma"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"path": "../someone/store"}, {"path": "store"}),
        ({"path": "https://chroma.example:8000/db"}, {"path": "https://chroma.example:8000/db"}),
        ({"model": "/home/someone/models/bge"}, {"model": "bge"}),
        ({"model": "~/models/bge"}, {"model": "bge"}),
        ({"model": "C:\\Users\\someone\\bge"}, {"model": "bge"}),
        ({"model": "file:///home/someone/bge"}, {"model": "bge"}),
        ({"model": "BAAI/bge-reranker-v2-m3"}, {"model": "BAAI/bge-reranker-v2-m3"}),
    ],
)
def test_paths_are_reduced_to_names(value, expected):
    assert redact(value) == expected


def test_config_hash_is_the_same_in_another_folder(project, tmp_path_factory):
    def config(folder):
        return f"retriever: bm25\nvectorstore: {{backend: chroma, path: {folder}/chroma}}\n"

    a = _record(project, config(tmp_path_factory.mktemp("a")))
    b = _record(project, config(tmp_path_factory.mktemp("b")))
    assert a["config_hash"] == b["config_hash"]


def test_baseline_gate(project, capsys):
    base = str(project.root / "base.json")
    assert project("retriever: bm25\n", "--output", base) == 0
    assert project("retriever: bm25\nk1: 1.2\n", "--baseline", base) == 0  # a different, equally good stack
    assert project(_drop(1), "--baseline", base) == 0  # 1 of 30 is not significant
    assert project(_drop(1), "--baseline", base, "--max-drop", "0.01") == 1
    capsys.readouterr()
    out = project.root / "now.json"
    assert project(_drop(15), "--baseline", base, "--output", str(out)) == 1
    assert "REGRESSED: significant drop" in capsys.readouterr().out
    assert out.exists()  # the failing run is still recorded


@pytest.mark.parametrize("change", ["dataset", "corpus", "settings"])
def test_baseline_of_something_else_is_an_error(project, change, capsys):
    base = str(project.root / "base.json")
    assert project("retriever: bm25\n", "--output", base) == 0
    extra = []
    if change == "corpus":
        (project.root / "docs" / "d0.txt").write_text("topic0 fact0 edited", encoding="utf-8")
    elif change == "dataset":
        extra = ["-n", "10"]
    else:
        extra = ["-k", "5"]
    assert project("retriever: bm25\n", "--baseline", base, *extra) == 1
    assert f"the {change} differs" in capsys.readouterr().err


def test_unreadable_baseline_fails_before_the_run(project, capsys):
    bad = project.root / "bad.json"
    for content in ("not json", "[]", '{"schema": 99}'):
        bad.write_text(content, encoding="utf-8")
        assert project("retriever: bm25\n", "--baseline", str(bad)) == 1
        captured = capsys.readouterr()
        assert "is not a run record" in captured.err and "EvalReport" not in captured.out


def test_cases_that_stop_being_scored_are_a_regression(project):
    base = _record(project)
    now = json.loads(json.dumps(base))
    for case in now["cases"][:4]:
        case["scores"]["retrieval_recall"] = "error"
    result = {d.metric: d for d in compare_to_baseline(now, base)}["retrieval_recall"]
    assert result.regressed and "4 of 30 baseline cases could not be scored" in result.reason


def test_max_drop_needs_a_baseline(project):
    with pytest.raises(SystemExit, match="needs --baseline"):
        project("retriever: bm25\n", "--max-drop", "0.1")
