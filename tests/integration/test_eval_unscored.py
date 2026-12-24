"""``ragi eval --mode end_to_end`` must not pass when the judge or the answer model never worked."""

from __future__ import annotations

import json

import pytest

import ragi
from ragi.chat.openai import OpenAIChatClient
from ragi.errors import EvalError, LLMInvalidRequestError
from ragi.eval.compare import compare, format_comparison
from ragi.eval.record import compare_to_baseline, format_baseline
from ragi.eval.types import GoldenDataset, GoldenQrel
from ragi.workbench.cli import main

N = 20


def _reply(messages):
    text = messages[0]["content"]
    if "atomic factual claims" in text:
        return '["a claim"]'
    if "for EACH" in text:
        return '["SUPPORTED"]'
    return "CORRECTNESS: 1.0" if "strict grader" in text else "An answer."


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run(fails, *options)`` evaluates N queries; ``fails(text)`` says which chat calls fail."""
    (tmp_path / "docs").mkdir()
    for i in range(N):
        (tmp_path / "docs" / f"d{i}.txt").write_text(f"topic{i} fact{i}")
    qrels = [{"query": f"topic{i}", "gold_needles": [f"fact{i}"], "expected_answer": f"fact{i}"} for i in range(N)]
    (tmp_path / "q.json").write_text(json.dumps({"corpus_dir": str(tmp_path / "docs"), "qrels": qrels}))
    (tmp_path / "c.yaml").write_text("retriever: bm25\n")
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def _run(fails, *options):
        async def complete(self, messages):
            if fails(messages[0]["content"]):
                raise LLMInvalidRequestError("404: The model `typo` does not exist")
            return _reply(messages)

        monkeypatch.setattr(OpenAIChatClient, "complete", complete)
        files = ["eval", str(tmp_path / "c.yaml"), "--dataset", "byo", "--qrels", str(tmp_path / "q.json")]
        return main([*files, "--mode", "end_to_end", "--output", str(tmp_path / "out.json"), *options])

    _run.record = lambda: json.loads((tmp_path / "out.json").read_text())
    _run.root = tmp_path
    return _run


def _one_query(text):
    return "Question: topic3\n" in text


@pytest.mark.parametrize("fails", [lambda t: True, lambda t: "atomic factual claims" in t], ids=["model", "judge"])
def test_a_metric_without_any_score_fails_the_run(run, capsys, fails):
    assert run(fails) == 1
    err = capsys.readouterr().err
    assert "no score for faithfulness" in err and "The model `typo` does not exist" in err
    assert run.record()["metrics"]["faithfulness"]["n_error"] == N  # the report is still written
    assert run(fails, "--allow-fallback") == 0


def test_a_metric_that_does_not_apply_does_not_fail_the_run(run):
    assert run(lambda t: False) == 0
    assert run.record()["metrics"]["abstention"] | {"mean": 0} == {
        **{"mean": 0, "ci_low": 0, "ci_high": 0, "n": 0},
        **{"n_na": N, "n_error": 0},
    }


def test_a_partly_scored_metric_is_counted(run, capsys):
    assert run(_one_query) == 0
    assert "1 error excluded" in capsys.readouterr().out
    metrics = run.record()["metrics"]
    assert {(metrics[m]["n"], metrics[m]["n_error"]) for m in ("faithfulness", "answer_correctness")} == {(N - 1, 1)}


def test_baseline_says_what_it_could_not_compare(run, capsys):
    assert run(lambda t: False) == 0
    base = str(run.root / "base.json")
    (run.root / "out.json").rename(base)
    capsys.readouterr()

    assert run(_one_query, "--baseline", base) == 0
    out = capsys.readouterr().out
    assert out.count(f"ok (1 of {N} baseline cases could not be scored)") == 2
    assert "not compared: the baseline has no score" in out  # abstention applies to no query

    assert run(lambda t: True, "--baseline", base) == 1
    assert f"REGRESSED: {N} of {N} baseline cases could not be scored" in capsys.readouterr().out


def test_a_baseline_without_scores_is_not_a_pass_in_silence(run):
    assert run(lambda t: True) == 1
    base = run.record()
    assert run(lambda t: False) == 0
    text = format_baseline(compare_to_baseline(run.record(), base))
    assert text.count("not compared: the baseline has no score") == 3


async def test_compare_leaves_out_queries_without_a_gold_passage():
    class Retriever:
        async def retrieve(self, query, *, top_k=5, metadata_filter=None):
            return []

    gold, none = GoldenQrel("a", gold_needles=["x"]), GoldenQrel("b", out_of_scope=True)
    report = await compare(Retriever(), Retriever(), GoldenDataset("d", [gold, none]))
    assert (report.n, report.n_na) == (1, 1)
    assert "1 without a gold passage left out" in format_comparison(report)
    with pytest.raises(EvalError, match="no query has a gold passage"):
        await compare(Retriever(), Retriever(), GoldenDataset("d", [none]))


@pytest.mark.parametrize(
    ("options", "model", "sent"),
    [
        ((), "gpt-6-luna", {"temperature": 0.0, "reasoning_effort": "none"}),
        (("--chat-model", "m"), "m", {"temperature": 0.0}),
        (
            ("--chat-model", "m", "--chat-temperature", "omit", "--chat-reasoning-effort", "low"),
            "m",
            {"reasoning_effort": "low"},
        ),
    ],
)
def test_the_record_names_the_model_and_its_options(run, options, model, sent):
    assert run(lambda t: False, *options) == 0
    settings = run.record()["settings"]
    assert (settings["chat_model"], settings["chat_options"]) == (model, sent)


def test_the_recorded_config_shows_the_default_chat_model(tmp_path):
    (tmp_path / "a.md").write_text("text")
    config = {"retriever": "bm25", "documents": [{"path": str(tmp_path)}]}
    for chat, expected in (({}, ("gpt-6-luna", "none")), ({"model": "m"}, ("m", None))):
        recorded = ragi.build_pipeline({**config, "chat": chat}).pipeline_info.config["chat"]
        assert (recorded["model"], recorded["reasoning_effort"]) == expected
