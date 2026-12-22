"""Regression: Mode B must never turn "could not measure" into a passing 1.0."""

from __future__ import annotations

import pytest

from ragi.eval.datasets import synthetic_chunks
from ragi.eval.faithfulness import FaithfulnessScorer
from ragi.eval.generation_scorers import AbstentionScorer, AnswerCorrectnessScorer
from ragi.eval.mock_chat import MockChatClient
from ragi.eval.runner import EndToEndEvalRunner, StandaloneEvalRunner, format_report
from ragi.eval.types import GoldenDataset, GoldenQrel
from ragi.retrieval.retriever import BM25Retriever


class _DownChat:
    async def complete(self, messages):  # noqa: ARG002
        raise RuntimeError("503")


class _FlakyChat(MockChatClient):
    """Fails generation for the first ``n_fail`` answers, then behaves."""

    def __init__(self, n_fail: int, **kw):
        super().__init__(**kw)
        self._left = n_fail

    async def complete(self, messages):
        if "Answer the question" in messages[-1]["content"] and self._left > 0:
            self._left -= 1
            raise RuntimeError("503")
        return await super().complete(messages)


_GOOD = {
    "Answer the question": "The mitochondrion produces ATP.",
    "atomic factual claims": '["mitochondrion produces ATP"]',
    "decide for EACH": '["SUPPORTED"]',
    "strict grader": "CORRECTNESS: 1.0",
}


def _dataset(n: int = 120, **kw) -> GoldenDataset:
    qrel = {"query": "what produces ATP in the cell", "gold_needles": ["powerhouse of the cell"], **kw}
    return GoldenDataset(name="t", qrels=[GoldenQrel(**qrel) for _ in range(n)])


async def _run(chat, dataset):
    scorers = [FaithfulnessScorer(chat), AnswerCorrectnessScorer(chat), AbstentionScorer()]
    return await EndToEndEvalRunner(chat, scorers).run(BM25Retriever(chunks=synthetic_chunks()), dataset)


def _status(report):
    return {d.name: d.status for d in report.rubric.dimensions}


@pytest.mark.parametrize("expected_answer", [None, "ATP"])
async def test_llm_outage_fails_the_rubric(expected_answer):
    report = await _run(_DownChat(), _dataset(expected_answer=expected_answer))
    assert report.rubric.overall_pass is False
    assert _status(report)["faithfulness"] == "FAIL"
    faith = report.aggregate["faithfulness"]
    assert (faith.n, faith.n_error) == (0, 120)
    assert "120 error excluded" in format_report(report)


async def test_fenced_judge_reply_still_catches_a_hallucination():
    chat = MockChatClient(
        patterns={
            "Answer the question": "NASA invented the mitochondrion.",
            "atomic factual claims": '```json\n["NASA invented the mitochondrion"]\n```',
            "decide for EACH": '```json\n["UNSUPPORTED"]\n```',
        }
    )
    report = await _run(chat, _dataset())
    assert report.aggregate["faithfulness"].mean == 0.0
    assert report.rubric.overall_pass is False


async def test_dimensions_with_no_applicable_case_are_na():
    report = await _run(MockChatClient(patterns=_GOOD), _dataset())
    assert _status(report)["answer_correctness"] == "NA"  # no expected_answer
    assert _status(report)["abstention"] == "NA"  # every query is in scope
    assert report.aggregate["abstention"].n_na == 120
    assert report.rubric.overall_pass is True


@pytest.mark.parametrize(("n_fail", "passes"), [(12, True), (13, False)])
async def test_error_rate_limit(n_fail, passes):
    report = await _run(_FlakyChat(n_fail, patterns=_GOOD), _dataset(expected_answer="ATP"))
    faith = report.aggregate["faithfulness"]
    assert (faith.mean, faith.n, faith.n_error) == (1.0, 120 - n_fail, n_fail)
    assert _status(report)["abstention"] == "NA"  # a failed answer does not make it applicable
    assert report.rubric.overall_pass is passes


async def test_missing_gold_is_na_out_of_scope_and_error_in_scope():
    retriever = BM25Retriever(chunks=synthetic_chunks())
    oos = await StandaloneEvalRunner().run(retriever, _dataset(gold_needles=[], out_of_scope=True))
    assert oos.aggregate["retrieval_recall"].n_na == 120
    assert oos.rubric.overall_pass is False  # nothing measured is not a pass
    in_scope = await StandaloneEvalRunner().run(retriever, _dataset(gold_needles=[]))
    assert in_scope.aggregate["retrieval_recall"].n_error == 120
    assert in_scope.rubric.overall_pass is False
