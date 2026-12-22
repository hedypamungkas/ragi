"""Unit tests for the faithfulness scorer (claim-decomposition + single + fail-soft)."""

from __future__ import annotations

import asyncio

from ragi.eval.faithfulness import FaithfulnessScorer, normalize_verdict
from ragi.eval.mock_chat import MockChatClient
from ragi.eval.types import EvalCase

_CTX = {"rag_results": [{"content": "photosynthesis converts sunlight into chemical energy"}]}


def test_claim_decomp_coverage_half():
    chat = MockChatClient(
        patterns={
            "atomic factual claims": '["sunlight is used", "the moon is made of cheese"]',
            "decide for EACH": '["SUPPORTED", "UNSUPPORTED"]',
        }
    )
    score = asyncio.run(FaithfulnessScorer(chat).score(EvalCase(query="q"), "answer", _CTX))
    assert score.name == "faithfulness"
    assert score.value == 0.5


def test_claim_decomp_coverage_full():
    chat = MockChatClient(
        patterns={
            "atomic factual claims": '["a", "b"]',
            "decide for EACH": '["SUPPORTED", "SUPPORTED"]',
        }
    )
    score = asyncio.run(FaithfulnessScorer(chat).score(EvalCase(query="q"), "ans", _CTX))
    assert score.value == 1.0


def test_verdict_normalization_substring_trap():
    assert normalize_verdict("SUPPORTED") == "SUPPORTED"
    assert normalize_verdict("UNSUPPORTED") == "UNSUPPORTED"  # not caught by SUPPORTED substring
    assert normalize_verdict("CONTRADICTED") == "CONTRADICTED"
    assert normalize_verdict("garbage") == "UNSUPPORTED"  # strict default


def test_no_context_is_na():
    score = asyncio.run(FaithfulnessScorer(MockChatClient()).score(EvalCase(query="q"), "ans", {"rag_results": []}))
    assert (score.status, score.value) == ("na", None)


def test_single_call_mode_parses_score():
    chat = MockChatClient(default="FAITHFULNESS: 0.8\nreasoning...")
    score = asyncio.run(FaithfulnessScorer(chat, mode="single").score(EvalCase(query="q"), "ans", _CTX))
    assert score.value == 0.8


def test_fail_soft_on_judge_error():
    class BoomChat:
        async def complete(self, messages):  # noqa: ARG002
            raise RuntimeError("judge down")

    score = asyncio.run(FaithfulnessScorer(BoomChat()).score(EvalCase(query="q"), "ans", _CTX))
    assert (score.status, score.value) == ("error", None)
    assert "judge failed" in score.reason


def _score(chat, answer="ans", mode="claim_decomp"):
    return asyncio.run(FaithfulnessScorer(chat, mode=mode).score(EvalCase(query="q"), answer, _CTX))


def test_unparseable_decomposition_is_error_but_no_claims_is_na():
    assert _score(MockChatClient(default="Sure! Here are the claims:")).status == "error"
    assert _score(MockChatClient(default="[]")).status == "na"  # e.g. "I don't know"


def test_empty_answer_is_error():
    assert _score(MockChatClient(), answer="").status == "error"


def test_unparseable_batch_verdicts_fall_back_to_per_claim():
    chat = MockChatClient(
        patterns={"atomic factual claims": '["a"]', "decide for EACH": "all good", "exactly one": "SUPPORTED"}
    )
    assert _score(chat).value == 1.0


def test_single_mode_without_a_score_is_error():
    assert _score(MockChatClient(default="Looks fine"), mode="single").status == "error"
