"""Cross-check the pure-Python IR metrics against ranx, whose results are tested against TREC Eval."""

from __future__ import annotations

import random

import pytest

from ragi.eval.metrics import compute_ranking_metric

ranx = pytest.importorskip("ranx")

K = 10
_RANX_NAMES = {"recall": "recall", "precision": "precision", "hit": "hit_rate", "mrr": "mrr", "ndcg": "ndcg"}


def _cases(n: int = 200):
    """Random rankings where each passage holds one unique token, so a needle is one document."""
    rng = random.Random(0)
    for i in range(n):
        docs = [f"d{j:03d}" for j in range(40)]
        rng.shuffle(docs)
        ranking = docs[: rng.randint(1, 25)]
        yield f"q{i}", ranking, rng.sample(docs, rng.randint(1, 15))


@pytest.mark.parametrize("metric", _RANX_NAMES)
def test_matches_ranx(metric):
    cases = list(_cases())
    qrels = ranx.Qrels({q: dict.fromkeys(gold, 1) for q, _, gold in cases})
    run = ranx.Run({q: {d: float(len(ranking) - i) for i, d in enumerate(ranking)} for q, ranking, _ in cases})
    ranx.evaluate(qrels, run, f"{_RANX_NAMES[metric]}@{K}")
    expected = run.scores[f"{_RANX_NAMES[metric]}@{K}"]
    for q, ranking, gold in cases:
        ours = compute_ranking_metric(metric, [f"passage {d}" for d in ranking], gold, K)
        assert ours == pytest.approx(expected[q]), (q, ranking, gold)
