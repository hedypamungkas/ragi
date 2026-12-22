"""ragi/eval/scorers -- BaseScorer ABC + thin RAG scorer implementations.

Thin scorer adapters that bind the pure metric/citation/CI functions to the per-case
``BaseScorer.score(case, output, context)`` contract. Reads retrieved chunks from
``context['rag_results']`` (each item may be a dict with ``content`` or an object
exposing ``.content``); reads gold needles directly from ``case.gold_needles``.
"""

from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod

from ragi.eval.ci import bootstrap_ci
from ragi.eval.citation import citation_precision, has_citations
from ragi.eval.metrics import _needles, compute_ranking_metric
from ragi.eval.types import EvalCase, EvalScore


class BaseScorer(ABC):
    """Abstract scorer: produces an EvalScore for one (case, output, context)."""

    name: str = "base"

    @abstractmethod
    async def score(self, case: EvalCase, output: str, context: dict) -> EvalScore:
        """Evaluate one case: a score in [0, 1], or ``EvalScore.na`` / ``EvalScore.error``."""


_FENCE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.DOTALL)


def parse_json_reply(text: str) -> object | None:
    """Parse a model's JSON reply, tolerating a Markdown code fence. ``None`` = unparseable."""
    fenced = _FENCE.search(text or "")
    try:
        return json.loads(fenced.group(1) if fenced else text)
    except (TypeError, ValueError):
        return None


def parse_judge_score(label: str, text: str) -> float | None:
    """Read ``<label>: <0..1>`` (or a bare number) from a judge reply; ``None`` if absent/invalid.

    Strict on purpose: ``8/10``, ``80%`` or an unrelated number in prose must not be clamped
    into a perfect 1.0.
    """
    number = r"([0-9]*\.?[0-9]+)(?!\s*[/%]|\.?[0-9])"
    m = re.search(rf"{label}[^\w.\-]*{number}", text or "", re.IGNORECASE) or re.fullmatch(number, (text or "").strip())
    if m is None:
        return None
    value = float(m.group(1))
    return value if 0.0 <= value <= 1.0 else None


def _extract_content(chunk) -> str:
    """Read chunk content from a dict or an object with a ``.content`` attribute."""
    if isinstance(chunk, dict):
        return str(chunk.get("content", ""))
    return str(getattr(chunk, "content", ""))


class RetrievalMetricScorer(BaseScorer):
    """Score one IR ranking metric over ``context['rag_results']``.

    Reads retrieved chunks (rank order) from ``context['rag_results']`` and gold
    needles directly from ``case.gold_needles``. Returns the metric value in [0, 1].
    """

    name = "retrieval_metric"

    def __init__(self, metric: str = "recall", k: int = 10):
        self.metric = metric
        self.k = k

    async def score(self, case: EvalCase, output: str, context: dict) -> EvalScore:
        score_name = f"retrieval_{self.metric}"
        rag = context.get("rag_results") or []
        retrieved = [_extract_content(c) for c in rag]
        gold = case.gold_needles
        if not gold:
            return EvalScore(score_name, 0.0, "no gold_needles on case")
        if not retrieved:
            return EvalScore(score_name, 0.0, f"no rag_results in context ({len(rag)} chunks)")
        value = compute_ranking_metric(self.metric, retrieved, gold, self.k)
        reason = (
            f"{self.metric}@{self.k}={value:.3f} over {len(retrieved)} chunks, {len(_needles(gold))} gold needle(s)"
        )
        return EvalScore(score_name, round(value, 3), reason)


class CitationScorer(BaseScorer):
    """Citation precision over ``context['rag_results']`` (ALCE-style marker resolution)."""

    name = "citation_precision"

    def __init__(self, k: int = 10):
        self.k = k

    async def score(self, case: EvalCase, output: str, context: dict) -> EvalScore:
        rag = context.get("rag_results") or []
        if not has_citations(output):
            return EvalScore.na("citation_precision", "answer has no citation markers")
        value = citation_precision(output, rag, self.k)
        reason = f"citation_precision={value:.3f} over {len(rag)} retrieved chunk(s) (k={self.k})"
        return EvalScore("citation_precision", round(value, 3), reason)


class BootstrapCIScorer(BaseScorer):
    """Aggregate an inner scorer's per-case scores into a bootstrap CI lower bound.

    Two equivalent feeds:
    - ``score(case, output, context)``: reads ``context['samples']`` (a list of
      per-query metric values, e.g. produced by running ``inner`` over a batch) and
      returns the CI lower bound. If no samples are present but ``inner`` is set,
      evaluates ``inner`` on this single case and yields the honest N=1 full-width
      CI (cannot pass a CI-lower-bound gate on one sample -- grow N).
    - ``aggregate(items)``: the intended batch entry point -- runs ``inner.score``
      on each ``(case, output, context)`` and bootstraps the collected values.

    ``inner`` is optional so the scorer can wrap a pre-computed samples list without
    forcing an inner scorer to be constructed.
    """

    name = "bootstrap_ci"

    def __init__(
        self,
        inner: BaseScorer | None = None,
        n_boot: int = 1000,
        ci: float = 0.95,
        seed: int = 42,
    ):
        self.inner = inner
        self.n_boot = n_boot
        self.ci = ci
        self.seed = seed

    async def score(self, case: EvalCase, output: str, context: dict) -> EvalScore:
        samples: list[float] = []
        raw = context.get("samples")
        if isinstance(raw, list):
            samples = [float(x) for x in raw]
        if not samples and self.inner is not None:
            inner_score = await self.inner.score(case, output, context)
            if inner_score.value is None:
                return EvalScore("bootstrap_ci", None, inner_score.reason, inner_score.status)
            samples = [inner_score.value]
        if not samples:
            return EvalScore("bootstrap_ci", 0.0, "no samples in context and no inner scorer")

        return self._summarize(samples)

    async def aggregate(self, items: list[tuple[EvalCase, str, dict]]) -> EvalScore:
        """Run ``inner`` over each item and bootstrap the per-case values into one score."""
        if self.inner is None:
            return EvalScore("bootstrap_ci", 0.0, "no inner scorer configured")
        scores = await asyncio.gather(*(self.inner.score(c, o, ctx) for (c, o, ctx) in items))
        values = [s.value for s in scores if s.value is not None]
        n_error = sum(1 for s in scores if s.status == "error")
        excluded = f"{len(scores) - len(values) - n_error} NA, {n_error} error(s) excluded"
        if not values:
            return EvalScore("bootstrap_ci", None, excluded, "error" if n_error else "na")
        out = self._summarize(values)
        if len(values) < len(scores):
            out.reason += f" ({excluded})"
        return out

    def _summarize(self, samples: list[float]) -> EvalScore:
        result = bootstrap_ci(samples, confidence=self.ci, n_boot=self.n_boot, seed=self.seed)
        pct = int(self.ci * 100)
        note = " (n<2: uninformative full-width CI - grow N)" if result.n < 2 else ""
        reason = (
            f"{pct}% CI=[{result.lower:.3f}, {result.upper:.3f}] "
            f"hw={result.half_width:.3f} n={result.n} mean={result.mean:.3f}{note}"
        )
        return EvalScore("bootstrap_ci", round(result.lower, 3), reason)
