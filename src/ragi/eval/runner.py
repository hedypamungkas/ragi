"""ragi/eval/runner -- StandaloneEvalRunner (Mode A, retrieval-only).

The wedge. Drives a ``Retriever`` **directly** and scores ranking quality against a golden
qrels set -- NOT an agent loop. This isolates retrieval quality from LLM phrasing variance
(the confound in agent-driving eval runners) and runs with **zero API key**: a lexical-only
stack needs no embeddings, no chat client.

Loop: ``query -> retriever.retrieve -> ranked chunks -> IR metrics vs GoldenQrel ->
bootstrap CI per metric -> rubric PASS/FAIL``.

Mode B (end-to-end, faithfulness via a ChatClient) is layered on in v0.4.
"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict
from typing import TYPE_CHECKING

from ragi.eval.ci import bootstrap_ci
from ragi.eval.metrics import compute_ranking_metric
from ragi.eval.rubric import evaluate_rubric, format_rubric
from ragi.eval.types import (
    CaseResult,
    EvalCase,
    EvalReport,
    EvalScore,
    GoldenDataset,
    GoldenQrel,
    MetricSummary,
)
from ragi.provenance import hash_json
from ragi.types import citation

if TYPE_CHECKING:
    from ragi.protocols import ChatClient, Retriever

_logger = logging.getLogger(__name__)

_DEFAULT_METRICS = ("recall", "mrr", "ndcg", "precision", "hit")


class StandaloneEvalRunner:
    """Measure a retrieval stack against a golden dataset (retrieval-only, deterministic)."""

    def __init__(
        self,
        metrics: tuple[str, ...] = _DEFAULT_METRICS,
        *,
        k: int = 10,
        seed: int = 42,
    ):
        self.metrics = list(metrics)
        self.k = k
        self.seed = seed

    async def run(
        self,
        retriever: Retriever,
        dataset: GoldenDataset,
        *,
        n: int | None = None,
    ) -> EvalReport:
        """Run all scorers over the dataset (optionally subsampled to ``n`` qrels)."""
        qrels = list(dataset.qrels)
        if n is not None and 0 < n < len(qrels):
            qrels = random.Random(self.seed).sample(qrels, n)  # nosec B311 - seeded eval subsampling, reproducible not cryptographic

        per_metric: dict[str, list[EvalScore]] = {f"retrieval_{m}": [] for m in self.metrics}
        per_case: list[CaseResult] = []
        renamed: dict[str, str] = {}

        for qrel in qrels:
            results = await retriever.retrieve(qrel.query, top_k=self.k)
            retrieved_contents = [r.chunk.content for r in results]
            doc_ids = [r.chunk.doc_id for r in results]
            renamed |= _renamed_gold_doc(qrel, results)
            scores: list[EvalScore] = []
            for metric in self.metrics:
                s = _score_retrieval(metric, retrieved_contents, qrel, self.k)
                per_metric[s.name].append(s)
                scores.append(s)
            per_case.append(CaseResult(query=qrel.query, retrieved_doc_ids=doc_ids, scores=scores))

        _report_renamed(renamed)
        aggregate = _summarize(per_metric, self.seed)
        rubric = evaluate_rubric(aggregate, n=len(qrels))
        settings = {"mode": "retrieval", "metrics": self.metrics, "k": self.k, "seed": self.seed}
        return EvalReport(
            dataset=dataset.name,
            n=len(qrels),
            top_k=self.k,
            per_case=per_case,
            aggregate=aggregate,
            rubric=rubric,
            **_provenance(retriever, qrels, settings),
        )


def _renamed_gold_doc(qrel: GoldenQrel, results: list) -> dict[str, str]:
    """``{gold_doc: current ID}`` when a dataset names a file in a subfolder by its bare name.

    Built-in metrics do not read ``gold_doc``, but a custom scorer that compares it with ``doc_id``
    would silently find no match.
    """
    ids = [r.chunk.doc_id for r in results]
    if not qrel.gold_doc or qrel.gold_doc in ids:
        return {}
    for r in results:
        if r.chunk.metadata.get("source") == qrel.gold_doc:
            return {qrel.gold_doc: r.chunk.doc_id}
    return {}


def _report_renamed(renamed: dict[str, str]) -> None:
    if renamed:
        old, new = next(iter(renamed.items()))
        _logger.warning(
            "%d gold_doc value(s) use a document ID from an earlier ragi version, e.g. %r is now %r",
            len(renamed),
            old,
            new,
        )


def _score_retrieval(metric: str, retrieved: list[str], qrel: GoldenQrel, k: int) -> EvalScore:
    """Score one IR metric; a qrel without gold needles is NA (out of scope) or an error."""
    name = f"retrieval_{metric}"
    if not any(qrel.gold_needles):
        if qrel.out_of_scope:
            return EvalScore.na(name, "out-of-scope query has no gold passage")
        return EvalScore.error(name, "in-scope qrel has no gold_needles")
    value = compute_ranking_metric(metric, retrieved, qrel.gold_needles, k)
    return EvalScore(name, value, f"{metric}@{k}={value:.3f}")


def _summarize(per_metric: dict[str, list[EvalScore]], seed: int) -> dict[str, MetricSummary]:
    """Bootstrap each metric over its scored cases; count NA/error cases instead of averaging them."""
    aggregate: dict[str, MetricSummary] = {}
    for name, scores in per_metric.items():
        values = [s.value for s in scores if s.value is not None]
        n_error = sum(1 for s in scores if s.status == "error")
        ci = bootstrap_ci(values, seed=seed)
        aggregate[name] = MetricSummary(
            mean=round(ci.mean, 3),
            ci_low=round(ci.lower, 3),
            ci_high=round(ci.upper, 3),
            n=len(values),
            n_na=len(scores) - len(values) - n_error,
            n_error=n_error,
        )
    return aggregate


def _provenance(retriever: Retriever, qrels: list[GoldenQrel], settings: dict) -> dict:
    """The ``EvalReport`` fields that say what was measured, and the hash over all of them."""
    info = getattr(retriever, "pipeline_info", None)
    dataset_hash = hash_json([asdict(q) for q in qrels])
    corpus_hash = info.corpus_hash if info else None
    stack = info.config if info else type(retriever).__name__
    return {
        "config_hash": hash_json([stack, corpus_hash, dataset_hash, settings]),
        "config": info.config if info else None,
        "corpus_hash": corpus_hash,
        "dataset_hash": dataset_hash,
        "settings": settings,
    }


def unscored_metrics(report: EvalReport) -> dict[str, str]:
    """``{metric: first error}`` for generation metrics that errors left without any score.

    A metric that applies to no case (``na``) is not listed.
    """
    out = {}
    for name in report.settings.get("scorers") or []:
        summary = report.aggregate[name]
        if summary.n == 0 and summary.n_error:
            errors = (s.reason for c in report.per_case for s in c.scores if s.name == name and s.status == "error")
            out[name] = next(errors, "")
    return out


def format_report(report: EvalReport, *, show_cases: int = 0) -> str:
    """Human-readable eval report (metrics + bootstrap CI + rubric verdict)."""
    lines = [
        f"=== EvalReport  dataset={report.dataset}  n={report.n}  top_k={report.top_k} ===",
        f"config_hash={report.config_hash}",
        "",
        f"{'metric':<22} {'mean':>7} {'95% CI':>20} {'n':>4}",
        "-" * 56,
    ]
    for name, s in report.aggregate.items():
        excluded = f"  ({s.n_na} NA, {s.n_error} error excluded)" if s.n_na or s.n_error else ""
        if s.n == 0:
            lines.append(f"{name:<22} {'n/a':>7} {'-':>20} {s.n:>4}{excluded}")
            continue
        lines.append(f"{name:<22} {s.mean:>7.3f} [{s.ci_low:.3f}, {s.ci_high:.3f}] {s.n:>4}{excluded}")
    lines.append("")
    lines.append(format_rubric(report.rubric))
    if show_cases:
        lines.append("")
        lines.append(f"first {show_cases} cases:")
        for cr in report.per_case[:show_cases]:
            top = ",".join(cr.retrieved_doc_ids[:3]) or "-"
            lines.append(f"  q={cr.query[:60]!r:<62} top=[{top}]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mode B -- end-to-end (retrieve -> generate -> judge)
# ---------------------------------------------------------------------------

_RAG_GENERATION_PROMPT = (
    "Answer the question using ONLY the provided context. If the context does not contain "
    "the answer, say you don't know -- do not fabricate.\n\n"
    "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
)


def _source(result) -> str:
    """The name a ``[Source: ...]`` marker uses, in the prompt and when scoring citations."""
    return citation(result.chunk)


def _format_context(results: list) -> str:
    """Render retrieved results as a cited context block for the generation prompt."""
    if not results:
        return "(no context retrieved)"
    blocks: list[str] = []
    for i, r in enumerate(results, 1):
        blocks.append(f"[{i}] [Source: {_source(r)}]\n{r.chunk.content}")
    return "\n\n".join(blocks)


class EndToEndEvalRunner:
    """Mode B: retrieve -> generate via ``ChatClient`` -> judge faithfulness/correctness/abstention.

    Clones the :class:`StandaloneEvalRunner` skeleton; the inner loop adds a generation step
    and runs the provided ``scorers`` (e.g. ``FaithfulnessScorer`` / ``AnswerCorrectnessScorer``
    / ``AbstentionScorer``) over the generated answer. Retrieval metrics are still computed.
    Needs a ``chat_client`` (a real key for live runs; a ``MockChatClient`` for tests) -- Mode A
    (:class:`StandaloneEvalRunner`) stays zero-key.
    """

    def __init__(
        self,
        chat_client: ChatClient,
        scorers,
        *,
        metrics: tuple[str, ...] = _DEFAULT_METRICS,
        k: int = 10,
        seed: int = 42,
        generation_prompt: str | None = None,
    ):
        if chat_client is None:
            raise ValueError("Mode B (EndToEndEvalRunner) requires a chat_client.")
        self._chat = chat_client
        self.scorers = list(scorers)
        self.metrics = list(metrics)
        self.k = k
        self.seed = seed
        self._prompt = generation_prompt or _RAG_GENERATION_PROMPT

    async def run(
        self,
        retriever: Retriever,
        dataset: GoldenDataset,
        *,
        n: int | None = None,
    ) -> EvalReport:
        """Run retrieval + generation + scoring over the dataset (optionally subsampled to ``n``)."""
        qrels = list(dataset.qrels)
        if n is not None and 0 < n < len(qrels):
            qrels = random.Random(self.seed).sample(qrels, n)  # nosec B311 - seeded eval subsampling, reproducible not cryptographic

        per_metric: dict[str, list[EvalScore]] = {f"retrieval_{m}": [] for m in self.metrics}
        for sc in self.scorers:
            per_metric.setdefault(sc.name, [])
        per_case: list[CaseResult] = []
        renamed: dict[str, str] = {}

        for qrel in qrels:
            results = await retriever.retrieve(qrel.query, top_k=self.k)
            retrieved_contents = [r.chunk.content for r in results]
            doc_ids = [r.chunk.doc_id for r in results]
            renamed |= _renamed_gold_doc(qrel, results)
            ctx_dicts = [{"content": r.chunk.content, "doc_id": r.chunk.doc_id, "source": _source(r)} for r in results]
            context_str = _format_context(results)
            scores: list[EvalScore] = []

            for metric in self.metrics:
                s = _score_retrieval(metric, retrieved_contents, qrel, self.k)
                per_metric[s.name].append(s)
                scores.append(s)

            answer, failure = await self._generate(qrel.query, context_str)
            case = EvalCase(
                query=qrel.query,
                gold_needles=qrel.gold_needles,
                gold_doc=qrel.gold_doc,
                expected_answer=qrel.expected_answer,
                out_of_scope=qrel.out_of_scope,
            )
            for sc in self.scorers:
                s = await sc.score(case, answer or "", {"rag_results": ctx_dicts})
                if answer is None and s.status != "na":  # NA dimensions stay NA without an answer
                    s = EvalScore.error(sc.name, f"generation failed: {failure}")
                per_metric[s.name].append(s)
                scores.append(s)
            per_case.append(CaseResult(query=qrel.query, retrieved_doc_ids=doc_ids, scores=scores))

        _report_renamed(renamed)
        aggregate = _summarize(per_metric, self.seed)
        rubric = evaluate_rubric(aggregate, n=len(qrels))
        settings = {
            "mode": "end_to_end",
            "metrics": self.metrics,
            "k": self.k,
            "seed": self.seed,
            "scorers": [sc.name for sc in self.scorers],
            "chat_model": getattr(self._chat, "model", type(self._chat).__name__),
            "chat_options": getattr(self._chat, "options", {}),
            "prompt_hash": hash_json(self._prompt),
        }
        return EvalReport(
            dataset=dataset.name,
            n=len(qrels),
            top_k=self.k,
            per_case=per_case,
            aggregate=aggregate,
            rubric=rubric,
            **_provenance(retriever, qrels, settings),
        )

    async def _generate(self, query: str, context_str: str) -> tuple[str | None, str]:
        """``(answer, "")``, or ``(None, why)`` when the call failed (the case is reported as an error)."""
        try:
            answer = await self._chat.complete(
                [{"role": "user", "content": self._prompt.format(context=context_str, query=query)}]
            )
            return answer, ""
        except Exception as exc:  # noqa: BLE001 -- never crash the eval; report the case as an error
            _logger.warning("generation failed (case excluded as an error): %s", exc)
            return None, str(exc)
