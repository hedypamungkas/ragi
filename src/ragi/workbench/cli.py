"""ragi/workbench/cli -- the ``ragi`` command: ingest | eval | compare | make-qrels | review-qrels | serve | ...

The closed-loop driver:

    ragi ingest <config>                          # validate config + index corpus + probe
    ragi eval <config> --dataset msmarco -n 120    # measure (Mode A, no API key)
    ragi compare <cfgA> <cfgB> --metric recall@10  # A/B iterate
    ragi make-qrels <config> --out golden.json     # draft golden queries, then: ragi review-qrels
    ragi serve <config> --transport stdio          # ship as a read-only MCP server
    ragi export-tool-schema --format openai        # ship as an OpenAI/Claude tool spec
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import ragi
from ragi.chat.openai import DEFAULT_MODEL
from ragi.workbench.config import load_config


@contextmanager
def _corpus_config(config: dict, dataset) -> Iterator[dict]:
    """Yield ``config`` with ``documents`` pointing at the corpus to search.

    The synthetic corpus is written to a temp dir (removed on exit) so the standard
    ``build_pipeline`` path indexes it uniformly (doc_id == gold_doc). For real datasets the
    corpus is ``--corpus``, else the dataset's own ``corpus_dir``, else the config's
    ``documents``: qrels are only meaningful against the corpus they were written for.
    """
    if dataset.name == "synthetic":
        from ragi.eval.datasets import SYNTHETIC_CORPUS

        with tempfile.TemporaryDirectory(prefix="ragi_synth_") as tmp:
            for doc_id, content in SYNTHETIC_CORPUS:
                (Path(tmp) / f"{doc_id}.txt").write_text(content + "\n", encoding="utf-8")
            yield {**config, "documents": [{"path": tmp}]}
        return
    if dataset.corpus_dir:
        if Path(dataset.corpus_dir).is_dir():
            print(f"corpus: {dataset.corpus_dir}", file=sys.stderr)
            yield {**config, "documents": [{"path": dataset.corpus_dir}]}
            return
        print(
            f"WARNING: dataset corpus_dir {dataset.corpus_dir!r} not found; using the config's documents",
            file=sys.stderr,
        )
    yield config


def _resolve_dataset(args: argparse.Namespace):
    """Resolve ``--dataset`` / ``--qrels`` / ``--corpus``, rejecting a ``--corpus`` we cannot use."""
    from ragi.eval.datasets import resolve_dataset

    if args.corpus:
        if args.dataset.lower() == "synthetic":
            raise SystemExit("ERROR: --corpus needs a real dataset; pass --dataset byo --qrels PATH")
        if not Path(args.corpus).is_dir():
            raise SystemExit(f"ERROR: --corpus {args.corpus!r} is not a directory")
    return resolve_dataset(args.dataset, qrels_path=args.qrels, corpus_dir=args.corpus)


def _build_retriever(config: dict, dataset):
    ragi.register_builtins()
    with _corpus_config(config, dataset) as cfg:  # documents are read during the build
        retriever = ragi.build_pipeline(cfg)
    if retriever is None:
        raise SystemExit(
            "ERROR: pipeline produced no retriever (disabled, or no documents loaded at the "
            "configured path). Check `documents:` / `corpus_dir` and run `ragi ingest`."
        )
    return retriever


def _resolve_metric(metric: str) -> tuple[str, int]:
    """Accept 'recall@10' or 'recall'; return (metric_name, k)."""
    name, _, kstr = metric.partition("@")
    try:
        return name.strip(), int(kstr) if kstr else 10
    except ValueError:
        return name.strip(), 10


# --- subcommands -----------------------------------------------------------


def cmd_ingest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    ragi.register_builtins()
    print(f"chunkers: {ragi.chunker_registry.list_available()}")
    print(f"retrievers: {ragi.retriever_registry.list_available()}")
    print(f"parsers: {ragi.parser_registry.list_available()}")
    # Use the synthetic corpus for a probe if no documents configured (offline-safe).
    from ragi.eval.datasets import resolve_dataset

    dataset = resolve_dataset("synthetic")
    retriever = _build_retriever(config, dataset)
    probe = asyncio.run(retriever.retrieve(dataset.qrels[0].query, top_k=3))
    print(f"\nretriever: {type(retriever).__name__}")
    print(f"probe query: {dataset.qrels[0].query!r}")
    for r in probe:
        print(f"  [{round(r.score, 3)}] {r.chunk.doc_id}: {r.chunk.content[:80]}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from ragi.eval.record import compare_to_baseline, format_baseline, load_record, make_record, write_record
    from ragi.eval.runner import StandaloneEvalRunner, format_report, unscored_metrics

    if args.max_drop is not None and not args.baseline:
        raise SystemExit("ERROR: --max-drop needs --baseline")
    baseline = load_record(args.baseline) if args.baseline else None  # fail before a paid run
    config = load_config(args.config)
    dataset = _resolve_dataset(args)
    retriever = _build_retriever(config, dataset)
    metric_names = [
        m for m in (args.metrics.split(",") if args.metrics else "recall,mrr,ndcg,precision,hit".split(","))
    ]
    if args.mode == "end_to_end":
        report = asyncio.run(_run_end_to_end(retriever, dataset, args, metric_names))
    else:
        runner = StandaloneEvalRunner(metrics=tuple(metric_names), k=args.k)
        report = asyncio.run(runner.run(retriever, dataset, n=args.n))
    print(format_report(report, show_cases=args.show_cases))
    record = make_record(report)
    if args.output:
        write_record(record, args.output)
        print(f"run record: {args.output}")
    failed = args.strict and not report.rubric.overall_pass
    if baseline is not None:
        deltas = compare_to_baseline(record, baseline, max_drop=args.max_drop)
        print(format_baseline(deltas))
        failed = failed or any(d.regressed for d in deltas)
    if unscored := unscored_metrics(report):
        names, error = ", ".join(unscored), next(iter(unscored.values()))
        print(f"ERROR: every case failed, so there is no score for {names}. First error: {error}", file=sys.stderr)
        failed = failed or not args.allow_fallback
    return 1 if failed else 0


async def _run_end_to_end(retriever, dataset, args, metric_names):
    """Mode B: build an OpenAIChatClient from env + run the EndToEndEvalRunner."""
    import os

    from ragi.chat.openai import OpenAIChatClient
    from ragi.eval.faithfulness import FaithfulnessScorer
    from ragi.eval.generation_scorers import AbstentionScorer, AnswerCorrectnessScorer
    from ragi.eval.runner import EndToEndEvalRunner

    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise SystemExit("ERROR: --mode end_to_end requires OPENAI_API_KEY")
    chat = OpenAIChatClient(
        api_key=key,
        model=args.chat_model,
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        temperature=args.chat_temperature,
        reasoning_effort=args.chat_reasoning_effort,
    )
    scorers = [FaithfulnessScorer(chat), AnswerCorrectnessScorer(chat), AbstentionScorer()]
    runner = EndToEndEvalRunner(chat, scorers, metrics=tuple(metric_names), k=args.k)
    return await runner.run(retriever, dataset, n=args.n)


def cmd_compare(args: argparse.Namespace) -> int:
    from ragi.eval.compare import compare, format_comparison

    dataset = _resolve_dataset(args)
    retriever_a = _build_retriever(load_config(args.config_a), dataset)
    retriever_b = _build_retriever(load_config(args.config_b), dataset)
    metric, k = _resolve_metric(args.metric)
    rep = asyncio.run(compare(retriever_a, retriever_b, dataset, metric=metric, k=k, n=args.n))
    print(format_comparison(rep, name_a=Path(args.config_a).stem, name_b=Path(args.config_b).stem))
    return 0


def cmd_make_qrels(args: argparse.Namespace) -> int:
    """Draft golden queries from the config's documents; a person must review them before use."""
    from ragi.chat.openai import build_chat_client
    from ragi.eval.make_qrels import draft_qrels, save_dataset

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"ERROR: {out} exists; choose another --out so reviewed queries are not lost")
    config = load_config(args.config)
    ragi.register_builtins()
    # Only the chunks are needed, so skip the parts of the stack that would call other providers.
    unused = ("retriever", "rerank", "query_rewrite", "hyde")
    stack = ragi.build_pipeline({**{k: v for k, v in config.items() if k not in unused}, "retriever": "bm25"})
    if stack is None:
        raise SystemExit("ERROR: no documents loaded; check `documents:` in the config")
    chat = build_chat_client({**(config.get("chat") or {}), **({"model": args.chat_model} if args.chat_model else {})})
    drafts, discarded = asyncio.run(draft_qrels(stack._chunks, chat, n=args.n, seed=args.seed))
    if not drafts:
        raise SystemExit(f"ERROR: no usable drafts ({discarded} discarded)")
    save_dataset({"name": out.stem, "qrels": drafts}, out)
    print(f"{len(drafts)} drafts written to {out} ({discarded} discarded). None count as gold yet.")
    print(f"next: ragi review-qrels {out}")
    return 0


def cmd_review_qrels(args: argparse.Namespace) -> int:
    """Accept, edit or reject drafted queries in the terminal."""
    from ragi.eval.make_qrels import review_qrels

    counts = review_qrels(args.file, ask=input)
    print(", ".join(f"{n} {state}" for state, n in counts.items()))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Serve a pipeline as a read-only MCP server (stdio default, or --transport http).

    Needs the ``[mcp]`` extra. Semantic/hybrid/vectorstore configs need an ``embedder:`` section;
    serving is fail-soft, so without a working embedder they degrade with a warning.
    """
    from ragi.export.mcp import serve_from_config

    config = load_config(args.config)
    serve_from_config(config, transport=args.transport, host=args.host, port=args.port)
    return 0


def cmd_export_tool_schema(args: argparse.Namespace) -> int:
    """Print the search tool schema in the requested agent-calling format."""
    from ragi.export.toolschema import (
        dumps,
        search_tool_schema,
        to_anthropic,
        to_mcp,
        to_openai,
    )

    spec = search_tool_schema()
    out = {"mcp": to_mcp(spec), "openai": to_openai(spec), "anthropic": to_anthropic(spec), "base": spec}[args.format]
    print(dumps(out))
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _temperature(text: str) -> float | None:
    if text == "omit":
        return None
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number or 'omit'") from None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ragi", description="ragi closed-loop CLI")
    ap.add_argument("--version", action="version", version=f"ragi {ragi.__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="validate config + index corpus + probe")
    p_ingest.add_argument("config", help="path to pipeline YAML")
    p_ingest.set_defaults(func=cmd_ingest)

    p_eval = sub.add_parser("eval", help="measure a stack (Mode A, no API key)")
    p_eval.add_argument("config", help="path to pipeline YAML")
    p_eval.add_argument("--dataset", default="synthetic", help="synthetic | msmarco | tydi-id | byo | csv")
    p_eval.add_argument("--qrels", default=None, help="qrels path (for byo/csv/msmarco override)")
    p_eval.add_argument("--corpus", default=None, help="corpus dir (overrides the dataset's and the config's)")
    p_eval.add_argument("-n", type=int, default=None, help="subsample N qrels")
    p_eval.add_argument("-k", type=int, default=10, help="top_k for retrieval")
    p_eval.add_argument("--metrics", default=None, help="comma list: recall,mrr,ndcg,precision,hit")
    p_eval.add_argument(
        "--mode",
        choices=["retrieval", "end_to_end"],
        default="retrieval",
        help="retrieval-only (Mode A, no key) or end-to-end (Mode B, needs OPENAI_API_KEY)",
    )
    p_eval.add_argument(
        "--chat-model", default=None, help=f"chat/judge model for --mode end_to_end (default: {DEFAULT_MODEL})"
    )
    p_eval.add_argument(
        "--chat-temperature",
        type=_temperature,
        default=0.0,
        metavar="T",
        help="temperature for --mode end_to_end, or 'omit' for models that reject it (default: 0)",
    )
    p_eval.add_argument(
        "--chat-reasoning-effort", default=None, metavar="EFFORT", help="reasoning_effort for --mode end_to_end"
    )
    p_eval.add_argument("--show-cases", type=int, default=3, help="print first N per-case rows")
    p_eval.add_argument("--strict", action="store_true", help="exit 1 if rubric FAILs (CI gate)")
    p_eval.add_argument("--output", metavar="FILE", help="write a JSON run record")
    p_eval.add_argument("--baseline", metavar="FILE", help="exit 1 if a metric regressed against this run record")
    p_eval.add_argument(
        "--max-drop", type=float, metavar="X", help="with --baseline: also fail when a mean drops by more than X"
    )
    p_eval.set_defaults(func=cmd_eval)

    p_cmp = sub.add_parser("compare", help="A/B compare two stacks (paired bootstrap CI)")
    p_cmp.add_argument("config_a")
    p_cmp.add_argument("config_b")
    p_cmp.add_argument("--dataset", default="synthetic")
    p_cmp.add_argument("--qrels", default=None)
    p_cmp.add_argument("--corpus", default=None, help="corpus dir for both stacks")
    p_cmp.add_argument("--metric", default="recall@10", help="e.g. recall@10, ndcg@10, mrr@10")
    p_cmp.add_argument("-n", type=int, default=None)
    p_cmp.set_defaults(func=cmd_compare)

    p_make = sub.add_parser("make-qrels", help="draft golden queries from your documents with an LLM (needs a key)")
    p_make.add_argument("config", help="path to pipeline YAML; its `chat:` section selects the model")
    p_make.add_argument("--out", required=True, help="new dataset JSON file")
    p_make.add_argument("-n", type=_positive_int, default=20, help="queries to draft (at most 2n model calls)")
    p_make.add_argument("--chat-model", default=None, help="override the `chat:` model")
    p_make.add_argument("--seed", type=int, default=42, help="passage sampling seed")
    p_make.set_defaults(func=cmd_make_qrels, allow_fallback=False)

    p_review = sub.add_parser("review-qrels", help="accept, edit or reject drafted queries")
    p_review.add_argument("file", help="dataset JSON written by make-qrels")
    p_review.set_defaults(func=cmd_review_qrels)

    for p in (p_ingest, p_eval, p_cmp):
        p.add_argument(
            "--allow-fallback",
            action="store_true",
            help="warn instead of failing when a component is unavailable or misconfigured",
        )

    p_serve = sub.add_parser("serve", help="serve a pipeline as a read-only MCP server")
    p_serve.add_argument("config", help="path to pipeline YAML")
    p_serve.add_argument(
        "--transport", choices=["stdio", "http"], default="stdio", help="MCP transport (default stdio)"
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="HTTP host (ignored for stdio)")
    p_serve.add_argument("--port", type=int, default=8000, help="HTTP port (ignored for stdio)")
    p_serve.set_defaults(func=cmd_serve)

    p_exp = sub.add_parser("export-tool-schema", help="print the search tool schema (mcp/openai/anthropic)")
    p_exp.add_argument("--format", choices=["mcp", "openai", "anthropic", "base"], default="base")
    p_exp.set_defaults(func=cmd_export_tool_schema)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        # Measuring commands are strict; `serve` stays fail-soft.
        with ragi.strict(not getattr(args, "allow_fallback", True)):
            return args.func(args)
    except ragi.FallbackError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print(
            "The configured stack did not run, so there is nothing valid to report. Fix the cause, "
            "or pass --allow-fallback to continue with the weaker component.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 -- CLI top-level guard
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
