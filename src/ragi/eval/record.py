"""ragi/eval/record -- JSON run records and the ``--baseline`` regression gate.

A record holds what was measured (resolved config without secrets, corpus and dataset hashes,
versions) and the per-case scores, so a later run can be compared with it query by query. Queries
are stored as hashes: records are meant to be committed or shared as CI artifacts.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ragi.errors import EvalError
from ragi.eval.ci import bootstrap_ci
from ragi.eval.rubric import MAX_ERROR_RATE

if TYPE_CHECKING:
    from ragi.eval.types import EvalReport

SCHEMA = 1
# Installed packages that can change what is parsed, embedded or ranked.
_PACKAGES = (
    *("ragi-toolkit", "pypdf", "pdfplumber", "python-docx", "Sastrawi", "sentence-transformers"),
    *("faiss-cpu", "chromadb", "psycopg"),
)


def _versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def _case_ids(queries: list[str]) -> list[str]:
    """Stable per-query ids; a repeated query gets a numbered suffix."""
    seen: Counter[str] = Counter()
    ids = []
    for query in queries:
        digest = hashlib.sha256(query.encode()).hexdigest()[:16]
        seen[digest] += 1
        ids.append(f"{digest}-{seen[digest]}")
    return ids


def make_record(report: EvalReport) -> dict[str, Any]:
    """Build the JSON-serializable record of one eval run."""
    ids = _case_ids([c.query for c in report.per_case])
    return {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": report.config_hash,
        "config": report.config,
        "corpus": {"hash": report.corpus_hash},
        "dataset": {"name": report.dataset, "hash": report.dataset_hash, "n": report.n},
        "settings": report.settings,
        "versions": _versions(),
        "metrics": {name: asdict(summary) for name, summary in report.aggregate.items()},
        "rubric": asdict(report.rubric),
        "cases": [
            {"id": case_id, "scores": {s.name: s.value if s.status == "ok" else s.status for s in case.scores}}
            for case_id, case in zip(ids, report.per_case, strict=True)
        ],
    }


def write_record(record: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_record(path: str | Path) -> dict[str, Any]:
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise EvalError(f"{path} is not a run record: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise EvalError(f"{path} is not a run record this version can read (expected schema {SCHEMA})")
    return record


@dataclass
class MetricDelta:
    """Paired change of one metric against the baseline (current - baseline)."""

    metric: str
    delta: float
    ci_low: float
    ci_high: float
    n: int
    regressed: bool
    reason: str = ""
    note: str = ""  # what the comparison leaves out although the metric did not regress


def compare_to_baseline(
    current: dict[str, Any], baseline: dict[str, Any], *, max_drop: float | None = None
) -> list[MetricDelta]:
    """Compare two records query by query.

    A metric regresses when its drop is significant (the whole 95% CI of the paired delta is below
    zero), when the mean drops by more than ``max_drop``, or when too many cases scored in the
    baseline can no longer be scored. Raises :class:`EvalError` when the runs measured different
    things, because a delta would then be meaningless.
    """
    for what, a, b in (
        ("dataset", baseline["dataset"]["hash"], current["dataset"]["hash"]),
        ("corpus", baseline["corpus"]["hash"], current["corpus"]["hash"]),
        ("settings", baseline["settings"], current["settings"]),
    ):
        if a != b:
            raise EvalError(f"cannot compare with the baseline: the {what} differs. Record a new baseline.")

    before = {c["id"]: c["scores"] for c in baseline["cases"]}
    after = {c["id"]: c["scores"] for c in current["cases"]}
    out = []
    for metric in baseline["metrics"]:
        scored = [i for i, scores in before.items() if _is_number(scores.get(metric))]
        if not scored:
            out.append(MetricDelta(metric, 0.0, 0.0, 0.0, 0, False, note="the baseline has no score"))
            continue
        deltas = [after[i][metric] - before[i][metric] for i in scored if _is_number(after[i].get(metric))]
        ci = bootstrap_ci(deltas, bounds=(-1.0, 1.0))
        lost = len(scored) - len(deltas)
        reason = ""
        note = f"{lost} of {len(scored)} baseline cases could not be scored" if lost else ""
        if lost / len(scored) > MAX_ERROR_RATE:
            reason, note = note, ""
        elif ci.upper < 0:
            reason = "significant drop"
        elif max_drop is not None and -ci.mean > max_drop:
            reason = f"mean dropped by more than {max_drop:g}"
        out.append(MetricDelta(metric, ci.mean, ci.lower, ci.upper, len(deltas), bool(reason), reason, note))
    return out


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float))


def format_baseline(deltas: list[MetricDelta]) -> str:
    lines = ["=== Baseline comparison (paired, current - baseline) ==="]
    for d in deltas:
        if d.n == 0:
            why = f"REGRESSED: {d.reason}" if d.regressed else f"not compared: {d.note}"
            lines.append(f"{d.metric:<22} {'n/a':>7} n=0  {why}")
            continue
        verdict = f"REGRESSED: {d.reason}" if d.regressed else "ok"
        verdict += f" ({d.note})" if d.note else ""
        lines.append(f"{d.metric:<22} {d.delta:>+7.3f} [{d.ci_low:+.3f}, {d.ci_high:+.3f}] n={d.n}  {verdict}")
    return "\n".join(lines)
