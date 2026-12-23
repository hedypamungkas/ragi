"""The nightly macOS verdict: only a job without a runner is excused."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[2] / "scripts" / "check_macos_jobs.py"
_SPEC = importlib.util.spec_from_file_location("check_macos_jobs", _PATH)
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)

NO_RUNNER = ["The job was not acquired by Runner of type hosted even after multiple attempts"]
STEP = {"name": "pytest", "conclusion": "failure"}


def _job(conclusion, runner_id=0, steps=()):
    return {"conclusion": conclusion, "runner_id": runner_id, "steps": list(steps)}


@pytest.mark.parametrize(
    ("job", "annotations", "expected"),
    [
        (_job("success", 7, [STEP]), [], "passed"),
        (_job("cancelled"), NO_RUNNER, "no-runner"),
        (_job("cancelled"), [], "failed"),  # cancelled by a person
        (_job("failure", 7, [STEP]), [], "failed"),
        (_job("failure", 7, [STEP]), NO_RUNNER, "failed"),
        (_job("cancelled", 7, [STEP]), NO_RUNNER, "failed"),  # lost after it started
        (_job("timed_out", 7, [STEP]), [], "failed"),
        (_job("skipped"), [], "failed"),
        (_job(None), [], "failed"),
    ],
)
def test_classify(job, annotations, expected):
    assert check.classify(job, annotations) == expected


@pytest.mark.parametrize(
    ("results", "code"),
    [
        (["passed", "passed"], 0),
        (["passed", "no-runner"], 0),
        (["no-runner", "failed"], 1),
        (["passed"], 1),  # a job is missing
        ([], 1),
    ],
)
def test_verdict(results, code):
    assert check.verdict({f"macos / {i}": r for i, r in enumerate(results)}, expected=2) == code
