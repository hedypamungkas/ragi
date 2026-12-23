"""Decide whether the nightly macOS run passed.

GitHub sometimes has no macOS runner and cancels the job before it starts. That says nothing about
ragi, so it is only a warning. Anything else that is not a success fails the run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

JOB_PREFIX = "macos / "
NO_RUNNER = "The job was not acquired by Runner"


def classify(job: dict, annotations: list[str]) -> str:
    """Return ``passed``, ``no-runner`` or ``failed`` for one job from the GitHub API."""
    if job["conclusion"] == "success":
        return "passed"
    never_started = job["conclusion"] == "cancelled" and not job["runner_id"] and not job["steps"]
    if never_started and any(NO_RUNNER in message for message in annotations):
        return "no-runner"
    return "failed"


def verdict(results: dict[str, str], expected: int) -> int:
    for name, result in sorted(results.items()):
        level = {"passed": "notice", "no-runner": "warning"}.get(result, "error")
        print(f"::{level}::{name}: {result}")
    if len(results) != expected:
        print(f"::error::expected {expected} macOS jobs, found {len(results)}")
        return 1
    return int(any(result not in ("passed", "no-runner") for result in results.values()))


def _api(path: str) -> dict | list:
    return json.loads(subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=int, required=True, help="number of macOS jobs in the run")
    expected = parser.parse_args().expected
    repo, run = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"]
    jobs = _api(f"repos/{repo}/actions/runs/{run}/jobs?filter=latest&per_page=100")["jobs"]
    results = {}
    for job in jobs:
        if job["name"].startswith(JOB_PREFIX):
            messages = []
            if job["conclusion"] != "success":
                messages = [a["message"] or "" for a in _api(f"repos/{repo}/check-runs/{job['id']}/annotations")]
            results[job["name"]] = classify(job, messages)
    return verdict(results, expected)


if __name__ == "__main__":
    sys.exit(main())
