"""The documented commands must work: run the README quickstart, parse every other command."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from ragi.workbench.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
QUICKSTART = README[README.index("## Quickstart") : README.index("### Reproduce")]


def _blocks(text: str, lang: str) -> list[str]:
    return re.findall(rf"^```{lang}\n(.*?)^```", text, re.DOTALL | re.MULTILINE)


def _documented_commands() -> list[str]:
    """``ragi ...`` lines from the README bash blocks and the ``# Run:`` comments in configs/."""
    lines = [ln for block in _blocks(README, "bash") for ln in block.splitlines()]
    for cfg in sorted((ROOT / "configs").glob("*.yaml")):
        lines += re.findall(r"^# Run:\s*(.*)$", cfg.read_text(encoding="utf-8"), re.MULTILINE)
    commands = [re.sub(r"^(\w+=\S+\s+)+", "", ln.strip()) for ln in lines]
    return [c for c in commands if c.startswith("ragi ")]


def test_quickstart_runs(tmp_path):
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    blocks = _blocks(QUICKSTART, "bash")
    needs_key = [b for b in blocks if "OPENAI_API_KEY=" in b]
    assert len(needs_key) == 1 and "ragi make-qrels" in needs_key[0]  # covered by test_make_qrels.py
    shell = "\n".join(b for b in blocks if b not in needs_key)
    run = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", shell], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert "dataset=my-docs  n=2" in run.stdout
    assert re.search(r"retrieval_recall\s+1\.000", run.stdout.split("dataset=my-docs")[1])
    assert "A/B comparison  metric=recall@10  n=2" in run.stdout
    assert "Baseline comparison" in run.stdout and "REGRESSED" not in run.stdout

    (snippet,) = _blocks(QUICKSTART, "python")
    run = subprocess.run([sys.executable, "-c", snippet], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "Refunds are accepted" in run.stdout


def test_documented_commands_were_found():
    assert len(_documented_commands()) >= 8


@pytest.mark.parametrize("command", _documented_commands())
def test_documented_command_parses(command):
    argv = shlex.split(command, comments=True)[1:]
    build_parser().parse_args(argv)  # SystemExit(2) on an unknown flag
    for arg in argv:
        if arg.startswith("configs/"):
            assert (ROOT / arg).is_file(), f"{arg} does not exist"
