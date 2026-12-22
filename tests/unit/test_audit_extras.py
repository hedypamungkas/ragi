"""The CI audit must fail on anything except the exact accepted advisories."""

from __future__ import annotations

import datetime
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "audit_extras.py"
_spec = importlib.util.spec_from_file_location("audit_extras", _PATH)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

ACCEPTED = {("pkg", "CVE-1"): "reason"}
TODAY = audit.REVIEW_BY


def _report(vulns, name="pkg"):
    return {"dependencies": [{"name": name, "version": "1", "vulns": vulns}]}


def _vuln(cve="CVE-1", fixed=()):
    return {"id": "PYSEC-1", "aliases": [cve], "fix_versions": list(fixed)}


def test_accepted_advisory_passes():
    assert audit.evaluate(_report([_vuln()]), ACCEPTED, TODAY) == []


@pytest.mark.parametrize(
    ("report", "today", "message"),
    [
        (_report([_vuln(), _vuln("CVE-2")]), TODAY, "not accepted"),
        (_report([_vuln(), _vuln("CVE-2")], name="other"), TODAY, "not accepted"),
        (_report([_vuln(fixed=["2"])]), TODAY, "fixed in 2"),
        (_report([]), TODAY, "no longer applies"),
        (_report([_vuln()]), TODAY + datetime.timedelta(days=1), "due for review"),
        ({"dependencies": [{"name": "pkg", "skip_reason": "x"}]}, TODAY, "could not be audited"),
    ],
)
def test_everything_else_fails(report, today, message):
    assert any(message in p for p in audit.evaluate(report, ACCEPTED, today))
