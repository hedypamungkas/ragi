"""Audit the installed environment with pip-audit, allowing only the exact advisories listed below.

Fails on: an advisory that is not listed, a listed one that now has a fixed version, a listed one
that no longer applies, and any entry past its review date. Used by the CI ``audit-extras`` job.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# (package, CVE) -> reason. Keep in step with "Accepted dependency advisories" in SECURITY.md.
REVIEW_BY = datetime.date(2027, 3, 22)
_PILLOW = "ImageMath integer divide/modulo only; nothing in the PDF path uses ImageMath"
_CHROMA = "Chroma server flaw; ragi uses the client or in-process library and starts no server"
_ORJSON = "no fixed release; only used when connecting to a Chroma server over HTTP"
ACCEPTED: dict[tuple[str, str], str] = {
    ("pillow", "CVE-2026-137940"): _PILLOW,
    ("chromadb", "CVE-2026-45829"): _CHROMA,
    ("chromadb", "CVE-2026-45830"): _CHROMA,
    ("chromadb", "CVE-2026-45831"): _CHROMA,
    ("chromadb", "CVE-2026-45833"): _CHROMA,
    ("orjson", "CVE-2026-111182"): _ORJSON,
    ("orjson", "CVE-2026-111186"): _ORJSON,
    ("orjson", "CVE-2026-111189"): _ORJSON,
    ("orjson", "CVE-2026-120506"): _ORJSON,
}


def evaluate(report: dict, accepted: dict[tuple[str, str], str], today: datetime.date) -> list[str]:
    """Return the problems in a pip-audit JSON report (empty means pass)."""
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for dep in report["dependencies"]:
        name = dep["name"].lower()
        if "skip_reason" in dep:
            problems.append(f"{name}: could not be audited ({dep['skip_reason']})")
        for vuln in dep.get("vulns", []):
            ids = {vuln["id"], *vuln.get("aliases", [])}
            match = next(((pkg, cve) for pkg, cve in accepted if pkg == name and cve in ids), None)
            if match is None:
                problems.append(f"{name} {dep['version']}: {', '.join(sorted(ids))} is not accepted")
                continue
            seen.add(match)
            if vuln.get("fix_versions"):
                problems.append(f"{name}: {match[1]} is fixed in {', '.join(vuln['fix_versions'])}; upgrade")
    problems += [f"{pkg}: {cve} no longer applies; remove it" for pkg, cve in accepted if (pkg, cve) not in seen]
    if accepted and today > REVIEW_BY:
        problems.append(f"accepted advisories were due for review by {REVIEW_BY}")
    return sorted(set(problems))


def main() -> int:
    freeze = [sys.executable, "-m", "pip", "freeze", "--exclude-editable"]
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / "requirements.txt"
        requirements.write_text(subprocess.run(freeze, check=True, capture_output=True, text=True).stdout)
        audit = [sys.executable, "-m", "pip_audit", "--strict", "-f", "json", "-r", str(requirements)]
        result = subprocess.run(audit, capture_output=True, text=True)
    if result.returncode not in (0, 1) or not result.stdout.strip():
        print(result.stderr, file=sys.stderr)
        return 2
    problems = evaluate(json.loads(result.stdout), ACCEPTED, datetime.date.today())
    print("\n".join(problems) or f"OK: only the {len(ACCEPTED)} accepted advisories were found")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
