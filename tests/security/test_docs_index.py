"""The security doc's test index must match the files in tests/security."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_security_doc_lists_every_test_file_and_only_existing_ones() -> None:
    doc = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"`(test_\w+\.py)`", doc))
    actual = {p.name for p in (ROOT / "tests" / "security").glob("test_*.py")}
    assert listed == actual


def test_findings_doc_covers_every_security_marker_in_the_tests() -> None:
    findings = (ROOT / "docs" / "security-findings.md").read_text(encoding="utf-8")
    used: set[str] = set()
    for p in (ROOT / "tests" / "security").glob("test_*.py"):
        used |= set(re.findall(r"SEC-\d+", p.read_text(encoding="utf-8")))
    assert {u for u in used if f"| {u}" not in findings} == set()
