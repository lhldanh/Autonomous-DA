"""ADA-210: the console renders untrusted text (reports, SQL, column values, memory) as React text
only. The behavioural XSS corpus runs in the web job (`web/src/security/xss.test.tsx`, jsdom); this
is the node-free guard that the source never reaches for an HTML sink, so a Python-only checkout
catches it too."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "web" / "src"
FILES = [p for p in SRC.rglob("*") if p.suffix in (".ts", ".tsx") and ".test." not in p.name]

SINKS = {
    "dangerouslySetInnerHTML": r"dangerouslySetInnerHTML",
    "innerHTML/outerHTML": r"\.(inner|outer)HTML",
    "insertAdjacentHTML": r"insertAdjacentHTML",
    "document.write": r"document\.write",
    "eval/new Function": r"\beval\(|new Function\(",
    "srcdoc": r"srcdoc",
    "createContextualFragment": r"createContextualFragment",
}


def test_there_is_source_to_check() -> None:
    assert len(FILES) > 30


@pytest.mark.parametrize("name", SINKS)
def test_no_html_sink_in_the_console_source(name: str) -> None:
    pattern = re.compile(SINKS[name])
    hits = [
        str(p.relative_to(SRC))
        for p in FILES
        if pattern.search(re.sub(r"//[^\n]*", "", p.read_text(encoding="utf-8")))
    ]
    assert hits == []


def test_eslint_bans_the_sinks_too() -> None:
    cfg = (SRC.parent / "eslint.config.js").read_text(encoding="utf-8")
    assert "dangerouslySetInnerHTML" in cfg and "innerHTML" in cfg and "no-restricted-syntax" in cfg


def test_hrefs_are_built_through_the_allowlist_helper() -> None:
    """Every `href={...}` in a component is a literal, a route builder or `safeHref` output."""
    ok = re.compile(r"href=\{(?:safeHref\(|runHref\(|memoryHref\(|href\b|trace\b|link\b|`#/)")
    bad: list[str] = []
    for p in FILES:
        for m in re.finditer(r"href=\{[^}]*\}", p.read_text(encoding="utf-8")):
            if not ok.match(m.group(0)):
                bad.append(f"{p.relative_to(SRC)}: {m.group(0)}")
    assert bad == []
