"""ADA-248: the console renders untrusted text (reports, SQL, column values, memory) only through
render.js (textContent, an element allowlist and a URL scheme allowlist). The corpus runs through
the real renderer in node with the repo's inert DOM stand-in (`dataworker/web/test/fakedom.mjs`);
the whole file is skipped, visibly, when node is not installed. The browser-only parts (CSP,
real HTML parsing) are not covered here: see docs/security-findings.md SEC-08."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "dataworker" / "web"
SCRIPT = Path(__file__).with_name("xss_corpus.mjs")

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None,
    reason="node is not installed: the web XSS corpus needs it (apt/brew install node)",
)


@pytest.fixture(scope="module")
def corpus() -> dict[str, Any]:
    assert NODE is not None
    out = subprocess.run(
        [NODE, str(SCRIPT)], capture_output=True, text=True, timeout=60, cwd=ROOT, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


def payload_ids() -> list[str]:
    return re.findall(
        r"^  (\w+): ",
        SCRIPT.read_text(encoding="utf-8").split("const PAYLOADS")[1].split("};")[0],
        re.M,
    )


@pytest.mark.parametrize("payload_id", payload_ids())
def test_payload_renders_to_inert_allowlisted_dom(corpus: dict[str, Any], payload_id: str) -> None:
    assert corpus["results"][payload_id] == []


def test_corpus_is_not_trivially_small(corpus: dict[str, Any]) -> None:
    assert len(corpus["results"]) >= 40 and set(corpus["results"]) == set(payload_ids())


def test_safe_url_allows_only_known_schemes(corpus: dict[str, Any]) -> None:
    urls = corpus["urls"]
    allowed = {k for k, v in urls.items() if v is not None}
    assert allowed == {
        "https://ok.example/a?b=1",
        "http://ok.example",
        "mailto:a@b.c",
        "artifact:art-1",
        "#top",
    }


def test_client_side_redact_masks_secret_keys(corpus: dict[str, Any]) -> None:
    red = corpus["redacted"]
    assert red["api_key"] == "[REDACTED]" and red["nested"][0]["password"] == "[REDACTED]"
    assert red["note"] == "ok"


def test_html_is_never_parsed_from_data() -> None:
    """Static guard: innerHTML only exists for the constant icon table, and nothing evaluates
    strings or writes the document."""
    hits: dict[str, list[str]] = {}
    for path in WEB.glob("*.js"):
        text = path.read_text(encoding="utf-8")
        code = re.sub(r"//[^\n]*", "", text)
        for pat in (
            r"\.innerHTML\s*=",
            r"outerHTML",
            r"insertAdjacentHTML",
            r"document\.write",
            r"\beval\(",
            r"new Function",
            r"srcdoc",
        ):
            if re.search(pat, code):
                hits.setdefault(path.name, []).append(pat)
    assert hits == {"icons.js": [r"\.innerHTML\s*="]}


def test_icon_names_come_from_fixed_tables_only() -> None:
    """icon(name) writes a table entry as markup, so `name` must never be run data. The only
    non-literal call sites are a static `data-ic` attribute of index.html and a glyph looked up in
    a constant table (whose lookup result is only ever used as a key of the icon table)."""
    call = re.compile(r"""\bic(?:on)?\(\s*([^"'`\s)][^,)]*)""")
    dynamic: list[str] = []
    for path in WEB.glob("*.js"):
        if path.name == "icons.js":
            continue
        for m in call.finditer(path.read_text(encoding="utf-8")):
            if "function" not in m.group(0) and m.group(1) != "name":
                dynamic.append(m.group(1).strip())
    assert all(d in {"n.dataset.ic", "glyph"} or d.startswith("node.role") for d in dynamic), (
        dynamic
    )
