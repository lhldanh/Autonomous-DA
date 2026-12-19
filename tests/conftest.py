"""Repo-wide fixtures.

`fake_web_dist` points the API's console mount at a tiny, committed-free stand-in for `web/dist`
(a built console is not part of a checkout), so tests of the static mount, the CSP and the
security headers do not depend on a Node build and behave the same in CI and on a developer's
machine. Tests that cover "no build present" pass an explicit directory to `mount_web`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>DataWorker run console</title>
  <script type="module" crossorigin src="/assets/index-abc12345.js"></script>
  <link rel="stylesheet" crossorigin href="/assets/style-abc12345.css">
</head>
<body><div id="root"></div></body>
</html>
"""


def write_fake_dist(root: Path) -> Path:
    """A built-console look-alike: index.html, hashed assets, and files that must never be served."""
    (root / "assets" / "icons").mkdir(parents=True)
    (root / "index.html").write_text(INDEX_HTML)
    (root / "assets" / "index-abc12345.js").write_text("console.log('console');\n")
    (root / "assets" / "index-abc12345.js.map").write_text('{"version":3}')
    (root / "assets" / "style-abc12345.css").write_text("body{margin:0}\n")
    (root / "assets" / "icons" / "icons-credits.json").write_text("{}")
    (root / "package.json").write_text("{}")
    (root / "contract.json").write_text("{}")
    (root / ".env").write_text("SECRET=1")
    return root


@pytest.fixture(scope="session")
def fake_dist_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_fake_dist(tmp_path_factory.mktemp("web-dist"))


@pytest.fixture(autouse=True)
def fake_web_dist(fake_dist_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("WEB_DIST_DIR", str(fake_dist_dir))
    return fake_dist_dir
