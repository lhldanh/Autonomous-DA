"""The replay image: a build context without secrets, and an app that needs no Spark."""

from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IGNORE = ROOT / "infra" / "Dockerfile.replay.dockerignore"
DOCKERFILE = ROOT / "infra" / "Dockerfile.replay"


def _rules() -> list[tuple[bool, str]]:
    rules = []
    for raw in IGNORE.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            neg = line.startswith("!")
            rules.append((neg, line.lstrip("!").strip("/")))
    return rules


def _hit(pattern: str, path: str) -> bool:
    prefixes = ["/".join(path.split("/")[: i + 1]) for i in range(path.count("/") + 1)]
    if pattern.startswith("**/"):  # a name at any depth
        tail = pattern[3:]
        return any(fnmatch.fnmatchcase(part, tail) for part in path.split("/"))
    return any(fnmatch.fnmatchcase(p, pattern) for p in prefixes)  # a directory covers its files


def in_context(path: str) -> bool:
    """Docker semantics: the last matching rule wins; a directory rule covers its contents."""
    included = True
    for neg, pat in _rules():
        if _hit(pat, path):
            included = neg
    return included


def test_context_excludes_secrets_and_data() -> None:
    for path in (
        ".env",
        ".env.local",
        "apps/api/.env",
        "data/olist/orders.csv",
        "datasources/x.csv",
        "artifacts/run1/table.parquet",
        ".git/config",
        "web/node_modules/x/index.js",
        "web/dist/index.html",
        "benchmarks/reports/r.json",
        "tests/replay/test_deploy.py",
        "docs/replay.md",
    ):
        assert not in_context(path), path


def test_context_includes_everything_the_dockerfile_copies() -> None:
    for path in (
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "apps/api/main.py",
        "dataworker/api/server.py",
        "demo/fixtures/catalog.json",
        "web/package.json",
        "web/package-lock.json",
        "web/src/main.tsx",
    ):
        assert in_context(path), path
    for line in DOCKERFILE.read_text().splitlines():
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        srcs = [w for w in line.split()[1:] if not w.startswith("--")][:-1]
        for src in srcs:
            assert (ROOT / src).exists(), src
            assert in_context(src + "/x" if (ROOT / src).is_dir() else src), src


def test_console_is_built_in_a_node_stage_that_does_not_ship() -> None:
    text = DOCKERFILE.read_text()
    assert "AS web" in text and "npm ci --ignore-scripts" in text and "npm run build" in text
    runtime = text.split("AS runtime")[1]
    assert "COPY --from=web" in runtime and "/web/dist" in runtime
    assert "node" not in runtime.lower().replace("node_modules", "")  # no Node in the runtime image


def test_dockerfile_is_slim_and_unprivileged() -> None:
    text = DOCKERFILE.read_text()
    assert "--extra" not in text and "openjdk" not in text and "JAVA_HOME" not in text
    assert "USER dw" in text and "EXPOSE 7860" in text and "HEALTHCHECK" in text
    assert "/health" in text and "DEMO_REPLAY_ONLY=1" in text


def test_replay_app_starts_without_pyspark() -> None:
    code = """
import sys
for name in ("pyspark", "py4j", "boto3", "botocore", "langchain_openai", "openai"):
    sys.modules[name] = None  # any import of these raises ImportError
from fastapi.testclient import TestClient
from apps.api.main import app
c = TestClient(app)
assert c.get("/health").json() == {"status": "ok", "demo_replay_only": True}
assert c.get("/demo/runs").json()["fixtures"]
assert not any(m.split(".")[0] in ("pyspark", "py4j") for m in sys.modules if sys.modules[m])
print("ok")
"""
    env = {
        "DEMO_REPLAY_ONLY": "1",
        "REPLAY_FIXTURES_DIR": str(ROOT / "demo" / "fixtures"),
        "PATH": "/usr/bin:/bin",
    }
    r = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]


def test_workflow_is_manual_or_tag_only_and_skips_without_secrets() -> None:
    text = (ROOT / ".github" / "workflows" / "deploy-replay.yml").read_text()
    on = text.split("jobs:")[0]
    assert "workflow_dispatch" in on and "demo-v*" in on
    assert "pull_request" not in on and "branches" not in on
    assert "steps.gate.outputs.push == 'true'" in text and "::notice" in text
    assert "infra/Dockerfile.replay" in text and "/health" in text and "/demo/runs" in text
