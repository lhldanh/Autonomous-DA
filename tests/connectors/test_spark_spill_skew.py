"""Spill under memory pressure (ADA-372) and AQE skew-join handling (ADA-373).

Each scenario runs in its own Python/JVM process (``spark_pressure_worker``) because Spark fixes
its config at session creation and the shared session of the other tests must stay untouched.
Needs pyspark + Java 17; run with ``pytest -m integration``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from dataworker.connectors.spark_session import SparkSettings, resolve_local_dir

ROOT = Path(__file__).resolve().parents[2]


def _run(scenario: str, local_dir: Path) -> dict:
    pytest.importorskip("pyspark")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DW_SPARK_", "SPARK_LOCAL"))}
    proc = subprocess.run(
        [sys.executable, "-m", "tests.connectors.spark_pressure_worker", scenario, str(local_dir)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.integration
def test_sort_and_aggregate_spill_to_the_configured_local_dir(tmp_path: Path) -> None:
    local = tmp_path / "spark-local"
    r = _run("spill", local)
    print(f"spill: {r}")
    # The query still succeeded with the execution pool far smaller than the data...
    assert r["counted_rows"] == r["rows"]
    assert r["groups"] == 20_000
    # ...by spilling to disk (Spark status REST: stage metrics)...
    assert r["memory_bytes_spilled"] > 0
    assert r["disk_bytes_spilled"] > 0
    # ...and everything Spark wrote locally went to the configured directory.
    assert Path(r["local_dir"]) == local
    assert r["shuffle_files"] > 0


@pytest.mark.integration
def test_skewed_join_is_split_by_aqe_and_matches_the_non_aqe_result(tmp_path: Path) -> None:
    r = _run("skew", tmp_path / "spark-local")
    print("skew:", {k: v for k, v in r.items() if k != "plan"})
    assert r["skewed_key_share"] >= 0.9
    assert r["adaptive_plan"] and r["final_plan"], r["plan"]
    assert r["skew_join"], r["plan"]  # SortMergeJoin(skew=true)
    assert not r["non_aqe_adaptive"]
    assert r["result_rows_total"] == r["rows_joined"]
    assert r["equal_to_non_aqe"]


def test_local_dir_defaults_to_a_fresh_temp_dir(tmp_path: Path) -> None:
    a, b = resolve_local_dir(None), resolve_local_dir(None)
    try:
        assert a != b
        assert Path(a).is_dir()
        assert Path(a).parent == Path(tempfile.gettempdir())
    finally:
        for d in (a, b):
            Path(d).rmdir()


def test_local_dir_is_created_and_validated(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert resolve_local_dir(str(target)) == str(target)
    assert target.is_dir()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(ValueError, match="not a writable directory"):
        resolve_local_dir(str(blocker))


def test_local_dir_env_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LOCAL_DIR", "/x/plain")
    assert SparkSettings().local_dir == "/x/plain"
    monkeypatch.setenv("DW_SPARK_LOCAL_DIR", "/x/prefixed")
    assert SparkSettings().local_dir == "/x/prefixed"
