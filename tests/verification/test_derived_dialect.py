"""Derived artifacts record dialect "polars"; verification must not try to read it as SQL."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from dataworker.execution import LocalArtifactStore, Provenance
from dataworker.verification.models import EvidenceArtifact


def _put(store: LocalArtifactStore, dialect: str) -> str:
    prov = Provenance(
        normalized_sql="derived:aggregate parents=['a'] spec={}",
        original_sql_sha256="0" * 64,
        connector_kind="derived",
        dialect=dialect,
        tables=[],
        columns=["x"],
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_ms=1,
        row_count=1,
        row_cap=1000,
        truncated=False,
        limit_enforced=None,
        executor_version="1",
        query_id="q1",
    )
    return store.put(pl.DataFrame({"x": [1]}), prov).artifact_id


def test_unknown_dialect_becomes_none(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    art = EvidenceArtifact.from_store(store, _put(store, "polars"))
    assert art.dialect is None


def test_known_dialect_is_kept(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    art = EvidenceArtifact.from_store(store, _put(store, "spark"))
    assert art.dialect == "spark"


def test_checks_do_not_crash_on_derived_artifact(tmp_path: Path) -> None:
    from dataworker.verification.checks import _parse
    from dataworker.verification.consistency import _counts_without_distinct

    store = LocalArtifactStore(tmp_path)
    art = EvidenceArtifact.from_store(store, _put(store, "polars"))
    _parse(art.sql, art.dialect)  # must not raise
    assert _counts_without_distinct(art.sql, art.dialect) is False
