from pathlib import Path

import polars as pl
import pytest

from dataworker.execution import LocalArtifactStore, Provenance


def prov(query_id: str = "q1") -> Provenance:
    return Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="files",
        dialect="spark",
        tables=[],
        columns=[],
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_ms=1,
        row_count=1,
        row_cap=10,
        truncated=False,
        limit_enforced=None,
        executor_version="1",
        query_id=query_id,
    )


def test_roundtrip_and_files(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    ref = store.put(pl.DataFrame({"a": [1, 2]}), prov())
    assert ref.artifact_id.startswith("art-") and ref.size_bytes > 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"{ref.artifact_id}.json",
        f"{ref.artifact_id}.parquet",
    ]
    assert store.read_table(ref.artifact_id)["a"].to_list() == [1, 2]
    got = store.read_provenance(ref.artifact_id)
    assert got.artifact_id == ref.artifact_id and got.parquet_sha256 == ref.parquet_sha256


def test_ids_are_run_derived(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    df = pl.DataFrame({"a": [1]})
    assert store.put(df, prov("a")).artifact_id != store.put(df, prov("b")).artifact_id
    assert store.put(df, prov("a")).artifact_id == store.put(df, prov("a")).artifact_id


@pytest.mark.parametrize(
    "bad",
    ["../x", "..", "a/b", "a\\b", "/etc/passwd", "", "ART-1", "a.parquet", "x" * 100, "a\x00b"],
)
def test_path_traversal_ids_rejected(tmp_path: Path, bad: str) -> None:
    store = LocalArtifactStore(tmp_path / "root")
    (tmp_path / "x.parquet").write_bytes(b"")
    with pytest.raises(ValueError):
        store.read_table(bad)
    with pytest.raises(ValueError):
        store.read_provenance(bad)


def test_no_temp_files_left(tmp_path: Path) -> None:
    LocalArtifactStore(tmp_path).put(pl.DataFrame({"a": [1]}), prov())
    assert not list(tmp_path.glob("*.tmp"))
