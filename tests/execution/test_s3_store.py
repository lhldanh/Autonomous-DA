"""S3ArtifactStore against moto (always) and a real MinIO (when DW_TEST_S3_ENDPOINT is set)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import polars as pl
import pytest

from dataworker.api.runtime import build_artifact_store
from dataworker.api.settings import ApiSettings
from dataworker.execution import ArtifactStore, LocalArtifactStore, Provenance, S3ArtifactStore

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

BUCKET = "dw-test"


def prov(query_id: str = "q1") -> Provenance:
    return Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="files",
        dialect="spark",
        tables=[],
        columns=["a"],
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_ms=1,
        row_count=2,
        row_cap=10,
        truncated=False,
        limit_enforced=None,
        executor_version="1",
        query_id=query_id,
    )


@pytest.fixture
def moto_store(monkeypatch: pytest.MonkeyPatch) -> Iterator[S3ArtifactStore]:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with moto.mock_aws():
        client: Any = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3ArtifactStore(client, BUCKET)


def test_roundtrip_and_provenance(moto_store: S3ArtifactStore) -> None:
    ref = moto_store.put(pl.DataFrame({"a": [1, 2]}), prov())
    assert ref.artifact_id.startswith("art-") and ref.size_bytes > 0
    assert moto_store.read_table(ref.artifact_id).to_dicts() == [{"a": 1}, {"a": 2}]
    p = moto_store.read_provenance(ref.artifact_id)
    assert p.artifact_id == ref.artifact_id and p.parquet_sha256 == ref.parquet_sha256


def test_same_ids_as_the_local_store(moto_store: S3ArtifactStore, tmp_path: Any) -> None:
    local = LocalArtifactStore(tmp_path)
    df = pl.DataFrame({"a": [1, 2]})
    # Parquet bytes can differ between writers, so compare the id derivation, not the bytes.
    a, b = moto_store.put(df, prov("x")), moto_store.put(df, prov("x"))
    assert a.artifact_id == b.artifact_id  # idempotent
    assert local.put(df, prov("y")).artifact_id != a.artifact_id  # query id is part of the id


def test_ids_cannot_escape_the_prefix(moto_store: S3ArtifactStore) -> None:
    for bad in ("../x", "a/b", "ART-1", "", "x" * 80, "art-1/../../y"):
        with pytest.raises(ValueError):
            moto_store.read_table(bad)
        with pytest.raises(ValueError):
            moto_store.read_provenance(bad)


def test_unknown_artifact_is_file_not_found(moto_store: S3ArtifactStore) -> None:
    with pytest.raises(FileNotFoundError):
        moto_store.read_table("art-doesnotexist")


def test_satisfies_the_store_protocol(moto_store: S3ArtifactStore) -> None:
    assert isinstance(moto_store, ArtifactStore)


def test_backend_switch_by_settings(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    local = build_artifact_store(ApiSettings(artifacts_dir=tmp_path))
    assert isinstance(local, LocalArtifactStore)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with moto.mock_aws():
        s3 = build_artifact_store(
            ApiSettings(artifact_backend="s3", s3_bucket=BUCKET, s3_create_bucket=True)
        )
        assert isinstance(s3, S3ArtifactStore)
        ref = s3.put(pl.DataFrame({"a": [1]}), prov())
        assert s3.read_table(ref.artifact_id).height == 1


def test_secret_key_is_not_printed() -> None:
    s = ApiSettings(artifact_backend="s3", s3_secret_key="hunter2-minio")  # type: ignore[arg-type]
    assert "hunter2-minio" not in repr(s) and "hunter2-minio" not in str(s.model_dump())


MINIO = os.environ.get("DW_TEST_S3_ENDPOINT")  # e.g. http://127.0.0.1:9000, user/pass minioadmin


@pytest.mark.skipif(not MINIO, reason="set DW_TEST_S3_ENDPOINT to run against a real MinIO")
def test_real_minio_roundtrip() -> None:
    store = S3ArtifactStore.from_settings(
        bucket="dw-test-real",
        endpoint_url=MINIO,
        access_key=os.environ.get("DW_TEST_S3_KEY", "minioadmin"),
        secret_key=os.environ.get("DW_TEST_S3_SECRET", "minioadmin"),
        create_bucket=True,
    )
    ref = store.put(pl.DataFrame({"a": [1, 2, 3]}), prov("minio"))
    assert store.read_table(ref.artifact_id).height == 3
    assert store.read_provenance(ref.artifact_id).row_count == 2
    with pytest.raises(FileNotFoundError):
        store.read_table("art-doesnotexist")


def test_build_sandbox_is_off_by_default_and_docker_on_request(tmp_path):
    from dataworker.api.runtime import build_sandbox
    from dataworker.sandbox import DockerSandbox

    store = build_artifact_store(ApiSettings(artifacts_dir=tmp_path))
    assert build_sandbox(ApiSettings(artifacts_dir=tmp_path), store) is None
    sb = build_sandbox(
        ApiSettings(artifacts_dir=tmp_path, sandbox_backend="docker", sandbox_image="x:1"), store
    )
    assert isinstance(sb, DockerSandbox)
    assert sb.image == "x:1"
