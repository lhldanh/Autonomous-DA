"""``S3ArtifactStore``: the artifact store on any S3-compatible bucket (MinIO, ADA-358).

Same contract as ``LocalArtifactStore``: ids are ``art-`` + 20 hex of a sha256 over the run and the
content, validated against the same strict pattern before they become an object key, and the
provenance JSON is written last so its presence means the artifact is complete. Needs the ``s3``
extra (``boto3``). Credentials come from the caller (settings), never from the model.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import polars as pl

from dataworker.execution.artifacts import _ID, ArtifactRef, Provenance


class S3ArtifactStore:
    def __init__(self, client: Any, bucket: str, *, prefix: str = "artifacts/") -> None:
        if not bucket:
            raise ValueError("bucket is required")
        self._s3 = client
        self.bucket = bucket
        self.prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"

    @classmethod
    def from_settings(
        cls,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region: str = "us-east-1",
        prefix: str = "artifacts/",
        create_bucket: bool = False,
    ) -> S3ArtifactStore:
        try:
            import boto3  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("boto3 is not installed; install the 's3' extra") from exc
        client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            aws_access_key_id=access_key or None,
            aws_secret_access_key=secret_key or None,
            region_name=region,
        )
        if create_bucket:
            try:
                client.head_bucket(Bucket=bucket)
            except Exception:
                client.create_bucket(Bucket=bucket)
        return cls(client, bucket, prefix=prefix)

    def _key(self, artifact_id: str, suffix: str) -> str:
        if not _ID.fullmatch(artifact_id):
            raise ValueError(f"invalid artifact id {artifact_id!r}")
        return f"{self.prefix}{artifact_id}{suffix}"

    def put(self, table: pl.DataFrame, provenance: Provenance) -> ArtifactRef:
        buf = io.BytesIO()
        table.write_parquet(buf)
        data = buf.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        run = f"{provenance.query_id}|{provenance.original_sql_sha256}|{digest}"
        artifact_id = "art-" + hashlib.sha256(run.encode()).hexdigest()[:20]
        self._s3.put_object(Bucket=self.bucket, Key=self._key(artifact_id, ".parquet"), Body=data)
        final = provenance.model_copy(update={"artifact_id": artifact_id, "parquet_sha256": digest})
        self._s3.put_object(
            Bucket=self.bucket,
            Key=self._key(artifact_id, ".json"),
            Body=final.model_dump_json(indent=2).encode(),
        )
        return ArtifactRef(artifact_id=artifact_id, parquet_sha256=digest, size_bytes=len(data))

    def _get(self, key: str) -> bytes:
        try:
            body: bytes = self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self._s3.exceptions.NoSuchKey as exc:
            raise FileNotFoundError(key) from exc
        return body

    def read_table(self, artifact_id: str) -> pl.DataFrame:
        return pl.read_parquet(io.BytesIO(self._get(self._key(artifact_id, ".parquet"))))

    def read_provenance(self, artifact_id: str) -> Provenance:
        return Provenance.model_validate_json(self._get(self._key(artifact_id, ".json")))
