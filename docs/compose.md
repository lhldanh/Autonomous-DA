# Docker image and Compose

```bash
docker compose -f infra/compose.yaml up -d --build   # PostgreSQL 16 + the API on :7860
```

| Service | Notes |
|---|---|
| `postgres` | PostgreSQL 16, roles and schema from `infra/sql`, volume `pgdata`, health check `pg_isready` |
| `api` | `infra/Dockerfile`: two stages (build, runtime), Java 17 for Spark, non-root user (uid 10001), health check on `/healthz`, volume `appdata` mounted at `/data` |

`/data` holds `ARTIFACTS_DIR=/data/artifacts` and `DATASOURCES_DIR=/data/datasources`; it survives
a container restart. Ports are `API_PORT` (default 7860) and `POSTGRES_PORT` (default 5433). Use
`-p <name>` to run a second copy next to an existing one.

Checked on arm64 in an isolated project: both services healthy, `java -version` is 17,
PySpark 4.3.0 counts 1000 rows in the container, a file written to `/data` is still there after
`restart`. The code-execution sandbox has its own image (`infra/sandbox/Dockerfile`, see
`sandbox.md`).

## S3-compatible artifact storage (ADA-357)

```bash
docker compose -f infra/compose.yaml -f infra/compose.s3.yaml up -d --build
```

`ARTIFACT_BACKEND=s3` makes the API keep artifacts in a bucket instead of `/data/artifacts`
(`S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_PREFIX`, `S3_REGION`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`,
`S3_CREATE_BUCKET`; the secret key is never printed). `dataworker/execution/s3_store.py` has the
same contract and id scheme as the local store and needs the `s3` extra (included in the image).
The overlay runs SeaweedFS as the S3 server because MinIO no longer publishes public images; any
S3 endpoint works. Checked: 8 tests against moto and a real SeaweedFS, and a put/read round trip
from the API container through the overlay (3 of 3 rows back).

## Langfuse traces (ADA-351)

```bash
docker compose -f infra/compose.yaml -f infra/compose.langfuse.yaml up -d --build
```

Opt-in overlay: self-hosted Langfuse v3 (`langfuse/langfuse` and `langfuse-worker`, pinned
3.227.1) with its own Postgres 16, ClickHouse, Redis and an S3 store (SeaweedFS, as above; a
one-shot `langfuse-s3-init` creates the bucket). All images are pinned, every service has a
health check, and the API waits for `langfuse-web`. Only the UI is published, on
`127.0.0.1:${LANGFUSE_PORT:-3000}`; Langfuse's databases are not published, so nothing clashes
with `POSTGRES_PORT` (5433) or `API_PORT` (7860). The overlay sets `OTEL_ENABLED=1` and the
`LANGFUSE_*` variables on `api`. Credentials are fake local-dev defaults, overridable by env var.
See [observability.md](observability.md) for the variables, spans and the run page link.
