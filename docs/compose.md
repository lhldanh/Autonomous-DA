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
