# DataWorker

Autonomous AI data analyst: an orchestrator (LangGraph) delegates hypotheses to investigators that query data with Spark SQL, a verifier checks each claim, and a gated workspace memory improves later runs. Status: early scaffold, nothing here is benchmarked yet.

## Quick start

```bash
make install        # uv sync + pre-commit hooks
make check          # ruff, pyright, pytest
make up             # Postgres + API via Docker Compose
curl localhost:7860/health
```

Requirements: Python 3.12 (managed by uv), Docker. Java 17+ is needed later for Spark.

## Layout

- `dataworker/` core library: `agent`, `text2sql`, `context`, `memory`, `catalog`, `connectors`, `tools`, `sandbox`, `llm`, `artifacts`, `jobs`, `events`
- `apps/api` FastAPI service, `apps/web` React UI (not started)
- `benchmarks/` gold tasks, runners, reports
- `infra/` Compose and Dockerfile
- `docs/` design notes
