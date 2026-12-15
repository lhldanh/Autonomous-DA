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

## Run an analysis

```bash
uv run python -m dataworker.cli run "<objective>" --yes --trace    # objective -> markdown report
uv run python -m dataworker.cli trace <run-id>                      # readable event timeline
uv run python -m dataworker.cli export-fixture <run-id> --out demo.json
```

Needs Postgres, the Olist data, Spark (`--extra spark`) and an LLM key (`--extra llm`); the full
first-run recipe is in [docs/pipeline.md](docs/pipeline.md). The test suite runs the same path
offline with fakes.

## Layout

- `dataworker/` core library: `agent`, `text2sql`, `context`, `memory`, `catalog`, `connectors`, `tools`, `sandbox`, `llm`, `artifacts`, `jobs`, `events`
- `apps/api` FastAPI service, `apps/web` React UI (not started)
- `benchmarks/` gold tasks, runners, reports
- `infra/` Compose and Dockerfile
- `docs/` design notes
