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
uv run python -m dataworker.cli answer <run-id> "b"                 # reply to a paused clarification
uv run python -m dataworker.cli trace <run-id>                      # readable event timeline
uv run python -m dataworker.cli export-fixture <run-id> --out demo.json
```

Needs Postgres, the Olist data, Spark (`--extra spark`) and an LLM key (`--extra llm`); the full
first-run recipe is in [docs/pipeline.md](docs/pipeline.md). The test suite runs the same path
offline with fakes.

## Try the console offline

```bash
uv run python -m dataworker.api --demo-fake        # then open http://127.0.0.1:7860/
```

No Postgres, Spark or model key: the real pipeline, run store and HTTP API run over a sqlite table
and a scripted model, so every answer is a scripted sample (not an analysis). Ask "What was the
total revenue in 2017?", answer the clarification, read the report. Details in
[docs/web-ui.md](docs/web-ui.md). With the real runtime, `uvicorn dataworker.api:app` serves the
same console at `/`.

## Layout

- `dataworker/` core library: `agent`, `text2sql`, `context`, `memory`, `catalog`, `connectors`, `tools`, `sandbox`, `llm`, `artifacts`, `jobs`, `events`
- `apps/api` FastAPI service, `apps/web` (placeholder; the static run console lives in `dataworker/web`)
- `benchmarks/` gold tasks, runners, reports
- `infra/` Compose and Dockerfile
- `docs/` design notes
