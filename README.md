# DataWorker

DataWorker is an autonomous data analyst. You give it an objective in plain language ("Which product
categories had the highest revenue in 2017?"); it plans, writes read-only Spark SQL against a
connector (Parquet/CSV files or PostgreSQL over JDBC), executes it under limits, checks the result
and writes a markdown report whose SQL and figures trace back to stored result artifacts. The core
is an orchestrator (LangGraph) with deterministic phases; investigators, a verifier and a gated
workspace memory are layered on top. It is a learning project, not a product: several of those
layers are implemented and tested but not yet wired into the default run path. The honest
capability-by-capability table is [docs/status.md](docs/status.md).

## 90-second demo (offline)

No Postgres, Spark, Java or model key needed. The command runs the real pipeline, run store, HTTP
API and event stream over a sqlite table and a scripted model, so every answer is a scripted
sample, not an analysis.

```bash
uv sync --all-groups
uv run python -m dataworker.api --demo-fake
```

(The console is a Vite + React app, served from `web/dist`: build it once with
`npm --prefix web ci && npm --prefix web run build`; without a build the API still runs and logs a
warning.) Then open <http://127.0.0.1:7860/>, ask "What was the total revenue in 2017?", answer the
clarification and read the report. Health check: `curl http://127.0.0.1:7860/healthz`.

Console development with nothing to start (a scripted fake backend inside the page):
`npm --prefix web run dev`, then open <http://localhost:5173/?mock=1>
(`&seed=fanout` shows the parallel-investigator Trace tab and charts). Details:
[docs/web-ui.md](docs/web-ui.md).

The public demo is replay-only: `DEMO_REPLAY_ONLY=1 uv run uvicorn dataworker.api:app --port 7860`
serves curated recorded runs from `demo/fixtures/` and never starts a model, Spark or Postgres
([docs/replay.md](docs/replay.md)).

## Prerequisites (real runs)

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12).
- Java 17 for Spark (`JAVA_HOME` set).
- PostgreSQL holding the Olist dataset: either Docker Compose (`make up`, Postgres 16 on port 5433)
  or a native PostgreSQL (CI uses 16; 15 should work but is not tested here). With a native server,
  create a `dataworker` database and run `infra/sql/00_roles.sql` once with `psql`, then point
  `DATABASE_URL` at it.
- An OpenAI (or OpenAI-compatible) API key.
- The Olist CSVs from Kaggle in `data/olist/` (manual download, licence CC BY-NC-SA 4.0, see
  [docs/olist.md](docs/olist.md)).

## Quickstart with a real model

```bash
cp .env.example .env            # then set LLM_MODEL and LLM_API_KEY in .env (see below)
uv sync --all-groups --extra spark --extra llm
make up                         # Postgres via Docker Compose (or use your own Postgres)
make migrate                    # alembic upgrade head
uv run python -m dataworker.catalog.olist_loader --data-dir data/olist
uv run python -m dataworker.cli run "Which product categories had the highest revenue in 2017?" --yes --trace
```

Settings are read from the environment or `.env`; names only (see `.env.example`):

| Variable | Meaning |
|---|---|
| `LLM_MODEL` | model name (required) |
| `LLM_API_KEY` | API key (required) |
| `LLM_BASE_URL` | optional OpenAI-compatible endpoint; empty means api.openai.com |
| `LLM_MAX_ATTEMPTS`, `LLM_TIMEOUT_S` | retry and per-call timeout |
| `DATABASE_URL` | SQLAlchemy URL of the metadata/Olist Postgres |
| `EVAL_JDBC_URL`, `EVAL_JDBC_USER`, `EVAL_JDBC_PASSWORD` | override the dev JDBC defaults of the read-only connector |

The HTTP API and console on the real runtime: `uv run uvicorn dataworker.api:app --port 7860`
(configuration table in [docs/api.md](docs/api.md)). The first-run recipe, including the CLI exit
codes, is in [docs/pipeline.md](docs/pipeline.md).

## CLI

```bash
uv run python -m dataworker.cli run "<objective>" --yes --trace   # objective -> markdown report
uv run python -m dataworker.cli answer <run-id> "b"                # reply to a paused clarification
uv run python -m dataworker.cli trace <run-id> -v                  # event timeline
uv run python -m dataworker.cli export-fixture <run-id> --out demo.json   # replay fixture
```

## Evaluation

The gold set is 43 Olist tasks (`benchmarks/olist/tasks/`, v0 = t01..t15, v1 adds t16..t43), scored
by execution accuracy against reference answers ([docs/eval.md](docs/eval.md),
[docs/gold-suite.md](docs/gold-suite.md)). Needs Postgres with Olist, Java 17 and the LLM settings.

```bash
uv run python -m dataworker.eval --solver naive --runs 3        # or: make eval
uv run python -m dataworker.eval --solver pipeline --runs 3 --seed 0
uv run python -m dataworker.eval compare a.json b.json          # offline, McNemar + paired bootstrap
```

Recorded baseline (the only committed result, `benchmarks/results/baseline_v0.md`): naive
single-prompt solver, 15 tasks x 3 runs, execution accuracy 93.3% (42/45). The single failing task
is t12 (total revenue 2017, an ambiguous metric), 0/3. It was recorded on the v0 set, not the 43
task set, and no pipeline-solver result is committed yet.

## Architecture

```mermaid
flowchart LR
    U[objective] --> UN[understand / clarify]
    UN --> PL[plan]
    PL --> EX[execute: text2sql, repair, SafeExecutor]
    EX --> VE[verify L1 / L2 / L3]
    VE -->|retry or replan| PL
    VE --> RE[report]
    EX --> DB[(Spark: files / JDBC, read-only)]
```

How the phases, agent roles, `PIPELINE_*` flags and run events fit together is in
[docs/core-agent.md](docs/core-agent.md). The full data-flow diagram and a description of each
component are in [docs/architecture.md](docs/architecture.md); the map of all design notes is
[docs/index.md](docs/index.md).

## Project layout

```text
dataworker/
  connectors/     Spark connectors (files, JDBC), SQL guard
  sql/            AST validator          execution/   SafeExecutor, artifacts, cost gate
  llm/            chat model wrapper, usage, retry, call queue
  orchestrator/   LangGraph phases, budgets, fan-out (opt-in)
  pipeline/       build_pipeline: wires the default single-agent run
  planning/       plan tree, planner, replan     clarify/   clarification flow
  text2sql/       schema linking (v1, v2), semantic layer, few-shot, prompts
  context/        context builder and compaction  repair/    SQL repair loop
  investigator/   ReAct subgraph, findings ledger  agents/   agent_run tree, briefs
  verification/   L1 checks, L2 critic, L3 audit  memory/    gated workspace memory, reflect
  tools/          registry, PolicyGateway          sandbox/   Python sandbox backends
  stats/ catalog/ statistics tools, profiling, Olist loader
  events/ runs/ db/  event sink, run manager, checkpoints, ORM
  api/ cli/       FastAPI + SSE, CLI
  replay/         replay-only demo engine         eval/      harness, solvers, statistics
apps/api          container entrypoint            web/       run console (Vite + React + TypeScript)
benchmarks/       gold tasks and committed results   demo/fixtures/  recorded runs
infra/            Compose, Dockerfile, SQL roles and schema
migrations/       Alembic                          tests/     mirrors dataworker/
docs/             design notes (start at docs/index.md)
```

## Design decisions

- **Spark is the only analytics engine**, behind a `Connector` interface (files and JDBC), so the
  agent writes one dialect (Spark SQL).
- **Connectors are read-only by construction.** There is no write path; results become Parquet
  artifacts written by trusted code. Four layers of defence, only the DB role being a true
  boundary ([docs/sql-safety.md](docs/sql-safety.md)).
- **Replay-only public demo.** Live Spark and model runs stay local; the hosted demo replays
  curated recordings with guardrails.
- **OpenAI only** (or an OpenAI-compatible endpoint) through one wrapper (`dataworker/llm`);
  no provider abstraction beyond that.
- **LangGraph orchestrator with deterministic phases**; LLM calls are inside phases, control flow
  and budgets are code. Our own tables are the source of truth for traces and replay; the
  checkpointer is only for resume.
- **Evaluation first**: the harness predates the agent and every change is judged on it.

## Testing and CI

```bash
make check                              # ruff, pyright, pytest -m "not integration"
uv run pytest -m "not integration"      # offline, fakes only
uv run pytest -m "integration and not olist"   # Spark + JDBC, needs Java 17 and Postgres
```

Markers: `integration` (Postgres or Spark) and `olist` (full dataset, local only; CI excludes it).
GitHub Actions (`.github/workflows/ci.yml`) runs three jobs: `check` (ruff, format check, pyright,
pytest with a Postgres 16 service), `integration` (Spark and JDBC contract tests, fails if any test
is skipped) and `docker` (image build, no push).

## Limitations and known gaps

Taken from [docs/status.md](docs/status.md), which has the full table:

- The default pipeline is single-agent. Parallel fan-out, the investigator subgraph, the tool
  gateway, the Python sandbox, the LLM call queue and the scan budget exist as tested modules but
  are not wired into `build_pipeline` or the API/CLI runtimes.
- The L2 critic, memory retrieval and the Reflect phase are off by default and not enabled by the
  runtimes; only L1 checks and the L3 report audit run by default.
- Nothing beyond the naive baseline on the 15-task v0 set has been benchmarked on a real model; the
  pipeline was run on a real model and Spark by hand, not as a recorded benchmark.
- The report is assembled from results, not written by a model.
- The only sandbox backend is a local process (no real security boundary); Docker is planned.
- Olist-specific descriptions and metric definitions; another dataset needs its own.

## Security

Model-written SQL and code are untrusted. See [docs/sql-safety.md](docs/sql-safety.md) (SQL),
[docs/sandbox.md](docs/sandbox.md) (code execution threat model), [docs/tools.md](docs/tools.md)
(policy gateway) and the memory threat model in [docs/memory.md](docs/memory.md). Do not commit
`.env` or real keys.

## Licence

MIT, see [LICENSE](LICENSE). The Olist dataset is CC BY-NC-SA 4.0 and is not redistributed here
([docs/olist.md](docs/olist.md)).
