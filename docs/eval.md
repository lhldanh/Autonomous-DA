# Eval: gold task set and runner

The eval comes first: every later component (schema context, agent, verifier, memory) must beat the numbers in `benchmarks/results/`.

## Gold task set (`benchmarks/olist/`)

v0 is t01..t15; v1 (ADA-233) grows it to 43 tasks with harder, more varied ones, see [gold-suite.md](gold-suite.md) for coverage, portable-SQL rules and expected baseline failures.

- `tasks/*.json`: one file per task, validated by `dataworker.eval.tasks.GoldTask`; `task.schema.json` is the generated JSON Schema (a test fails if it is stale).
- Fields: `question`, `categories`, `difficulty`, `reference_sql`, `expected_answer` (scalar or table), `comparison` rules (order sensitivity, column-order sensitivity, float tolerance, case), `expected_evidence` (tables, columns, filters, joins), `ambiguous_metric` / `trap` flags, `alternatives` + `expected_clarification` for ambiguous tasks, `trap_description`, `notes`, and `dataset.counts_sha256` (hash of `infra/olist_expected_counts.json`, the dataset version).
- Reference SQL is the portable subset: it runs unchanged on PostgreSQL (with `search_path=olist`) and as Spark SQL through the connector, which registers tables under their bare names.
- Execution accuracy compares the result set only; column names never matter. An ambiguous task credits a result matching any accepted interpretation and reports which one matched.

Maintain answers: `uv run python -m dataworker.eval.gold fill` runs every reference SQL against the real database (read-only role) and rewrites the answers; review the diff. Every answer is independently re-derived with polars from the raw CSVs in `tests/eval/crosschecks.py` (integration tests, need Postgres with Olist and `data/olist` or `DW_OLIST_DATA_DIR`).

## Runner

```bash
uv run python -m dataworker.eval --solver naive --runs 3     # or: make eval
```

Needs Postgres with Olist loaded, Java 17 (`JAVA_HOME`) and `.env` with `LLM_MODEL`/`LLM_API_KEY`. Generated SQL runs through `SparkJdbcConnector` as `analyst_ro` (`EVAL_JDBC_URL`, `EVAL_JDBC_USER`, `EVAL_JDBC_PASSWORD` override the dev defaults). Per-run records go to `benchmarks/results/<name>.jsonl` (git-ignored); `<name>.json` and `<name>.md` hold the summary. Only `baseline_v0.{md,json}` are committed.

New solvers implement `dataworker.eval.solvers.Solver` (`solve(task, run_id) -> SolverOutput` with SQL or a direct answer) and are registered in `dataworker.eval.cli.build_solver`.
