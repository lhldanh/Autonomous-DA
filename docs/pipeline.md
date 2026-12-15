# Pipeline, CLI and demo fixtures

`dataworker/pipeline/` wires the real building blocks into the orchestrator graph
(`docs/orchestrator.md`). `dataworker/cli/` runs it, prints its trace and exports a run as a demo
fixture. Everything external is injected, so the whole path runs offline with fakes
(`tests/pipeline`, `tests/cli`).

## What each phase does (first version)

| Phase | Implementation |
|---|---|
| understand | records the objective (`run_started` event) and notes ambiguous metric terms (semantic layer) as report caveats. Never pauses by itself. |
| clarify | passthrough unless injected (see below) |
| explore | records the tables the connector exposes |
| plan | `Planner` through `make_plan_node` (`docs/planning.md`): first plan and replans, revisions in the `PlanRepository`, schema slice and metric definitions in the prompt |
| execute | for every ready plan step, until none is ready: schema link (`SchemaLinker`, else the whole connector schema as DDL) -> Text-to-SQL prompt with metric definitions and few-shot examples -> `RepairLoop` (`docs/repair-loop.md`) -> `SafeExecutor` -> artifact. Each step ends `done` (artifact id, caveat) or `failed` (reason). |
| verify | evidence check: at least one step has a stored, readable result -> `pass` (missing steps become caveats); none -> `replan` (bounded by the orchestrator's retry budget, then a partial report) |
| report | deterministic markdown from the plan tree and the stored artifacts: findings with result heads, hypotheses and step status, the SQL that ran (as normalized and executed by `SafeExecutor`), caveats |
| partial | the orchestrator's partial report plus the SQL section |

A failed query is data, not an exception: repair gets `repair_attempts` tries, then the step is
`failed`; if no step has a result, verify asks for a replan with the failure reasons.

## `build_pipeline`

```python
from dataworker.pipeline import build_pipeline

pipe = build_pipeline(
    run_id="run_abc",
    connector=connector,  # any Connector
    chat_model_factory=lambda caller: model,  # caller is "plan" or "text2sql"
    artifact_store=LocalArtifactStore(path),
    # optional, all default to in-memory / off:
    plan_repo=...,
    sink=...,
    checkpointer=...,
    budgets=...,
    limits=...,
    linker=...,
    semantic=...,
    fewshot=...,  # Olist context; omit for other datasets
    understand=...,
    clarify=...,  # clarification injection point
    cancel_check=...,
    max_plan_steps=8,
    repair_attempts=3,
)
result = pipe.run("Which order statuses are most common?")  # PipelineResult
```

The graph is built per run: the plan repository and event sink are keyed by run id, and the node
contract carries none. `pipe.run(objective, manager=RunManager(...))` additionally records the run
in `analysis_run` (status, cancel, resume). `pipe.answer(text)` continues a run paused for a
clarification. `PipelineResult.status` is `succeeded`, `partial` or `paused`.

**Clarification.** Pass BOTH `understand` (sets `needs_clarification` / the question, and reads
`state.clarification_answer` on the next pass) and `clarify`. The graph then pauses via
`interrupt()`; the CLI asks on a terminal and exits with code 3 otherwise. Left out, nothing is
asked.

**Events.** Besides `node_start`/`node_end`/`error` from the graph, the run records `llm_call`
(callback on both models, with tokens), `tool_call`/`tool_result` for every `run_sql` attempt
(`step_id`, `attempt`, SQL, status, rows, columns, a 5-row head, artifact id, duration) and
`tool_result` events with a `kind` (`run_started`, `schema_explored`, `plan_saved`,
`repair_attempt`, `verified`, `final_report`). All go through the sink's redaction.

## CLI

```bash
python -m dataworker.cli run "<objective>" [--yes] [--run-id ID] [--json] [--trace] [--artifacts-dir DIR]
python -m dataworker.cli trace <run-id> [-v] [--json]
python -m dataworker.cli trace --fixture demo.json
python -m dataworker.cli export-fixture <run-id> --out demo.json
```

`run` asks for confirmation (it spends tokens) unless `--yes`; without a terminal `--yes` is
required. The report goes to stdout, the status line to stderr (`--json`: one JSON object).
Exit codes: 0 done, 1 failed, 2 usage / not confirmed, 3 clarification pending, 4 partial report.

### First real run (not exercised in CI)

Needs Docker Postgres, the Olist data (`docs/olist.md`), Java 17+ and an OpenAI-compatible key.

```bash
make up && make migrate
uv run python -m dataworker.catalog.olist_loader --data-dir data/olist
uv sync --all-groups --extra spark --extra llm
export LLM_MODEL=<model> LLM_API_KEY=<key>          # optional LLM_BASE_URL
uv run python -m dataworker.cli run "Which product categories had the highest revenue in 2017?" --yes --trace
uv run python -m dataworker.cli trace <run-id>
```

The real runtime (`dataworker/cli/runtime.py`) uses `PostgresEventSink`, `PostgresPlanRepository`,
the Postgres checkpointer, `RunManager`, the read-only Olist JDBC connector (`EVAL_JDBC_*`
overrides as in `docs/eval.md`) and `get_chat_model`. Result artifacts go to `.dataworker/artifacts`.

### Trace

```
 SEQ       T+  PHASE      NODE         EVENT      DUR  STATUS  DETAIL
  12   +0.01s  execute      text2sql   llm        0ms  ok      20 in / 10 out tokens
  13   +0.04s  execute      execute    tool                    run_sql r1.s1 try 1: SELECT ...
  14   +0.04s  execute      execute    result     0ms  error   run_sql validation_failed: ...
  15   +0.04s  execute      repair     result          retry   repair attempt 1: failed (unknown_reference)
```

PHASE is the graph node that was open, NODE the emitter. The printer takes any event list
(in-memory sink, Postgres sink, fixture), re-redacts payloads, and shows them with `-v`.

### Demo fixtures

`export-fixture` writes a versioned JSON file for a replay-only public demo:

```
{"schema": "dataworker.run_fixture", "version": 1,
 "run": {"id", "objective", "outcome", "report_kind", "report_markdown", "report_truncated", "duration_ms"},
 "events": [{"seq", "t_ms", "type", "node", "payload", "payload_truncated",
             "input_tokens", "output_tokens", "duration_ms"}]}
```

Payloads are re-redacted (API keys, tokens, passwords, URL credentials), absolute timestamps are
replaced by offsets from the first event and idempotency keys are dropped. `load_fixture` rejects
unknown versions. SQL result heads are real dataset rows: review a fixture before publishing it
(Olist is CC BY-NC-SA 4.0, see `docs/olist.md`).

## Limits of this first version

- The report is assembled, not written by a model: findings are result summaries, not narrative.
- Verify checks that evidence exists, not that it is right (no claim verifier yet).
- Steps run one at a time (no parallel investigators); the ReAct investigator subgraph
  (`docs/investigator.md`) is not used yet.
- Explore only lists tables; profiling and value probes are not wired.
- Artifacts are local files; a resumed run on another machine would not find them.
