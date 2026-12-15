# Pipeline, CLI and demo fixtures

`dataworker/pipeline/` wires the real building blocks into the orchestrator graph
(`docs/orchestrator.md`). `dataworker/cli/` runs it, prints its trace and exports a run as a demo
fixture. Everything external is injected, so the whole path runs offline with fakes
(`tests/pipeline`, `tests/cli`).

## What each phase does (first version)

| Phase | Implementation |
|---|---|
| understand | records the objective (`run_started` event) and notes ambiguous metric terms (semantic layer) as report caveats. With `clarification=True` it is wrapped by `ClarificationFlow` (see below). |
| clarify | passthrough unless `clarification=True` or injected (see below) |
| explore | records the tables the connector exposes |
| plan | `Planner` through `make_plan_node` (`docs/planning.md`): first plan and replans, revisions in the `PlanRepository`, schema slice and metric definitions in the prompt; with clarification it gets the clarified objective and the pinned definitions |
| execute | for every ready plan step, until none is ready: schema link (`SchemaLinker`, else the whole connector schema as DDL) -> Text-to-SQL prompt with metric definitions and few-shot examples -> `RepairLoop` (`docs/repair-loop.md`) -> `SafeExecutor` -> artifact. Each step ends `done` (artifact id, caveat) or `failed` (reason). Each `done` step records a finding (`FindingRef` in state, `Finding` in the ledger) whose claim is `<description>: <compact result>`: row count, column names and up to 5 rows with formatted numbers (see "Findings and numbers"). |
| verify | `make_verify_node` (`docs/verification.md`): L1 deterministic checks on every new finding, L2 critic only if one is injected. Verdict `pass` (warnings become step caveats); a fixable failure (empty or truncated result, wrong period, claimed number missing, ...) -> `retry_execute`: the rejected step goes back to `pending` and the next Execute re-runs it with the reason in the SQL prompt; a refuted/fan-out finding -> `replan` (step `rejected`, the planner is told why). No finding at all, or nothing left to re-run -> `replan`. All bounded by the orchestrator's retry budget, then a partial report. |
| report | deterministic markdown from the plan tree and the stored artifacts: findings with a "Key results" table per step (head of the artifact), hypotheses and step status, the SQL that ran (as normalized and executed by `SafeExecutor`), caveats, run info. Then `audit_report` (L3) over the findings: unsupported figures are appended as caveats and a `claim coverage` line goes in the Run section. |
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
    clarification=False,  # True: wire ClarificationFlow (below)
    interactive=True,  # with clarification: False never pauses, applies defaults
    clarify_defaults=None,  # {"revenue": "payment_value"} overrides the layer's default
    clarify_model=None,  # optional LLM ambiguity check
    critic=None,  # LlmCritic: L2 verification (off by default)
    check_config=None,  # verification thresholds
    ledger=None,  # FindingsLedger (in memory by default)
    memory=None,  # MemoryManager: approved workspace memory in the prompts (docs/reflect.md)
    memory_workspace_id="default",
    memory_budget_tokens=500,
    reflect=None,  # reflect_factory(Reflector, workspace_id): fills the Reflect phase
)
result = pipe.run("Which order statuses are most common?")  # PipelineResult
```

The graph is built per run: the plan repository and event sink are keyed by run id, and the node
contract carries none. `pipe.run(objective, manager=RunManager(...))` additionally records the run
in `analysis_run` (status, cancel, resume). `pipe.answer(text)` continues a run paused for a
clarification. `PipelineResult.status` is `succeeded`, `partial` or `paused`.

**Clarification.** Off by default (ambiguous terms are only report caveats). `clarification=True`
wires `dataworker.clarify.ClarificationFlow` (`docs/clarification.md`) over the pipeline's
understand node and the graph's pause node. Interactive (`interactive=True`): an ambiguous term
(for example "revenue") pauses the run with structured options, `pipe.answer(text)` resumes it
(the CLI asks on a terminal and exits with code 3 otherwise). Non-interactive
(`interactive=False`, what `--yes` should map to): it never pauses; each term's default is applied
and reported as a caveat ("Assumed revenue = revenue_incl_freight because the question was not
answered."). The default of a term is, in order: `clarify_defaults[term]`, the `default` field of
the term in `dataworker/text2sql/data/metrics.json` (revenue -> `revenue_incl_freight`, which is
what gold task t12 counts), the first candidate. The resolved `ClarifiedObjective` (objective plus
a "Clarifications" block, and the pinned metric definitions) replaces the raw objective in the
planner prompt and in every Text-to-SQL prompt. The lower-level `understand` / `clarify`
injection points still work and take precedence over the flow. The CLI runtime does not enable the
flow yet.

**Verification.** L1 always runs. Pass `critic=LlmCritic(model)` to add the L2 critic. Findings
are written to the `ledger` by Execute with the artifact id as finding id and evidence, which is
what `make_verify_node` reads. Verification warnings (for example an aggregate over a join) are
attached to the step and show up in the report's caveats. The simple "any step has a result" check
is gone: a step whose result is empty or contradicts its own claim is now retried.

**Findings and numbers.** The finding claim (at most 300 characters, so it is bounded in state
and ledger) reads `Count orders: 3 rows [status, n]: (delivered, 3); (shipped, 1); (canceled, 1)`:
numbers use thousands separators and 2 decimals (4 below 1), rows are dropped whole when the cap
is reached. The report prints the same values in a "Key results" table from the artifact head, so
the findings quote real figures and the audit can trace each one.

**Events.** Besides `node_start`/`node_end`/`error` from the graph, the run records `llm_call`
(callback on both models, with tokens), `tool_call`/`tool_result` for every `run_sql` attempt
(`step_id`, `attempt`, SQL, status, rows, columns, a 5-row head, artifact id, duration) and
`tool_result` events with a `kind` (`run_started`, `schema_explored`, `plan_saved`,
`repair_attempt`, `verified`, `final_report`, and with clarification `clarification_*` checkpoints). All go through the sink's redaction.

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
- Verification is L1 (deterministic) plus an optional L2 critic that nothing enables by default; the L3 audit checks that quoted figures exist in the stored results, not that the interpretation is right. A claim built from a step description with a number and a text-only result can fail L1 ("no claimed number appears").
- The Run section lists the latency of every LLM call. In the first real run the planner call took ~129 s: the factory's `LLM_TIMEOUT_S` is 60 s and a timeout is retried by `ManagedChatModel`, so a slow model costs one timeout plus a backoff before the successful attempt; raise `LLM_TIMEOUT_S` (or lower the model's reasoning effort) rather than the prompt, which is already capped (schema 6,000 chars, metrics 3,000).
- Steps run one at a time (no parallel investigators); the ReAct investigator subgraph
  (`docs/investigator.md`) is not used yet.
- Explore only lists tables; profiling and value probes are not wired.
- Artifacts are local files; a resumed run on another machine would not find them.
