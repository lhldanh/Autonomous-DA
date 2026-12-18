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
    config=None,  # PipelineConfig: fan-out, toolset, budgets, cache, queue, memory, reflect (below)
    agent_repo=None,  # AgentRunRepository for the fan-out's agent_run rows (in memory by default)
    sandbox=None,  # Sandbox backing the execute_python tool of the toolset (none: "unavailable")
    llm_queue=None,  # LlmCallQueue shared by the run's models (default: the process-wide one)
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
flow yet. With `clarification=True, interactive=True` and `orchestrator_tools`, a question the
orchestrator agent asks during Execute pauses the graph the same way (after its running
investigators settle) and `pipe.answer(text)` resumes Execute with the answer in the `Clarifications`
section, without re-running done steps; a non-interactive run records the question as an
assumption and goes on (`docs/orchestrator-fanout.md`, "Clarification during Execute").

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

## Pipeline configuration (`PipelineConfig`) and what is wired

`dataworker/pipeline/config.py`. One pydantic settings object holds the switches of the optional
modules. It can be built in code (`PipelineConfig(fanout=True)`), from `PIPELINE_*` environment
variables (`PIPELINE_FANOUT=1`; explicit arguments win over the environment), or with
`PipelineConfig.from_settings(settings)`, which takes the LLM queue limits from the process
settings (`LLM_MAX_CONCURRENCY`, `LLM_REQUESTS_PER_MINUTE`, ...). `build_pipeline(config=None)` uses
`PipelineConfig()`. Both real runtimes (`dataworker/cli/runtime.py`, `dataworker/api/runtime.py`)
build theirs with `from_settings`, so the environment and the CLI flags below reach them.

Defaults are safe: protective limits are on, anything that spends more LLM calls or needs a model
that calls tools is off.

| Field (`PIPELINE_<NAME>`) | Default | CLI flag | What it does |
|---|---|---|---|
| `fanout` | **off** | `--fanout` / `--no-fanout` | Execute phase runs one investigator per ready plan step instead of the sequential SQL loop |
| `max_parallel_investigators` | 3 | `--max-parallel N` | thread-pool size of the fan-out (also `max_investigators_per_wave`, `investigator_timeout_s`) |
| `orchestrator_tools` / `orchestrator_max_turns` | **off** / 12 | env only (`PIPELINE_ORCHESTRATOR_TOOLS`, `PIPELINE_ORCHESTRATOR_MAX_TURNS`) | with `fanout`, an orchestrator agent (caller `orchestrator`) spawns, collects and cancels investigators through four dispatch tools instead of the fixed waves; a failed or capped loop falls back to the waves (`docs/orchestrator-fanout.md`) |
| `investigator_resume` | **off** | env only (`PIPELINE_INVESTIGATOR_RESUME`) | with `fanout`, investigators are compiled with the run's checkpointer on a thread per agent run, so a resumed Execute continues an interrupted investigator from its last node (step / token counters included) instead of restarting it (`docs/orchestrator-fanout.md`, Resume) |
| `max_sql_calls` | 12 (on) | `--max-sql-calls N` | data queries (`execute_sql`, `sample_table`, `count_rows_where`, `distinct_values`) per investigator; 0 = no cap |
| `shared_cache` | on (fan-out only) | `--cache` / `--no-cache` | identical SQL of one run runs and is stored once (below) |
| `tool_retrieval` / `tool_retrieval_k` | off / 8 | env only (`PIPELINE_TOOL_RETRIEVAL`, `PIPELINE_TOOL_RETRIEVAL_K`) | investigators see allowlist ∩ top-K tools for their task plus `record_finding` (see docs/tools.md) |
| `stuck_detection` | **off** | env only (`PIPELINE_STUCK_DETECTION`) | investigators that repeat a call, repeat an error class, oscillate or make no progress get a corrective hint, then lose the repeating tool for a turn, then stop as `stuck` (`budget_exhausted`, an inconclusive finding with the pattern as caveat); the orchestrator status block counts stuck investigators (`docs/investigator.md`) |
| `scratchpad` | **off** | env only (`PIPELINE_SCRATCHPAD`) | investigators get a `note` tool (Execute only) and a bounded scratchpad of typed working notes, pinned into their context and never digested by history compaction; not memory, dropped with the agent run (`docs/investigator.md`) |
| `toolset` | on (fan-out only) | `--toolset` / `--no-toolset` | investigators get `build_registry`'s 27 tools and per-tool call budgets; off: the 5-tool minimal registry |
| `scan_budget_bytes` | 50 GiB (on) | `--scan-budget-gib G` | estimated scan per run for investigator SQL (`ScanBudgetHook`; per query at most 10 GiB); 0 = off |
| `max_cost_usd` | none (off) | `--max-cost-usd USD`, `PIPELINE_MAX_COST_USD` | dollar budget for the run, priced per model with the `PriceTable`; `BudgetConfig.max_cost_usd` (API `options.max_cost_usd`) wins over it. Exhaustion ends in the partial report, reason `cost_budget_exhausted`. A model with no price makes the cost unknown and only tokens are enforced (`cost_unpriced` event). See docs/llm-queue-and-cost.md |
| `llm_max_concurrency` | 4 (on) | `--llm-concurrency N` | in-flight provider requests through one shared `LlmCallQueue`; 0 = no queue (also `llm_requests_per_minute`, `llm_tokens_per_minute`, `llm_queue_max_wait_s`) |
| `memory` | **off** | `--memory` / `--no-memory` | builds a default in-memory `MemoryManager` when `memory=` is not passed |
| `brief_memory` / `brief_memory_tokens` / `brief_schema_tokens` | off / 600 / 2000 | env only (`PIPELINE_BRIEF_MEMORY`, ...) | approved memories in each investigator brief (needs `memory`); such an investigator loses `recall_memory`; schema slice budget of the brief (docs/agent-runs.md) |
| `reflect` | **off** | `--reflect` / `--no-reflect` | builds a `Reflector` (one LLM call, caller label `reflect`) when `reflect=` is not passed |
| `synthesis` | **off** | `--synthesis` / `--no-synthesis` | a grounded `## Answer` (answer, key points with finding ids, limits, confidence) on top of the final and partial reports: one LLM call after the final verify (caller `synthesizer`, orchestrator tier), every number checked against the findings, a template summary from the findings' claims on any failure (docs/synthesis.md) |
| `verifier_agent` | off | `--verifier-agent` | builds the isolated verifier agent (model caller `verifier`); a contradicted claim triggers a replan (docs/verification.md) |
| `plan_critique` / `plan_critique_rounds` | **off** / 1 | env only (`PIPELINE_PLAN_CRITIQUE`, `PIPELINE_PLAN_CRITIQUE_ROUNDS`) | critiques the first plan between Plan and Execute: deterministic checks, then an LLM critic (caller `plan_critic`, planner tier); `revise` sends the issues back to the planner (trigger `plan_critique`, a new plan revision), at most ROUNDS times, outside the replan budget; a failing critic never stops the run (docs/planning.md) |
| `critic` | off | `--critic` | builds the L2 `LlmCritic` (caller `critic`) when `critic=` is not passed |
| `verify_step` / `verify_finding` / `verify_report` | on | `--no-verify-step` ... | verification levels for ablation: L1 checks, critic + verifier, L3 report audit; a skipped level emits a `verification_skipped` event |

Objects passed to `build_pipeline` (`memory=`, `reflect=`, `ledger=`, ...) always win; the flags only
decide whether to build a default one. The CLI and API runtimes pass a Postgres-backed manager
when `memory` or `reflect` is on (workspace `olist`). With an explicit `config`, each run records a
`pipeline_configured` event with the effective switches (no secrets).

What the config switches on, and what stays a separate decision:

| Module | State after this change |
|---|---|
| LLM call queue (ADA-195) | **on by default** for every `ManagedChatModel` (both runtimes); `build_pipeline` routes the factory's models through it; a cancelled run drops its waiting calls |
| Scan budget (ADA-166) | on by default **on the gateway path** (fan-out investigators). The single-agent path keeps the executor's `CostGate` (still not passed by default). Cache hits are charged like misses (conservative) |
| `max_sql_calls` (ADA-191) | enforced in the investigator (`InvestigatorConfig.max_sql_calls`, a gateway hook), so it also holds outside the fan-out; `InvestigatorResult.sql_calls` and `agent_run.usage.sql_calls` report it |
| Per-tool call budgets | `toolset.TOOL_CALL_LIMITS` apply per investigator (own `RunContext`) and across the run's investigators (`RunCallBudgetHook`) |
| Fan-out (ADA-183/187/191) | **opt-in** (`fanout`); single-agent stays the default |
| Orchestrator agent | **opt-in** (`orchestrator_tools`, needs `fanout`); the deterministic wave scheduler stays the default |
| Toolset registry (ADA-150) | used by fan-out investigators (`build_registry` per investigator, `record_finding` into the investigator's private ledger). `execute_python` answers "unavailable" unless `sandbox=` is passed; neither runtime passes one |
| Memory, Reflect | **opt-in** (`memory`, `reflect`) |
| Verification | L1, L3 on by default, L2 only with `critic=` / `critic`; each level has an ablation flag; the verifier agent is opt-in (`verifier_agent`) |

### Fan-out in the pipeline (ADA-191)

With `fanout=True` the orchestrator graph is built with `FanOut(...).nodes(nodes)`
(`docs/orchestrator-fanout.md`): Execute runs the ready steps as investigators on a bounded pool;
Verify is wrapped so failed steps are retried or replanned. Everything downstream (verify, report,
partial report, reflect) is the pipeline's own and unchanged, including the L1/L3 checks of
investigator findings and the report's step table built from the plan and the stored artifacts.

- The investigator model is `chat_model_factory("investigator")` and must support tool calls
  (`bind_tools`). The factory is called with the labels `plan`, `text2sql`, `investigator` and
  (with `reflect`) `reflect`.
- Each investigator gets its own registry, gateway, `RunContext` and cancel check (the agent's stop
  event). Tool-call ids are prefixed with the agent run id so two investigators whose model both
  says `call_0` do not overwrite each other's events or collide on finding ids.
- Budgets in aggregate: sub-budgets are carved from the run budget (25% stays reserved for verify,
  report and reflect); investigators that cannot be paid for do not start, and the report lists
  those steps as "not executed". A budget too small for any investigator ends in the partial
  report.
- Failure isolation: an investigator that raises, times out or exhausts its caps fails only its
  step; siblings keep their findings. A failed step is retried (`max_step_attempts`), then
  replanned or reported as failed.
- Cancellation: `cancel_check` stops running investigators at their next node, queued ones never
  start, their steps return to `pending`, the orchestrator agent run is `cancelled`, the run's
  waiting LLM calls are dropped, and `pipe.run` raises `RunCancelled` (`RunManager` records it).

### Shared SQL cache (ADA-191)

`dataworker/execution/cache.py`. With `fanout` and `shared_cache`, the run's `SafeExecutor` has a
`SqlResultCache`: the key is the workspace/run scope, the connector fingerprint, the validated
normalized SQL and the effective row cap and head size, so two spellings of one query share an
entry and a preview or a different cap does not. Identical concurrent queries are single-flight:
the connector runs the query once and the artifact store writes it once; the others wait and get
the same `ExecutionResult` (same artifact id). A failed or cancelled query is not cached and a
waiter retries it as the new leader (the error is not shared). A waiter never waits longer than
`wait_timeout_s` (60 s): then it runs its own copy. A waiter whose cancel token is set stops waiting
(`Cancelled`) and the leader is not affected. The data fingerprint is part of the key, so a query
asked after the source files changed never joins a flight on the old data, and a flight is removed
the moment it ends (no per-key state leaks). Every answer taken from the cache emits a
`sql_cache_hit` event with `coalesced` (true: it waited for a concurrent identical query). The
cache belongs to one run of one workspace and its scope is part of every key, so it never
serves another run or workspace; at most 256 entries (LRU). It is off on the single-agent path: a
cache hit would give two plan steps the same artifact id, which that path uses as the finding id.
Two steps with identical SQL in a fan-out run share an artifact; verification feedback for it goes
to the last of those steps.

### Single vs fan-out, side by side (ADA-202)

```bash
python -m dataworker.eval.compare_modes --llm-latency-ms 50 --query-latency-ms 100 --runs 2
python -m dataworker.eval.compare_modes --real --tasks 't01*' 't05*' --runs 3 --price-in 0.15 --price-out 0.6
```

Runs the same tasks through the pipeline with `fanout=False` and `fanout=True` and prints accuracy,
LLM calls, tokens, wall time, cost and whether both modes returned the same table
(`--json PATH` also writes it). Offline (default) it uses a scripted model and a sqlite connector
with simulated latency: it shows the pipeline's concurrency and bookkeeping, not model quality.
Example, 4 independent steps per task, 50 ms per LLM call and 100 ms per query, 4 workers: fan-out
is about 1.5x faster, makes 13 instead of 5 LLM calls per task and reads about 2.6x the input tokens
(each investigator re-reads its brief and the tool schemas). `--real` needs the environment of the
first real run below and costs tokens; it has not been run in CI or by the author.

## CLI

```bash
python -m dataworker.cli run "<objective>" [--yes] [--run-id ID] [--json] [--trace] [--artifacts-dir DIR]
    [--fanout] [--max-parallel N] [--max-sql-calls N] [--no-cache] [--no-toolset]
    [--scan-budget-gib G] [--llm-concurrency N] [--memory] [--reflect]   # see the config table
    [--dataset {olist,nyc_taxi}] [--data-root PATH]                       # data source, below
python -m dataworker.cli answer <run-id> <text> [--dataset ...] [--data-root PATH]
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

### Data source: `--dataset` and `--data-root`

`--dataset {olist,nyc_taxi}` (env `DATAWORKER_DATASET`, default `olist`) picks the connector,
catalog descriptions, semantic layer, few-shot examples and memory workspace for `run` and
`answer` (use the same dataset when answering a paused run). `--data-root PATH` (env
`NYC_TAXI_ROOT`, default `data/nyc_taxi/trips`) is the prepared taxi table. With `nyc_taxi` the
scan budget defaults to 8 GiB instead of 50 GiB unless `--scan-budget-gib` or
`PIPELINE_SCAN_BUDGET_BYTES` is given; see `docs/nyc-taxi.md`, Running the agent on it.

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
- By default steps run one at a time. Fan-out (`PipelineConfig.fanout`) runs them as parallel
  ReAct investigators (`docs/investigator.md`); it is opt-in and, like the real LLM and Spark
  paths, has only been exercised offline with scripted models.
- Explore only lists tables; profiling and value probes are not wired.
- Artifacts are local files; a resumed run on another machine would not find them.
