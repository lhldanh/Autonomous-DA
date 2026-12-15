# Agent runs and investigator briefs

Implements ADA-176 (agent_run tree, event tagging) and ADA-179 (brief template, context for
investigators). Code: `dataworker/agents/`, `dataworker/events/tagging.py`, migration
`migrations/versions/0003_agent_runs.py`.

## `app.agent_run` (migration 0003)

One row per agent invocation inside a run; the parent id makes the tree
(orchestrator -> investigators -> ...).

| column | notes |
| --- | --- |
| `id` | primary key, up to 64 chars; use `agent_run_id(run_id, parent, key)` for a stable one |
| `run_id` | FK `analysis_run`, cascade |
| `parent_agent_run_id` | self FK, nullable (root), cascade |
| `role` | `orchestrator, investigator, verifier, planner, critic` (VARCHAR + CHECK) |
| `status` | `pending, running, succeeded, failed, cancelled, budget_exhausted` |
| `brief` | JSONB, at most 16 KiB (a larger brief is refused, never truncated) |
| `max_tokens, max_steps, max_sql_calls` | budget, NULL = no cap |
| `tokens_used, steps_used, sql_calls_used` | usage |
| `created_at, started_at, finished_at` | timestamps |
| `result_summary, findings_count, error` | what it returned (summary clipped to 2000 chars) |

Allowed status changes: `pending -> running | cancelled`, `running -> any terminal status`;
terminal is final (`IllegalAgentTransition`). `budget_exhausted` means "returned what it had":
the run carries on, per the plan ("inconclusive instead of failing the run").

`AgentRunRepository` (protocol) has `PostgresAgentRunRepository` and
`InMemoryAgentRunRepository`, covered by one contract test (`tests/agents/`). `create` is
idempotent on `id`, so a child started again after a resume returns the same row.
Queries: `children(parent_id)`, `list(run_id)`, `tree(run_id)` (nested `AgentNode`, creation order).
`finish_from_result(repo, id, InvestigatorResult)` maps the stop reason to a status.

`GraphState` is unchanged: only ids ever travel through it; briefs and results live in this table.

## Event tagging

`app.run_event.agent_run_id` is a nullable FK (`ON DELETE SET NULL`) with index
`(run_id, agent_run_id, seq)`. It is additive: `(run_id, seq)` ordering, `last_seq`, and the
unique `(run_id, idempotency_key)` are untouched, so one run still has a single gapless sequence
across all agents. `NULL` means "the run itself". Existing rows stay `NULL`; downgrade drops only
the column and the table.

Tagging: `emit(..., agent_run_id=None)` on both sinks; when omitted the sink uses the ambient
`events.agent_scope(agent_run_id)` (a contextvar), so nodes, callback handlers and the policy
gateway of a subgraph are tagged without knowing about agent runs. An explicit argument wins.
`Investigator.run(..., agent_run_id=...)` opens that scope. `EventRecord.agent_run_id` and
`list_events(run_id, agent_run_id=...)` read it back. Idempotent re-emits return the stored event
with its original tag. The tagged id must exist (FK); emit for an unknown id raises.

## Brief and context (`dataworker/agents/brief.py`)

`InvestigatorBrief` (all fields capped): question, hypothesis (+ id), `schema_slice_ids`,
`metric_definitions`, `constraints`, `expected_output`, `budget` (`AgentBudget`), `do_not`,
`plan_step_ids`. `to_record()` is what goes into `agent_run.brief`.
`render_brief` is the versioned template (`BRIEF_PROMPT_VERSION = "investigator-brief-v1"`):
compact text, empty fields leave no heading, standing "do not" rules are always present.

`build_investigator_context(brief, ledger, tools, run_id=, schema=, budget=)` uses the Context
Builder with sections: `brief` (mandatory, never shrunk; over its budget raises `ContextOverflow`),
`schema` (the `SchemaSlice` restricted to the brief's table ids, lowest-scored tables first to
go), `findings` (ledger entries of the run, oldest shrink first), `tool_results` (observations or
raw results compacted with `compact_tool_result`). Default budgets (`BriefContextBudget`): total
6000, brief 1200, schema 2000, findings 1000, tool results 1500 tokens. The result is one user
message and a `ContextReport` (`to_event()` gives a `context.built` payload).

Adapter, off by default: `Investigator.run(task, ..., initial_messages=None, agent_run_id=None)`.
When `initial_messages` is given it replaces the single task message; the investigator's own
system prompt and subgraph are unchanged. `run_with_brief(investigator, brief, run_id=, ...)` does
build + run. `brief.investigator_config()` lowers `max_steps`/`max_tokens` to the sub-budget
(never raises them).

## Not done yet

- The default pipeline does not create agent runs or briefs; the opt-in fan-out
  (`docs/orchestrator-fanout.md`) does.
- `max_sql_calls` is enforced by the investigator at its gateway (`InvestigatorConfig.max_sql_calls`
  from `brief.investigator_config()`; `execute_sql`, `sample_table`, `count_rows_where` and
  `distinct_values` count), and the fan-out records `InvestigatorResult.sql_calls` in the agent run's
  usage. Only the pipeline's fan-out sets a cap by default (`PipelineConfig.max_sql_calls`, 12).
- The tree is exposed by `GET /runs/{id}/agents` and `agent_run_id` on event JSON (docs/api.md); the console's Trace tab renders it (docs/web-ui.md).
