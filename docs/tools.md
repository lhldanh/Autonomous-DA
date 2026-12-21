# Tools and the policy gateway

Agents act only through tools. A `ToolRegistry` (`dataworker/tools/registry.py`) holds typed
`ToolSpec`s; the `PolicyGateway` (`gateway.py`) is the only way to call them. Policy is enforced
in code, below the prompt.

## Anatomy of a tool

A `ToolSpec` has: `name`, `description`, a pydantic `args_model` (must set `extra="forbid"` and
describe every field) and `result_model`, `side_effect` (`read_only` / `state_write`), allowed
`phases` and `agents`, `cost` (`free` / `cheap` / `moderate` / `expensive`), `timeout_s`,
`idempotent`, `version`, a `toolbox` (load-on-demand group, default `core`) and an optional
`rows_of` hook that reports rows returned, charged to the run's row budget. Registration rejects
duplicate or malformed names, models without a JSON schema, models allowing extra fields, and
undescribed arguments.

Design intent: about 25 tools in total over time, consolidated rather than multiplied
(code-as-tool, toolboxes loaded on demand, per-phase allowlists). Retrieval-based tool selection
is only added if evals demand it.

## Tools today (`sql` toolbox, `dataworker/tools/sql_tools.py`)

| Tool | Agents | Phases | Cost | Side effects |
|------|--------|--------|------|--------------|
| `list_tables` | investigator, planner | plan, explore, execute, verify | free | none (read-only) |
| `describe_schema` | investigator, planner | plan, explore, execute, verify | free | none (read-only) |
| `sample_table` | investigator | explore, execute, verify | cheap | read-only; writes a result artifact |
| `execute_sql` | investigator | explore, execute, verify | moderate | read-only; writes a result artifact |

`execute_sql(sql, purpose, preview, max_rows)` wraps `SafeExecutor` (see `docs/sql-safety.md`):
`preview` enforces a `LIMIT`, `max_rows` lowers the number of rows kept in the artifact. The
agent gets the summary, a short head and an `artifact_id`, never the rows. Executor errors keep
their `code`, `retryable` and `repairable` flags; validator hints are copied into `hint`.

## `execute_python` (`python` toolbox, `dataworker/tools/python_tool.py`)

| Tool | Agents | Phases | Cost | Side effects |
|------|--------|--------|------|--------------|
| `execute_python` | investigator, verifier | execute, verify | expensive | runs sandboxed code; writes new artifacts |

Takes `code`, `inputs` (name to artifact id, resolved by trusted code) and `purpose`. Its code and
output are redacted in events through `ToolSpec.redact_event` (applied by the gateway, fail
closed). A per-run call budget is added with the `python_call_budget` gateway hook. Contract,
limits and threat model: `docs/sandbox.md`. The tool is registered only when a sandbox backend
is configured (`SANDBOX_BACKEND=docker` + `SANDBOX_IMAGE`, API and CLI alike); without one the
model is never offered it. The tables below describe the registry with a sandbox.

## Statistics tools (`stats` toolbox, `dataworker/tools/stats_tools.py`)

`describe_data`, `correlation`, `linear_regression`, `compare_groups`, `chi_square`,
`adjust_p_values`, `logistic_regression`, `proportion_test`, `mann_whitney`,
`compare_means_summary` and `heterogeneity_test` read a stored result by `artifact_id` (resolved by trusted code), run in-process
and return compact results with `interpretation_warnings`. Investigator and verifier, phases
explore/execute/verify. See `docs/stats-and-catalog.md`.

## Toolset inventory (ADA-150)

The design intent above is now built: **32 tools** in 8 toolboxes, assembled by
`dataworker/tools/toolset.py` (`build_registry(ToolsetDeps(...))`). Before ADA-150 there were 11
(4 SQL, 1 Python, 6 stats); 16 were added. Names of the existing tools were kept (the plan's
`describe_table` is `describe_schema`, `run_sql` is `execute_sql`, `sample_rows` is `sample_table`),
and `top_k` and `estimate_query_cost` were folded into `distinct_values` and `explain_query` rather
than adding near-duplicates.

| Tool | Toolbox | Module | Status | Per-run calls |
|------|---------|--------|--------|---------------|
| `list_tables` | sql | `sql_tools.py` | existing | 5 |
| `describe_schema` | sql | `sql_tools.py` | existing | 30 |
| `sample_table` | sql | `sql_tools.py` | existing | 10 |
| `execute_sql` | sql | `sql_tools.py` | existing | 40 |
| `execute_python` | python | `python_tool.py` | existing | 10 |
| `describe_data`, `correlation`, `linear_regression`, `compare_groups`, `chi_square`, `adjust_p_values` | stats | `stats_tools.py` | existing | 20 each |
| `logistic_regression`, `proportion_test`, `mann_whitney`, `compare_means_summary` | stats | `stats_tools.py` | new | 20 each |
| `search_schema` | catalog | `catalog_tools.py` | new | 15 |
| `profile_table` | catalog | `catalog_tools.py` | new | 10 |
| `find_joins` | catalog | `catalog_tools.py` | new | 10 |
| `get_metric_definition` | catalog | `catalog_tools.py` | new | 15 |
| `recall_memory` | catalog | `catalog_tools.py` | new | 6 |
| `explain_query` | data | `data_tools.py` | new | 15 |
| `count_rows_where` | data | `data_tools.py` | new | 20 |
| `distinct_values` | data | `data_tools.py` | new | 20 |
| `describe_artifact` | artifacts | `artifact_tools.py` | new | 30 |
| `preview_artifact` | artifacts | `artifact_tools.py` | new | 30 |
| `join_artifacts` | artifacts | `artifact_tools.py` | new | 10 |
| `filter_artifact` (also sorts, limits, prunes columns) | artifacts | `artifact_tools.py` | new | 20 |
| `aggregate_artifact` | artifacts | `artifact_tools.py` | new | 20 |
| `chart_spec` | artifacts | `artifact_tools.py` | new | 10 |
| `record_finding` | reporting | `reporting_tools.py` | new | 20 |
| `cite_evidence` | reporting | `reporting_tools.py` | new | 20 |

Call limits live in `TOOL_CALL_LIMITS`; `toolset_budget()` returns a `ToolBudget` carrying them and
a test requires a limit for every tool.

`build_registry` is called by the pipeline's fan-out (`dataworker/pipeline/fanout_wiring.py`,
`PipelineConfig.toolset`, `docs/pipeline.md`): one registry per investigator, with its private
findings ledger behind `record_finding`, a per-investigator `RunContext(toolset_budget())` and a
run-wide `RunCallBudgetHook` so the limits above hold across parallel investigators. Not called
anywhere else; the single-agent default path does not use tools. `record_finding` now also returns
the claim, which the investigator loop needs to build its finding reference.

### What the new tools do

- **Catalog**: `search_schema` wraps schema retrieval (any `question -> SchemaSlice` callable, the
  v1 linker by default; the retrieval v2 can be plugged in). `profile_table` serves a stored
  profile or a bounded live one. `find_joins` reads discovered relationships with cardinality and
  fan-out warnings. `get_metric_definition` reads the semantic layer and flags ambiguous terms.
  `recall_memory` reads approved workspace memory through `MemoryManager.retrieve` (the only write
  is its hit counter); the workspace comes from trusted code (`workspace_for_run`), never from
  the model, and every result is labelled `untrusted` with a notice, control characters stripped,
  text clipped and e-mail/CPF-like text masked.
- **Data**: `explain_query` validates and estimates scan cost without executing (cost module).
  `count_rows_where` and `distinct_values` take structured conditions (column, operator, literal;
  AND only). Trusted code renders SQL with sqlglot, so a literal can never become SQL, and runs it
  through `SafeExecutor` (validator, cost gate, caps) which leaves an evidence artifact.
- **Artifacts**: every tool takes run-scoped artifact ids. An id from another run answers
  `not_found` exactly like an unknown id; no tool accepts a path. `join_artifacts`,
  `filter_artifact` and `aggregate_artifact` run polars in-process and write a NEW artifact whose
  provenance names the operation, parameters and parent ids; a capped input marks the output
  capped and warns. `join_artifacts` estimates the output size from key multiplicities before
  joining and refuses an explosion; it warns about fan-out. `chart_spec` validates a declarative
  spec (bar, line, scatter, area; numeric y; at most 500 points and 12 series; no masked columns)
  that the web UI renders from the artifact id; the spec carries no data.
- **Reporting**: `record_finding` also takes `memory_ids` (ids the brief showed) and `memory_suggestions` (screened, docs/memory.md); validates that each evidence artifact exists in the run, refuses
  `high` confidence on a capped subset, and writes the ledger with an id derived from run and call
  id (a replay writes once). `cite_evidence` checks artifact and finding ids for the run.

### Safety properties common to the new tools

- Strict pydantic input models (`extra="forbid"`, every field described, length and count caps)
  and typed result models; the gateway also caps result size.
- Errors are `ToolHandlerError`s with `repairable` and a `hint` listing valid columns, tables or
  the next step.
- Masking hook (`dataworker/tools/masking.py`, `Masker`): columns named like e-mail, phone, CPF,
  address, person names and so on are never shown, and e-mail/CPF/card-like text inside values is
  replaced. Used by `preview_artifact`, `distinct_values`, `profile_table`, derived-artifact heads,
  `recall_memory` and `chart_spec`. Not applied to `execute_sql`/`sample_table` heads (existing
  tools, unchanged); the data role remains the real boundary.
- Event redaction (`redact_values_event`): literals in conditions are logged as digests and rows or
  memory text as counts.
- Cost class per tool and a per-run call budget; the allowlist below.

## `materialize_rollup` (`rollup` toolbox, `dataworker/tools/rollup_tools.py`)

Stores one aggregating SELECT (GROUP BY, aggregate functions or DISTINCT) as a result artifact so
follow-up questions filter or join the small artifact instead of re-scanning a big table. It runs
through `SafeExecutor` (validation, cost gate, row cap), so the only write is the artifact file;
connectors have no write path and the source is never touched. A rollup that hit the row cap
reports `complete=false` with advice to group coarser.

Cache: the run-scoped `SqlResultCache` key is scope + normalized query text + the connector
fingerprint, which includes `data_fingerprint()` (file names, sizes, mtimes for the Spark files
connector). The same rollup over unchanged data returns the same artifact (`cached=true`); a
rewritten, added or removed source file changes the key and the rollup is computed again.

## Scale from Parquet metadata (ADA-164/165)

`SparkFilesConnector.table_scale(name)` returns row count, file count, bytes, row groups and
per-column min/max/null counts read from the Parquet footers only (no row group is decoded;
over 2,000 files the totals are extrapolated and `exact=false`). CSV has size and file count only.
`context.adapters.scales_from_connector` collects them and `text2sql_inputs(..., scales=...)` puts
a `-- scale:` line (rows, size, partitions, temporal/numeric ranges, a "large" warning from 10M
rows) in each table's schema item; the shrunk variants keep a `~N rows` hint.

## Tool retrieval (ADA-274)

Off by default. With `PIPELINE_TOOL_RETRIEVAL=1` (`PipelineConfig.tool_retrieval`, K from
`PIPELINE_TOOL_RETRIEVAL_K`, default 8) each investigator is bound to **allowlist ∩ top-K tools
for its task**, plus a core set that is always offered and never counts against K:
`execute_sql`, `describe_schema`, `record_finding`, `cite_evidence`, `preview_artifact` and
`note` (when registered). Retrieval therefore only ranks the optional tools (statistics, charts,
joins, rollups, ...); `K` counts those alone. With it off the model sees the whole
allowlist, as before.

- `dataworker/tools/retrieval.py`: `ToolRetriever` is BM25 over each spec's name (weighted x3),
  description, `ToolSpec.examples`, toolbox and argument names. Deterministic, offline, no
  embeddings; ties break by name. The query is the investigator's first message (its task or
  brief).
- Retrieval only hides tools. Candidates come from `PolicyGateway.visible_tools(agent, phase)`,
  so a tool the allowlist forbids is never selected, and the gateway still checks every call.
  A model that calls a tool it was not shown is judged by the allowlist alone.
- No query match leaves only the core set; `dropped` in the event never lists a core tool. Add `examples=("...",)` to a `ToolSpec` to make a
  tool findable by phrasings its description lacks.
- Each investigation logs one `tool_result` event with `kind: tool_narrowing`: `selected`,
  `retrieved`, `core`, `dropped`, `spec_tokens_before`, `spec_tokens_after`.
- Metrics: `spec_prompt_tokens(specs)` is the prompt cost of a tool list (JSON schema, chars / 4);
  `narrow_tools(...)` returns `tokens_before`, `tokens_after`, `tokens_saved`.

## Allowlist matrix

One table is the source of truth: `ALLOWLIST` in `dataworker/tools/toolset.py`. `build_registry`
applies it to every spec (overriding the defaults declared in the tool modules) and fails if a
tool has no row or no call budget. A spec allows the cross product of its roles and phases, so
a cell lists the roles that may use the tool in that phase (P planner, I investigator, V verifier,
R reporter). `tests/tools/test_toolset.py` regenerates both tables and fails if this file differs.

<!-- allowlist:start -->
| Tool | Toolbox | Cost | Effect | understand | clarify | explore | plan | execute | verify | report |
|------|---------|------|--------|---|---|---|---|---|---|---|
| `aggregate_artifact` | artifacts | cheap | writes | - | - | - | - | IV | IV | - |
| `chart_spec` | artifacts | cheap | read | - | - | - | - | IR | - | IR |
| `describe_artifact` | artifacts | cheap | read | - | - | IVR | - | IVR | IVR | IVR |
| `filter_artifact` | artifacts | cheap | writes | - | - | - | - | IV | IV | - |
| `join_artifacts` | artifacts | moderate | writes | - | - | - | - | IV | IV | - |
| `preview_artifact` | artifacts | cheap | read | - | - | IV | - | IV | IV | - |
| `find_joins` | catalog | free | read | - | - | PI | PI | - | - | - |
| `get_metric_definition` | catalog | free | read | PIVR | PIVR | PIVR | PIVR | PIVR | PIVR | PIVR |
| `profile_table` | catalog | moderate | read | - | - | PI | PI | - | - | - |
| `recall_memory` | catalog | free | read | PI | PI | PI | PI | - | - | - |
| `search_schema` | catalog | free | read | PI | - | PI | PI | - | - | - |
| `count_rows_where` | data | moderate | read | - | - | IV | - | - | IV | - |
| `distinct_values` | data | moderate | read | - | - | IV | - | - | IV | - |
| `explain_query` | data | cheap | read | - | - | PI | PI | PI | - | - |
| `execute_python` | python | expensive | writes | - | - | - | - | IV | IV | - |
| `cite_evidence` | reporting | free | read | - | - | - | - | IVR | IVR | IVR |
| `record_finding` | reporting | free | writes | - | - | - | - | I | - | - |
| `materialize_rollup` | rollup | expensive | writes | - | - | I | - | I | - | - |
| `describe_schema` | sql | free | read | - | - | PI | PI | PI | - | - |
| `execute_sql` | sql | moderate | read | - | - | IV | - | IV | IV | - |
| `list_tables` | sql | free | read | - | - | PI | PI | - | - | - |
| `sample_table` | sql | cheap | read | - | - | I | - | - | - | - |
| `adjust_p_values` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `chi_square` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `compare_groups` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `compare_means_summary` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `correlation` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `describe_data` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `heterogeneity_test` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `linear_regression` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `logistic_regression` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `mann_whitney` | stats | cheap | read | - | - | - | - | IV | IV | - |
| `proportion_test` | stats | cheap | read | - | - | - | - | IV | IV | - |
<!-- allowlist:end -->

Tools offered per role and phase (the menu a model sees; a test caps it at 25). The tool-selection
eval below also measures the prompt size of these menus.

<!-- menu-sizes:start -->
| Agent | understand | clarify | explore | plan | execute | verify | report |
|-------|---|---|---|---|---|---|---|
| planner | 3 | 2 | 8 | 8 | 3 | 1 | 1 |
| investigator | 3 | 2 | 15 | 8 | 25 | 22 | 4 |
| verifier | 1 | 1 | 6 | 1 | 20 | 22 | 3 |
| reporter | 1 | 1 | 2 | 1 | 4 | 3 | 4 |
<!-- menu-sizes:end -->

Descriptions are written for tool selection: a short first sentence, then `Use when:`, `Not for:`
(pointing at the better tool) and one `Example:`. `tests/tools/test_toolset.py` lints length, name
and first-sentence distinctness, and that structure for the new tools.

## Orchestrator tools (`orchestration` toolbox, `PIPELINE_ORCHESTRATOR_TOOLS`)

The orchestrator is its own agent role (`Agent.ORCHESTRATOR`) with four dispatch tools and no data
tool: it cannot query, sample, run code or read an artifact. They are not part of `ALLOWLIST`
(that table is the investigators', planner's, verifier's and reporter's registry); the role has
its own `ORCHESTRATOR_ALLOWLIST` and `ORCHESTRATOR_CALL_LIMITS` in `dataworker/tools/toolset.py`,
applied by `build_orchestrator_registry(backend)`. A test checks that no tool of `build_registry`
names the role and that the two registries share no tool. Specs and handlers:
`dataworker/tools/orchestrator_tools.py`; the backend is `OrchestratorSession`
(`dataworker/orchestrator/session.py`, [orchestrator-fanout.md](orchestrator-fanout.md)).

| Tool | Arguments | Returns |
|------|-----------|---------|
| `spawn_investigation` | `step_id` or `hypothesis_id`; optional `sub_budget_tokens`, `sub_budget_steps` | `handle`, step, the grant, slots in use, spawns and pool tokens left |
| `collect_findings` | `handles` or `all=true`; `wait` = `none`, `any` (default) or `all` | per handle: status, plan step status, up to 5 findings (claim, status, confidence, evidence ids, caveat), tokens, note. Never a transcript or the investigator's final answer |
| `cancel_investigation` | `handle`, `reason` | the cancelled handle; sets only that investigator's cancel token |
| `request_clarification` | `question` | `asked` with the answer, or `deferred` |

Refusals are ordinary tool errors with a code and a hint (`not_found`, `not_ready`,
`parallelism_limit`, `spawn_limit`, `budget_exceeded`, `not_running`, plus the gateway's
`not_allowed`, `invalid_arguments` and `budget_exceeded` for the call limits), and are counted
and logged like any other call. The gateway applies the same validation (strict schemas, size
caps), phase check and `tool_call` / `tool_result` events as for every tool; each call is
additionally recorded as an `orchestrator_decision` event with the model's reason.

`request_clarification` cannot pause the graph during Execute (the pause node is only reachable
from Clarify, and Execute has no edge to it): the question is recorded as an
`orchestrator_clarification` event and in the node's `errors`, and the tool answers `deferred`
unless the agent was given a `clarification_port` that returns an answer. Understand is in its
phase allowlist for a future wiring of the agent there.

<!-- orchestrator-allowlist:start -->
| Tool | Toolbox | Cost | Effect | understand | clarify | explore | plan | execute | verify | report |
|------|---------|------|--------|---|---|---|---|---|---|---|
| `cancel_investigation` | orchestration | cheap | writes | - | - | - | - | O | - | - |
| `collect_findings` | orchestration | cheap | read | - | - | - | - | O | - | - |
| `request_clarification` | orchestration | cheap | writes | O | - | - | - | O | - | - |
| `spawn_investigation` | orchestration | expensive | writes | - | - | - | - | O | - | - |
<!-- orchestrator-allowlist:end -->

<!-- orchestrator-menu-sizes:start -->
| Agent | understand | clarify | explore | plan | execute | verify | report |
|-------|---|---|---|---|---|---|---|
| orchestrator | 1 | 0 | 0 | 0 | 4 | 0 | 0 |
<!-- orchestrator-menu-sizes:end -->

## Tool-selection eval (ADA-155)

`python -m dataworker.eval.tool_selection --policy scripted|llm [--out report.md] [--json scores.json]`

- Gold set: `benchmarks/tool_selection/cases.json`, 34 cases of
  `(situation, phase, role) -> acceptable first tools, a reference trajectory, alternative
  trajectories, forbidden tempting tools`. `check_cases` verifies every gold tool is in that
  role's phase menu.
- The policy sees only the allowed tools for the case (a function-calling-style prompt built from
  the registry, one compact JSON definition per tool) and answers
  `{"calls": [{"tool": ...}, ...]}`.
- Scorer: first-tool accuracy, trajectory edit distance (Levenshtein over tool names, against the
  nearest acceptable trajectory) and similarity, forbidden-tool violations, allowlist violations
  (a call outside the menu), tools offered and estimated prompt tokens per case.
- `ScriptedPolicy`: offline. With a `script` it replays fixed trajectories (an oracle, used to test
  the scorer); without, a deterministic BM25 router over tool names and descriptions: the floor.
  `LlmPolicy` uses `get_chat_model` (CLI only; tests use a fake chat model and never call a model).
- Last committed offline baseline: `benchmarks/reports/tool_selection_scripted.md`. No LLM numbers
  are committed: they need a configured model.

## What the gateway does for each call

`PolicyGateway.call(agent, phase, tool_name, raw_args, run_ctx, call_id=None)` never raises for
agent mistakes. It returns a `ToolResult` or a `ToolError` (`code`, `message`, `retryable`,
`repairable`, `hint`), in this order:

1. Record a `tool_call` event (fail closed: if it cannot be recorded, the tool does not run).
2. Tool registered? (`unknown_tool`) Allowed for this agent, phase and loaded toolbox?
   (`not_allowed`). Both answers list the tools that are available.
3. Arguments: size cap (`args_too_large`), JSON object, pydantic validation with field-level
   messages that do not echo the offending values (`invalid_arguments`). Unknown fields fail.
4. Budgets (`budget_exceeded`): calls per tool, per phase, total, rows returned, wall time, plus
   custom `CallHook`s.
5. Run the handler. `ToolHandlerError` is passed through; any other exception becomes a generic
   `internal` error (details go to logs, not to the model).
6. Cap the serialized result (`max_result_bytes`, default 8 KiB). An oversize result is replaced
   by a small valid object with `truncated: true`, a note and a cut preview; `render()` adds a
   hard cap with a `[TRUNCATED]` marker.
7. Record a `tool_result` or `error` event.

Events use idempotency keys `<run_id>:<call_id>:<event_type>`; pass the model's own tool-call id
as `call_id` so a node re-run after resume does not duplicate events. Payload redaction and size
limits come from the `EventSink`.

`visible_tools(agent, phase)` / `visible_schemas(...)` return only allowed tools, so hidden tools
are never in the schemas the model sees. LangChain glue is isolated in
`langgraph_adapter.py`: `to_structured_tools` (for `bind_tools`) and `make_tool_node` (a
ToolNode-shaped node using the AI message's tool-call ids).

## Guarantees

- A tool outside the (agent, phase, toolbox) allowlist is never executed and never advertised.
- Arguments reach a handler only after schema validation; unknown fields are rejected.
- Rejected calls (unknown, not allowed, invalid, oversize, over budget) do not run the handler and
  do not consume call budgets.
- Every call attempt leaves an audit event; no call runs without its `tool_call` event.
- Nothing returned to the model exceeds the result cap.

## Non-guarantees

- The gateway is not the security boundary for data access. SQL safety comes from the layers in
  `docs/sql-safety.md`, ending at the read-only database role.
- `timeout_s` is passed to the handler; the gateway cannot interrupt synchronous code. Handlers
  must honour it (the SQL tools do, via the executor).
- Budgets are per `RunContext` object, in memory. After a process restart a new context starts at
  zero unless the caller restores it; budgets are not persisted in checkpoints yet.
- `rows_returned` counts rows retained, not rows scanned; a cheap-looking query can still scan a
  lot. Scan limits depend on the executor's cost gate.
- Rejected calls are not rate limited, so a model looping on bad calls is bounded only by the
  orchestrator's step limit.
- `idempotent` and `side_effect` are declarations; the gateway does not verify them.
- A cut oversize result loses information; the agent must narrow the request.
