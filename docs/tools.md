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
limits and threat model: `docs/sandbox.md`.

## Statistics tools (`stats` toolbox, `dataworker/tools/stats_tools.py`)

`describe_data`, `correlation`, `linear_regression`, `compare_groups`, `chi_square` and
`adjust_p_values` read a stored result by `artifact_id` (resolved by trusted code), run in-process
and return compact results with `interpretation_warnings`. Investigator and verifier, phases
explore/execute/verify. See `docs/stats-and-catalog.md`.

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
