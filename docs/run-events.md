# Run events, checkpoints, cancel and resume

Our own tables are the source of truth for traces and replay. The LangGraph checkpointer is used
only to resume a run. Graph state stays small; anything a viewer needs goes into an event payload.

## Tables (schema `app`, migration `migrations/versions/0001_run_events.py`)

Apply with `make migrate` (`alembic upgrade head`, URL from `DATABASE_URL`). The migration creates
schema `app` if missing and grants to `app_rw` when that role exists.

**`app.analysis_run`**: `id` (idempotent run id), `objective`, `status`
(`pending, running, cancelling, cancelled, succeeded, failed, partial`), `created_at`,
`started_at`, `finished_at`, `config` (JSONB snapshot: model, budgets, git sha, params), `error`,
`last_seq` (per-run event counter).

**`app.run_event`**: `run_id`, `seq` (1.. per run), `ts`, `node`, `event_type`, `payload` (JSONB),
`payload_truncated`, `input_tokens`, `output_tokens`, `duration_ms`, `idempotency_key`,
`agent_run_id` (nullable, migration 0003; see `docs/agent-runs.md`).
Unique `(run_id, seq)` and unique `(run_id, idempotency_key)`; index `(run_id, seq)` for replay.
Replay is `SELECT ... WHERE run_id = :id ORDER BY seq`.

Event types: `node_start`, `node_end`, `llm_call`, `tool_call`, `tool_result`, `checkpoint`
(reserved, not emitted automatically), `cancel_requested`, `cancelled`, `error`.

Payloads are redacted (keys such as `api_key`, `password`, `token`, `authorization`; `sk-...`
and bearer strings; passwords in URLs) and capped at 16 KiB. An oversized payload is replaced by
`{"_truncated": true, "original_bytes": n, "preview": "..."}` with `payload_truncated = true`.
Pass a custom `redactor` to a sink to change the policy.

## Emitting

`EventSink` has `PostgresEventSink` and `InMemoryEventSink`. `emit` locks the run row, takes the
next `seq` and inserts in one transaction. If `idempotency_key` already exists for the run, nothing
is written and the stored event is returned, without consuming a `seq`.

- `instrument_node(name, fn, sink, cancel_check=...)` emits `node_start`/`node_end`/`error`
  (with duration) and checks cancellation first. Keys are `<node>:<langgraph_step>:<type>`.
- `EventCallbackHandler(sink, run_id, node, step)` is a LangChain callback handler emitting
  `llm_call` (with token usage) and `tool_call`/`tool_result`. Create one per node execution so its
  counter gives the same keys when the node re-runs. Pass it in the node's `callbacks`.
- `error` events carry no key: every failure is kept as a diagnostic.

## Checkpointer

`postgres_checkpointer()` / `async_postgres_checkpointer()` build a `PostgresSaver` /
`AsyncPostgresSaver` from `Settings.database_url`, create schema `app` if needed and call
`.setup()`. The connection pins `search_path=app`, so LangGraph's tables (`checkpoints`,
`checkpoint_writes`, `checkpoint_blobs`, `checkpoint_migrations`) live in `app`.
`memory_checkpointer()` returns an in-memory saver for unit tests.

## Runs, cancel and resume (`RunManager`)

- `start_run(objective, params=, idempotency_key=, run_id=)` returns `(run, created)`. The id is the
  client-supplied `run_id`, else `run_` + a hash of objective, params and idempotency key. Starting
  the same run again returns the existing row.
- `run_graph(run_id, graph, input)` uses `thread_id = run_id`. With no checkpoint it starts from
  `input`; with one it continues from it. Finished runs are a no-op.
- `request_cancel(run_id)` sets `cancelling` (a never-started run becomes `cancelled`) and emits
  `cancel_requested`. The wrapped nodes see it at the next node boundary, raise `RunCancelled`,
  and the run ends `cancelled` with a `cancelled` event. The running node is not interrupted.
- `resume_run(run_id, graph)` is allowed from `running` (process died), `failed` and `partial`.

## What is and is not checkpointed

LangGraph writes a checkpoint after each superstep, i.e. after a node returns. A tool called inside
a node is therefore checkpointed when its node finishes; make each tool call its own node if it
must not be repeated. A crash between a node's `node_end` event and its checkpoint re-runs the
node, and its events are de-duplicated by key. Side effects inside a node are NOT de-duplicated and
must be idempotent. Resumed streams equal uninterrupted ones apart from timestamps and durations,
and apart from `error` events recorded for failed attempts (which also take a `seq`). A hard kill
leaves no error event. Event emission is synchronous; there is no async node wrapper yet.
