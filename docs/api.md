# HTTP API

Code: `dataworker/api/` (`server.py` routes, `service.py` run orchestration, `models.py`,
`errors.py`, `ratelimit.py`, `settings.py`, `memory_routes.py` (the `/memory` review API), `runtime.py` production wiring, `memory.py` in-memory
run store). Start it with `uvicorn dataworker.api:app --port 7860` (the container entrypoint
`apps.api.main:app` is the same app). Nothing connects to Postgres, Spark or the model at import
time; those are created when the first run starts.

`create_app(deps, settings)` takes an `ApiDeps`: `pipeline_factory(run_id, options) -> Pipeline`,
`runs` (a `RunManager`), `sink` (event reader), `artifacts` (an `ArtifactStore`), and optionally
`rate_limiter`, `runner` and `agents` (an `AgentRunRepository`, for `/runs/{id}/agents`). Tests use fakes (`InMemoryRunManager`, `InMemoryEventSink`, sqlite
connector, scripted model); see `tests/api/conftest.py`.

The run console (the Vite build of `web/`, see [web-ui.md](web-ui.md)) is served from `web/dist`
(or `$WEB_DIST_DIR`) at `/` after the API routes. Only an allowlist of web assets is served
(`index.html` in the root, `assets/**` for the hashed bundle, images, fonts and json): never
`package.json`, `contract.json`, sources, dotfiles or source maps
(`api/static.py::is_public_asset`). Without a build the API starts, logs a warning and `/` is the
JSON 404. The app routes with `#/` fragments, so there is no history fallback. Every response carries a Content-Security-Policy
(`default-src 'self'`, `script-src 'self'`, no inline script or style attribute, `frame-ancestors
'none'`; Google Fonts is the only third party), `Referrer-Policy: no-referrer` and a
`Permissions-Policy`; `/docs` and `/redoc` are exempt (they use a CDN). `python -m dataworker.api --demo-fake` serves the app over offline scripted fakes.

## Endpoints

| Method and path | Purpose | Success |
|---|---|---|
| `POST /runs` | Start a run: `{objective, options?, idempotency_key?}`. Runs in a background thread | 202 `{run_id, status, created, links}` |
| `GET /runs/{id}` | Status, phase, budgets used, question (while paused), report when done, `trace_url` (Langfuse trace, null unless `LANGFUSE_BASE_URL` and `LANGFUSE_PROJECT_ID` are set, see [observability.md](observability.md)) | 200 |
| `GET /runs/{id}/events` | SSE stream of `run_event` rows (see below) | 200 `text/event-stream` |
| `GET /runs/{id}/events?after=N&limit=M` | JSON polling variant: events with `seq > N` | 200 `{events, next_after, done, status}` |
| `POST /runs/{id}/cancel` | Cancel at the next node boundary (a paused or not-started run at once) | 200 `{run_id, status}` |
| `POST /runs/{id}/answer` | `{answer}`: reply to a clarification; resumes the paused run | 202 |
| `POST /runs/{id}/resume` | Continue a `failed`, `partial` or crashed `running` run from its checkpoint | 202 |
| `GET /runs/{id}/agents` | Agent tree of the run (trace viewer), `{run_id, agents: [...]}`; `[]` without an agent repository | 200 |
| `GET /runs/{id}/artifacts` | Artifacts produced by this run | 200 |
| `GET /runs/{id}/artifacts/{artifact_id}?limit=N` | Provenance and a preview of the rows | 200 |
| `GET /healthz` (also `/health`) | Liveness; no dependencies touched | 200 |

`options` (all optional, bounded): `max_steps`, `max_tokens`, `max_seconds`, passed to the
orchestrator `BudgetConfig`. Without `idempotency_key` every POST is a new run; with one, the same
objective + options + key returns the same run (`created: false`) and does not start it again.

### Run status

`pending`, `running`, `paused` (waiting for a clarification answer: `question` is set),
`cancelling`, `cancelled`, `succeeded`, `failed`, `partial`. `report_kind` (`full` or `partial`)
says whether a `succeeded` run has a complete report. `budgets_used` and `report` come from the
live graph state while this process holds the run, and from the `final_report` event
(clipped to 12 000 characters) otherwise; `budgets_used` is `null` after a restart.

## Memory review (`/memory`, ADA-307)

`create_app(deps, settings, memory=manager)`; `create_default_app` passes a Postgres-backed
`MemoryManager`. Every route goes through the manager as a `human_reviewer` (`docs/memory.md`);
nothing here touches a store. All take `?workspace=` (default `default`, `[A-Za-z0-9_.-]{1,64}`).

Authorisation: the API has no user model, so every route needs the `X-Memory-Admin-Token` header
equal to `MEMORY_ADMIN_TOKEN` (constant-time comparison). Token unset: 403 `memory_admin_disabled`
(the feature is off); wrong or missing: 401 `unauthorized`. With `DEMO_REPLAY_ONLY=true` every
`/memory` route is 403 `demo_replay_only`. Rate limit: `MEMORY_RATE_LIMIT_PER_MINUTE` (60) per client
IP over all `/memory` routes, checked before the token (429 `rate_limited`, `Retry-After`).

| Method and path | Purpose | Success |
|---|---|---|
| `GET /memory?kind=&status=&text=&limit=&offset=` | list (newest first). `text` is a case-insensitive substring of key or content (<= 200 chars); `limit` 1..100 (50), `offset` 0..10000 | 200 `{workspace_id, items, total, limit, offset}` |
| `GET /memory/{id}` | one memory, every version of its key (oldest first) and its evidence refs | 200 `{memory, history, evidence}` |
| `POST /memory/{id}/approve` | candidate to approved (a conflicting approved row is superseded); a stale memory is revalidated against the current snapshot | 200 memory |
| `POST /memory/{id}/reject` | candidate or stale to rejected | 200 memory |
| `PATCH /memory/{id}` | `{content (<= 1000), structured?}`: a new version, same status; same safety checks as an agent's text | 200 memory (the new version) |
| `DELETE /memory/{id}` | hard delete of every version of the key | 200 `{deleted, erased: [{id, version, status}], kind, key}` (no text is returned) |
| `POST /memory/sweep` | staleness sweep; optional body `{dataset_hash?, schema_fingerprints?}` replaces the manager's default snapshot | 200 `{workspace_id, marked}` |

A memory object carries id, workspace, kind, key, version, status, content, structured,
confidence, evidence, provenance run ids, dataset hash, `conflicts_with`, `superseded_by`,
`status_reason`, `hit_count`, `negative_feedback`, timestamps and `expires_at`. Content and
structured values are passed through the event redactor again before leaving the API.

Errors (same `{"error": {"code", "message"}}` body): 401 `unauthorized`; 403 `memory_admin_disabled`,
`demo_replay_only`, `memory_access_denied`; 404 `memory_not_found` (unknown, malformed or
other-workspace id); 409 `illegal_transition`, `memory_conflict`; 422 `validation_error`,
`edit_refused` (a safety check failed; the reason code only, never the text), `structured_too_large`;
429 `rate_limited`; 503 `memory_unavailable` (no manager configured).

## SSE format

```
retry: 3000

id: 7
event: run_event
data: {"seq":7,"ts":"...","event_type":"tool_call","node":"execute","payload":{...},"payload_truncated":false,"input_tokens":null,"output_tokens":null,"duration_ms":null,"agent_run_id":null}

: heartbeat

event: end
data: {"status":"succeeded","reason":"succeeded","last_seq":42}
```

* One `run_event` frame per `app.run_event` row; `id` is the row's `seq`. Payloads are the stored
  (already redacted, capped) payloads, passed through the redactor once more.
* Reconnect with the `Last-Event-ID` header (the browser `EventSource` does this itself): the
  stream continues with `seq > Last-Event-ID`. A non-numeric value is a 400.
* A `: heartbeat` comment is sent after 15 s without events (`SSE_HEARTBEAT_S`).
* The stream ends with an `end` frame (no `id`) when the run is finished or **paused** for a
  clarification (`status: "paused"`): answer, then reconnect with `Last-Event-ID`. `reason:
  "timeout"` means the stream hit `SSE_MAX_S` (default 1 h); the run is unaffected, reconnect.
* Runs continue independently of the connection.
* Events are read by polling the event store (`SSE_POLL_S`, 0.5 s) (a thread is held only for the duration of each poll).
* Open streams are capped: `SSE_MAX_STREAMS` (32, all clients) and `SSE_MAX_STREAMS_PER_CLIENT` (4). Beyond
  either, `GET /runs/{id}/events` answers 429 `too_many_streams` with `Retry-After` (`SSE_RETRY_AFTER_S`, 5).
  A slot is freed when the stream ends, the client disconnects or it times out. The JSON polling
  variant (`?after=`) is not capped.

## Agents

`GET /runs/{id}/agents` returns `{run_id, agents: [AgentView]}`, parents before children. An
`AgentView` is `{id, parent_id, role, status, brief_summary, result_summary, budget {max_tokens,
max_steps, max_sql_calls}, usage {tokens, steps, sql_calls}, started_at, finished_at,
findings_count, error}`; text fields are redacted and clipped (brief 240, summary 400, error 300
characters), the list holds at most 200 agents. Live runs read it from `AgentRunRepository.tree`
(`ApiDeps.agents`; `runtime.py` wires the Postgres one); without a repository, or for a run that
never fanned out, it is `[]`. Replay sessions get a tree rebuilt from the fixture's tagged events
(`dataworker/api/agent_tree.py`: orchestrator = the agent tagged on `fan_out_started`, investigators
named by `investigator_started` / `investigator_finished`), `[]` when no event is tagged.

Every event in the SSE frames and in the polling page carries `agent_run_id` (`null` = the run
itself), so a client can split one stream per agent. Fixture v1 files may carry the same optional
key per event (`dataworker/cli/fixture.py`).

## Artifacts

A run owns the artifacts named by its own `tool_result` events. Any other id, including a real
artifact of another run, a malformed id or a path such as `../x`, is `404 artifact_not_found`; the
id is also validated by the store before it touches the file system. The preview returns at most
`ARTIFACT_PREVIEW_ROWS` (default 20, `?limit=` up to `ARTIFACT_PREVIEW_MAX_ROWS`, default 100) rows,
cells clipped to 200 characters, `NaN` as `null`, secret-looking columns and values masked by the
event redactor. `preview_truncated` says more rows exist; `truncated` says the executor itself
capped the stored result.

## Errors

Every error is `{"error": {"code": "...", "message": "..."}}`.

| Status | Code | When |
|---|---|---|
| 400 | `invalid_last_event_id` | `Last-Event-ID` is not a number |
| 403 | `demo_replay_only` | POST `/runs`, cancel, answer or resume with `DEMO_REPLAY_ONLY=true` (answer and cancel of a replay session id are allowed) |
| 404 | `run_not_found`, `artifact_not_found`, `not_found` | unknown or malformed run id; artifact not in this run; unknown route |
| 405 | `method_not_allowed` | wrong method |
| 409 | `not_waiting_for_answer`, `not_resumable` | answer to a run that is not paused or is executing; resume of a finished run |
| 422 | `validation_error`, `objective_too_long` | bad body or query (field and rule only, the value is never echoed); objective over `MAX_OBJECTIVE_CHARS` (default 2000) |
| 429 | `too_many_streams` | too many open event streams (global or per client); `Retry-After` is set |
| 429 | `rate_limited` | more than `RATE_LIMIT_PER_MINUTE` (default 10) `POST /runs` per client IP; `Retry-After` is set |
| 500 | `internal_error` | unexpected failure (details only in the server log) |

## Configuration (environment)

`MEMORY_ADMIN_TOKEN` (empty: review API off), `MEMORY_RATE_LIMIT_PER_MINUTE` (60), `DEMO_REPLAY_ONLY` (false), `CORS_ORIGINS` (comma-separated, empty = CORS off; credentials never
allowed), `MAX_OBJECTIVE_CHARS`, `RATE_LIMIT_PER_MINUTE`, `TRUST_FORWARDED_FOR` (use the first
`X-Forwarded-For` address as the client IP; only behind a trusted proxy), `REPLAY_*` and `MAX_REQUEST_BYTES` (`docs/replay.md`), `SSE_HEARTBEAT_S`,
`SSE_POLL_S`, `SSE_MAX_S`, `SSE_MAX_STREAMS` (32), `SSE_MAX_STREAMS_PER_CLIENT` (4), `SSE_RETRY_AFTER_S` (5), `CSP_CONNECT_SRC` (extra `connect-src` origins for a console that calls another API origin via `?api=`), `ARTIFACTS_DIR` (`.dataworker/artifacts`), `MAX_CONCURRENT_RUNS` (4), `LANGFUSE_BASE_URL` / `LANGFUSE_PROJECT_ID` (both empty = no `trace_url`).
Model, database and Spark settings are the existing `Settings` (`DATABASE_URL`, `LLM_*`). Per-tier token and cost totals: `GET /runs/{id}/usage` (see `llm-queue-and-cost.md`).

The rate limiter is the `RateLimiter` protocol (`hit(key) -> retry_after | None`); the default is a
process-local sliding window. Replace it for several workers.

## Limits to know

* Only run state in the run store and event log survives a restart. A paused run is found again by
  its `clarification_asked` event and, on `answer`, its pipeline is rebuilt from the factory (so the
  production checkpointer must be Postgres; with the in-memory saver the answer is lost).
* Cancel does not interrupt a running node (see `docs/run-events.md`).
* `DEMO_REPLAY_ONLY` turns the write endpoints off and serves recorded runs instead:
  `GET/POST /demo/runs` and replay sessions behind the same `/runs/{id}` routes (`docs/replay.md`).
