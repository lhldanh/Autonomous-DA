# Observability: OpenTelemetry and Langfuse

Tracing is off by default and changes no behavior. `dataworker/observability/tracing.py` is a thin
OpenTelemetry wrapper with a private provider (the global one is untouched). Spans carry ids,
node/tool names, token counts, durations and status only; never prompt, SQL, result or argument
text.

## Enable it

| Variable | Meaning |
|---|---|
| `OTEL_ENABLED` | `1`/`true`: record spans (the API starts tracing at startup) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | with a base URL, spans are exported over OTLP/HTTP to `<base>/api/public/otel/v1/traces` with `Authorization: Basic base64(public:secret)` |
| `LANGFUSE_BASE_URL` | Langfuse origin as the browser opens it, e.g. `http://localhost:3000` |
| `LANGFUSE_OTEL_BASE_URL` | optional: origin the exporter uses when it differs (inside Compose: `http://langfuse-web:3000`) |
| `LANGFUSE_PROJECT_ID` | with `LANGFUSE_BASE_URL`: `trace_url` on `GET /runs/{id}` |

Without the keys, `OTEL_ENABLED` records spans but exports nothing. The exporter needs the `otel`
extra (`uv sync --extra otel`; the Docker image has it).

Local Langfuse (compose.md): `docker compose -f infra/compose.yaml -f infra/compose.langfuse.yaml up -d --build`,
then open `http://localhost:3000` and sign in with `LANGFUSE_INIT_USER_EMAIL` /
`LANGFUSE_INIT_USER_PASSWORD` (dev defaults in `infra/compose.langfuse.yaml`: `dev@dataworker.local`,
`local-dev-only-change-me`; project `dataworker-local`, keys `pk-lf-local-dev` / `sk-lf-local-dev`).
These are fake and for localhost only. To run the API outside Compose against it, export the
`OTEL_ENABLED` and `LANGFUSE_*` variables above with those values.

## Spans

| Span | Where | Attributes |
|---|---|---|
| `agent_run` | each orchestrator and investigator invocation | `run_id`, `agent_run_id`, `agent`, `invocation`, stop reason, turns, tokens |
| `llm_call` | every model call (`llm/wrapper.py`) | `run_id`, `caller`, `model`, attempts, duration, status |
| `tool_call` | every policy-gateway call (`tools/gateway.py`) | `run_id`, `call_id`, `agent`, `phase`, `tool`, status |

## Trace id and run id

The trace id is `sha256(run_id)[:16]` as 32 hex chars (`trace_id_for_run`). A span that has a
`run_id` and no active parent (the first span, or a worker thread) is started under that trace id,
so every span of a run lands in one trace and the trace can be found from the run id alone.

## Run page link

`GET /runs/{id}` returns `trace_url` = `<LANGFUSE_BASE_URL>/project/<LANGFUSE_PROJECT_ID>/traces/<trace id>`,
or `null` unless both variables are set (and valid: http/https origin, plain project id). Replay
demo runs always get `null`. The console run page shows an "Open trace in Langfuse" button only
when `trace_url` is an http/https URL (`traceHref` in `render.js`).
