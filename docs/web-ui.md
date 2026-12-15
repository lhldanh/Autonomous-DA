# Web run console

Static files in `dataworker/web/` (vanilla HTML, CSS and ES modules; no build step, no npm
dependency). It composes a run, streams its events, answers clarifications and shows the report.

## Open it

```bash
python -m http.server -d dataworker/web 8000      # then http://127.0.0.1:8000/?mock=1
```

- `?mock=1` runs a scripted fake backend inside the page: nothing to start, the numbers are sample
  data. Try "What was the total revenue in 2017?" (pauses for a clarification) and "Do orders
  delivered later than estimated get lower review scores?" (a repair, then a report).
  Extras: `&speed=fast` (or a number, 1 = realistic), `&seed=revenue|late` starts that run on load,
  add `&auto=1` to skip the clarification.
- `?api=http://127.0.0.1:7860` talks to a real API (default: same origin, so FastAPI can mount the
  folder at `/`). The API must allow CORS from the page origin when it is on another port.
- Recent runs are kept in `localStorage` per API base (memory only in mock mode).

## API contract the client assumes (`api.js` is the only module that knows it)

| Call | Shape |
|---|---|
| `POST /runs` | `{objective, options: {non_interactive}}` -> 202 `{run_id}` |
| `GET /runs/{id}` | `{run_id, status, phase, objective?, report?, budgets?, clarification?}`; `report` is `{kind, markdown}` or a markdown string |
| `GET /runs/{id}/events` | SSE, `data:` = JSON run_event (`seq, ts, type, node, phase, payload`, optional `input_tokens, output_tokens, duration_ms`), `id:` = seq. `?after=<seq>` resumes; with `Accept: application/json` (polling fallback) it returns an array or `{events: []}` |
| `POST /runs/{id}/cancel` | any 2xx |
| `POST /runs/{id}/answer` | `{answer}` (one string; several questions: one `qN: text` line each) |
| `GET /runs/{id}/artifacts` | array or `{artifacts: []}` of `{artifact_id, name?, step_id?, columns?, row_count?}` |
| `GET /runs/{id}/artifacts/{artifact_id}` | `{columns, rows}` (rows as arrays or objects) |
| errors | `{error: {code, message}}` |

Statuses: `pending, running, cancelling, cancelled, succeeded, failed, partial`; the console also
treats `paused`, `awaiting_clarification` and `awaiting_answer` as "needs an answer".

Events render from `docs/run-events.md` and `docs/pipeline.md`: `node_start/end`, `llm_call`,
`tool_call/tool_result` (`run_sql` rows merge call and result by `step_id` + `attempt`), and
`tool_result` kinds `run_started, schema_explored, plan_saved, replan_*, repair_attempt,
verification, verified, final_report, ambiguity_assumed`. Unknown events show as a plain row.

Assumption to confirm with the API: there is no clarification event in the pipeline yet. The
console accepts either a `tool_result` with `payload.kind = "clarification_requested"` and
`payload.questions = [{id, text, options: [{id, label}], default}]`, or status `paused` with
`clarification` (`questions`, or a plain `question` string) on `GET /runs/{id}`.

## Tests

```bash
node --test dataworker/web/test/render.test.mjs
```

Covers the mock fixtures (every event type and kind is handled by the renderer), the reducer, the
markdown parser (HTML stays text, unsafe links dropped), redaction and the mock clarification flow.

## Safety

All server text is set with `textContent`; the markdown renderer builds DOM nodes and only allows
`http(s)`, `mailto` and `artifact:` links. Payloads are masked again client-side before display.
Fonts load from Google Fonts when online and fall back to system fonts offline.
