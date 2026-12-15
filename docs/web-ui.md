# Web run console

Static files in `dataworker/web/` (vanilla HTML, CSS and ES modules; no build step, no npm
dependency). It composes a run, streams its events, answers clarifications and shows the report.

## Open it

```bash
uv run python -m dataworker.api --demo-fake        # http://127.0.0.1:7860/  (offline, scripted sample)
uvicorn dataworker.api:app --port 7860             # the real runtime; the same page at /
python -m http.server -d dataworker/web 8000       # static only; use ?mock=1 or ?api=http://127.0.0.1:7860
```

- The API app mounts this folder at `/` after every API route (`dataworker/api/static.py`):
  `/` is `index.html`, files get their MIME type, directories are not listed, unknown paths use the
  JSON 404 body, `/healthz` and `/docs` are unaffected. The folder ships inside the package
  (wheel and Docker image), `web/test` and `package.json` excluded.
- `--demo-fake` (`dataworker/api/demo_fake.py`) wires the real pipeline, run manager and event log
  over an in-memory sqlite table and a scripted model: submit, a clarification for "revenue"
  questions (pick `a`, `b` or `c`), then a report whose plan and SQL carry the label
  "scripted sample". Every other question gets the same scripted plan. Flags: `--host`, `--port`.
- `?mock=1` runs a scripted fake backend inside the page (same JSON shapes, nothing to start).
  Try "What was the total revenue in 2017?" (pauses for a clarification) and "Do orders delivered
  later than estimated get lower review scores?" (a repair, then a report). Extras: `&speed=fast`
  (or a number, 1 = realistic), `&seed=revenue|late` starts that run on load, `&auto=1` answers the
  clarification with the suggested option.
- `?api=http://127.0.0.1:7860` talks to an API on another origin (default: same origin). Set
  `CORS_ORIGINS` on the API for that.
- "Auto-answer clarifications" is done by the page: when the run pauses it sends the suggested
  option (`POST /answer`). The API has no non-interactive option.
- Recent runs are kept in `localStorage` per API base (memory only in mock mode).

## API contract the client relies on

`dataworker/web/contract.json` is the declarative list of shapes (type tokens, `?` = nullable,
`[x]` = array, `enum:a|b`). `api.js` is the only module that knows the calls; the shapes come from
[api.md](api.md):

| Call | Shape |
|---|---|
| `POST /runs` | `{objective}` (options only `max_steps`, `max_tokens`, `max_seconds`) -> 202 `{run_id, status, created, links}` |
| `GET /runs/{id}` | `{run_id, objective, status, phase, budgets_used {steps, tokens, elapsed_s, retries_total} or null, last_seq, question, report (markdown string), report_kind, error, artifact_count, ...}`; `question` is plain text while `paused` |
| `GET /runs/{id}/events` | SSE: `event: run_event` frames (`id` = seq, `data` = `{seq, ts, event_type, node, payload, payload_truncated, input_tokens, output_tokens, duration_ms}`), then `event: end` `{status, reason, last_seq}` when the run finished or paused. No `?after=` on the stream URL (that returns JSON); `EventSource` resumes with `Last-Event-ID`. After answering, the page opens the stream again and drops events it already has by `seq` |
| `GET /runs/{id}/events?after=N` | polling fallback: `{run_id, status, events, next_after, done}` |
| `POST /runs/{id}/answer` | `{answer}` -> 202 `{run_id, status}`; one string, an option id (`b`) or free text; several questions: one `q1: b` line each |
| `POST /runs/{id}/cancel` | `{run_id, status}` |
| `GET /runs/{id}/artifacts` | `{run_id, artifacts: [{artifact_id, row_count, truncated, tables}]}` |
| `GET /runs/{id}/artifacts/{id}` | `{artifact_id, run_id, row_count, truncated, sql, tables, elapsed_ms, preview: {columns, rows, preview_rows, preview_truncated}}` |
| errors | `{error: {code, message}}` |

Statuses: `pending, running, paused, cancelling, cancelled, succeeded, failed, partial`.

Clarification is a `checkpoint` event with `payload.kind = clarification_asked` and
`payload.questions = [{id, term, text, options: [{id, label, metric}], default}]`; it is closed by
`clarification_resolved` (answered), `clarification_assumed` (non-interactive default) or
`clarification_skipped`. Other events render from `docs/run-events.md` and `docs/pipeline.md`:
`node_start/end`, `llm_call`, `tool_call/tool_result` (`run_sql` rows merge call and result by
`step_id` + `attempt`), and `tool_result` kinds `run_started, schema_explored, plan_saved,
replan_*, repair_attempt, repair_escalated, verification, verified, final_report,
ambiguity_assumed`. Unknown events show as a plain row. Reports name artifacts as `art-<hex>` in
code spans; the console turns those into links that open the preview.

The same file is checked against the real app (offline fakes) by `tests/api/test_web_contract.py`
and against the mock backend by the node tests below.

## Tests

```bash
node --test dataworker/web/test/render.test.mjs
```

Covers the mock fixtures (every event type and kind is handled by the renderer), the reducer, the
markdown parser (HTML stays text, unsafe links dropped), redaction, and the mock backend's shapes
and clarification flow against `contract.json`. The Python side is
`uv run pytest tests/api/test_web_contract.py tests/api/test_demo_fake.py`.

## Safety

All server text is set with `textContent`; the markdown renderer builds DOM nodes and only allows
`http(s)`, `mailto` and `artifact:` links. Payloads are masked again client-side before display.
Fonts load from Google Fonts when online and fall back to system fonts offline.
