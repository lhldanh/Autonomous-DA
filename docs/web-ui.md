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
  (or a number, 1 = realistic), `&seed=revenue|late|fanout` starts that run on load, `&auto=1` answers the
  clarification with the suggested option.
- `?api=http://127.0.0.1:7860` talks to an API on another origin (default: same origin). Set
  `CORS_ORIGINS` on the API for that.
- "Auto-answer clarifications" is done by the page: when the run pauses it sends the suggested
  option (`POST /answer`). The API has no non-interactive option.
- A third scripted run, "How did monthly order volume develop in 2017, and which categories drove it?"
  (`&seed=fanout`), fans out into three parallel investigators, one of which times out and is
  retried by a fourth; its report has a monthly line chart, a bar chart, grouped bars, claim
  sentences that cite results and a claim-coverage line. Use it to try the Trace tab and the charts.
- Recent runs are kept in `localStorage` per API base (memory only in mock mode).

## API contract the client relies on

`dataworker/web/contract.json` is the declarative list of shapes (type tokens, `?` = nullable,
`[x]` = array, `enum:a|b`). `api.js` is the only module that knows the calls; the shapes come from
[api.md](api.md):

| Call | Shape |
|---|---|
| `POST /runs` | `{objective}` (options only `max_steps`, `max_tokens`, `max_seconds`) -> 202 `{run_id, status, created, links}` |
| `GET /runs/{id}` | `{run_id, objective, status, phase, budgets_used {steps, tokens, elapsed_s, retries_total} or null, last_seq, question, report (markdown string), report_kind, error, artifact_count, trace_url, ...}`; `trace_url` is null unless Langfuse is configured, and the run page then shows an "Open trace in Langfuse" button (http/https only); `question` is plain text while `paused` |
| `GET /runs/{id}/events` | SSE: `event: run_event` frames (`id` = seq, `data` = `{seq, ts, event_type, node, payload, payload_truncated, input_tokens, output_tokens, duration_ms}`), then `event: end` `{status, reason, last_seq}` when the run finished or paused. No `?after=` on the stream URL (that returns JSON); `EventSource` resumes with `Last-Event-ID`. After answering, the page opens the stream again and drops events it already has by `seq` |
| `GET /runs/{id}/events?after=N` | polling fallback: `{run_id, status, events, next_after, done}` |
| `POST /runs/{id}/answer` | `{answer}` -> 202 `{run_id, status}`; one string, an option id (`b`) or free text; several questions: one `q1: b` line each |
| `POST /runs/{id}/cancel` | `{run_id, status}` |
| `GET /runs/{id}/agents` | `{run_id, agents: [{id, parent_id, role, status, brief_summary, result_summary, budget, usage, started_at, finished_at, findings_count, error}]}`, `[]` for single-agent runs; events also carry `agent_run_id` (nullable) |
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

## Trace tab (agent tree over SSE)

The run view has three tabs: Activity, Trace and Report. Trace (`agents.js` + `app.js`) shows:

- **Timeline strip**: one bar per agent from its start to its end (running agents grow to the last
  event time), so investigators that ran in parallel visibly overlap; bars are buttons that select
  the agent in the tree. Ticks are offsets from the first agent start.
- **Agent tree** (`role="tree"`): orchestrator -> investigators with status chip, duration, tokens,
  findings, a retry marker when the same plan step ran again under the same parent, budget meters
  (`role="meter"`, tokens / steps / SQL calls, only for caps the agent has) and the error text.
  Keys: Up/Down/Home/End move, Right expands (or opens the events of a leaf), Left collapses (or
  closes events, or goes to the parent), Enter/Space toggles the agent's own event stream, which is
  the Activity rows filtered by `agent_run_id`.
- **Live updates** use the one existing event stream: events with an `agent_run_id` are folded into
  per-agent state as they arrive, and `GET /runs/{id}/agents` is re-fetched (debounced) on
  `fan_out_started`, `investigator_started`, `investigator_finished` and `fan_out_collected`.
  `buildAgentTree(apiRows, events)` merges both: the API row wins for static fields, the events
  win when they show a finish the API has not reported yet; events that arrive out of order or name
  an unknown parent still produce a tree (orphans become roots, parent cycles are broken). Without
  agent events the tab shows an explanation instead of an empty tree.
- Activity rows of a tagged event carry a small agent chip.

## Report: charts and evidence links

- **Charts** (`charts.js`) are drawn from the artifacts' preview rows as inline SVG built with
  `createElementNS` and `textContent` (no library, no `innerHTML`). `chooseChart(columns, rows)`:
  first column an ordered period (ISO date or timestamp, `YYYY-MM`, `YYYY-Qn`, `Qn YYYY`, `Mon YYYY`,
  or a bare year when the column is named year/period/month...) -> line (one per numeric column, up
  to 4); a category plus one number column -> bar; a category plus 2-4 number columns of similar
  size (within 30x) and at most 12 rows -> grouped bars; series of very different size -> bar of
  the first; one row, no numeric column, number-vs-number or more than 40 categories -> table only.
  Numeric strings (DECIMAL columns) count as numbers. Axes are "nice" (1/2/5 steps, zero baseline
  for bars), titled with the column names (unit suffix from names like `_pct`, `_days`), every mark
  has a `<title>` value tooltip, the svg has `<title>`/`<desc>`, a legend appears for several series,
  line markers differ in shape, and a "Data table" toggle swaps the chart for the table.
  Palette `--chart-1..4` (brand green, blue, vermillion, purple; lighter variants in dark mode).
  Charts re-render on resize.
- **Evidence links** (`evidence.js`): in the report, each sentence that cites an artifact
  (`` `art-...` ``, an `artifact:` link, or a plan step id such as `s1` that the run's SQL results map
  to an artifact) becomes a `.claim`. Clicking it (or its citation link, which keeps keyboard use) opens
  the cited previews and highlights the rows whose cells equal a figure in the sentence, honouring the
  sentence's rounding, percent-vs-fraction and k/M suffixes; years and whole numbers below 10 are not
  treated as figures. The matching marks in the chart are outlined too. If nothing matches (a derived
  number, or rows beyond the preview) the preview says so.
- **Claim coverage chip**: shown when the report carries the verification audit line
  (`claim coverage: A/B quantitative statements trace to a stored result (P%)`, from
  `dataworker/pipeline/report.py`).

## Tests

```bash
node --test dataworker/web/test/*.test.mjs
```

`render.test.mjs` covers the mock fixtures (every event type and kind is handled by the renderer),
the reducer, the markdown parser (HTML stays text, unsafe links dropped), redaction, and the mock
backend's shapes and clarification flow against `contract.json`. `charts.test.mjs`: scaling and
ticks, period parsing, chart type choice, layout bounds, SVG accessibility, XSS cases (`<script>`,
`onerror` in labels and cells, checked on a tiny fake DOM in `test/fakedom.mjs`).
`agents.test.mjs`: tree building from tagged events (out of order, missing parents, cycles, retries),
API/event merge, gantt bars, budget bars, the mock fan-out run. `evidence.test.mjs`: sentence
splitting, citations, figure matching, row highlighting, coverage line, hostile report text. The
Python side is `uv run pytest tests/api/test_web_contract.py tests/api/test_agents_api.py
tests/api/test_demo_fake.py`.

## Safety

All server text is set with `textContent`; the markdown renderer builds DOM nodes and only allows
`http(s)`, `mailto` and `artifact:` links. Payloads are masked again client-side before display.
Fonts load from Google Fonts when online and fall back to system fonts offline.
