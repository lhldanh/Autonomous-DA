# Web run console

A Vite + React + TypeScript app in `web/` (plain CSS, no UI framework; React is the only runtime
dependency besides `react-dom`). It composes a run, streams its events, answers clarifications and
shows the report, the agent trace and the memory review page. The API serves its build output.

## Open it

```bash
npm --prefix web ci && npm --prefix web run build   # once: writes web/dist (not committed)
uv run python -m dataworker.api --demo-fake         # http://127.0.0.1:7860/  (offline, scripted sample)
uvicorn dataworker.api:app --port 7860              # the real runtime; the same page at /
npm --prefix web run dev                            # Vite dev server on :5173; use ?mock=1 or ?api=http://127.0.0.1:7860
```

- The API app mounts `web/dist` (or `$WEB_DIST_DIR`) at `/` after every API route
  (`dataworker/api/static.py`): `/` is `index.html`, hashed bundles live under `/assets`,
  directories are not listed, unknown paths use the JSON 404 body, `/healthz` and `/docs` are
  unaffected. Without a build the API still starts and logs a warning. The Docker images build the
  console in a Node stage (`infra/Dockerfile`, `infra/Dockerfile.replay`) and copy only `web/dist`.
- Routes are hash routes (`#/`, `#/runs`, `#/run/<id>`, `#/memory[/<id>]`), so the server needs no
  history fallback and a reload of a run page works.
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
- "Auto-answer clarifications" is done by the page: once the run view says `paused` it sends the
  suggested option (`POST /answer`). The API has no non-interactive option.
- A third scripted run, "How did monthly order volume develop in 2017, and which categories drove it?"
  (`&seed=fanout`), fans out into three parallel investigators, one of which times out and is
  retried by a fourth; its report has a monthly line chart, a bar chart, grouped bars, claim
  sentences that cite results and a claim-coverage line. Use it to try the Trace tab and the charts.
- Recent runs are kept in `localStorage` per API base (memory only in mock mode).
- Replay demo: against a server with `DEMO_REPLAY_ONLY=1` (`GET /demo/runs` answers) the start page
  shows the recorded-run catalog and a speed selector instead of a free-text box, and a replay can
  be paused and resumed from its run page ([replay.md](replay.md)).
- A `failed` or `partial` run has a "Resume run" button (`POST /runs/{id}/resume`).
- Data sources: when the server enables uploads or live databases the start page has a picker
  (upload a file, connect a read-only database, accept or reject inferred joins, unlock with the
  data source token); the chosen source is sent as `options.datasource_id`.
- Memory review (`#/memory`): list by status and kind, search, provenance link to the source run,
  approve, re-approve, reject, edit and delete (with a confirm). `X-Memory-Admin-Token` is typed in
  the page and kept in `sessionStorage` for the tab only. Servers with the feature off
  (`memory_admin_disabled`, `demo_replay_only`, `memory_unavailable`) show an "unavailable" state.
  A run's "Memories used" section links to the memories it was given.

## Source layout

| Path | What |
|---|---|
| `web/contract.json` | declarative list of API shapes; the source of truth (below) |
| `web/src/api/` | `contract.gen.ts` (types generated from the contract, checked in), `client.ts` (the only module that makes calls: HTTP, SSE with polling fallback, tokens), `types.ts` |
| `web/src/lib/` | pure logic, no React: `events.ts` (reducer and one row per event kind), `markdown.ts`, `charts.ts`, `evidence.ts`, `agents.ts`, `memory.ts`, `urls.ts` |
| `web/src/run/controller.ts` | `RunController`: loads a run, follows the stream, re-fetches agents, answers, cancels, resumes (read with `useSyncExternalStore`) |
| `web/src/components/`, `pages/`, `app/` | React components, pages (composer, runs, run, memory) and the shell |
| `web/src/mock/` | the scripted backend behind `?mock=1` |

## API contract the client relies on

`web/contract.json` is the declarative list of shapes (type tokens, `?` = nullable,
`[x]` = array, `enum:a|b`). `web/src/api/client.ts` is the only module that knows the calls; the shapes
come from [api.md](api.md):

| Call | Shape |
|---|---|
| `POST /runs` | `{objective}` (options `max_steps`, `max_tokens`, `max_seconds`, `datasource_id`) -> 202 `{run_id, status, created, links}` |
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

The same file is checked against the real app (offline fakes) by `tests/api/test_web_contract.py`,
against the mock backend by `web/src/mock/mock.test.ts`, and it generates the client types.

## Trace tab (agent tree over SSE)

The run view has three tabs: Activity, Trace and Report. Trace (`lib/agents.ts`, `components/TracePanel.tsx`) shows:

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

- **Charts** (`lib/charts.ts`, `components/Chart.tsx`) are drawn from the artifacts' preview rows as inline SVG
  elements rendered by React (no library, no HTML strings). `chooseChart(columns, rows)`:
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
- **Evidence links** (`lib/evidence.ts`): in the report, each sentence that cites an artifact
  (`` `art-...` ``, an `artifact:` link, or a plan step id such as `s1` that the run's SQL results map
  to an artifact) becomes a `.claim`. Clicking it (or its citation link, which keeps keyboard use) opens
  the cited previews and highlights the rows whose cells equal a figure in the sentence, honouring the
  sentence's rounding, percent-vs-fraction and k/M suffixes; years and whole numbers below 10 are not
  treated as figures. The matching marks in the chart are outlined too. If nothing matches (a derived
  number, or rows beyond the preview) the preview says so.
- **Claim coverage chip**: shown when the report carries the verification audit line
  (`claim coverage: A/B quantitative statements trace to a stored result (P%)`, from
  `dataworker/pipeline/report.py`).

## Tests and checks

```bash
cd web
npm run typecheck     # tsc, strict
npm run lint          # ESLint; bans dangerouslySetInnerHTML, innerHTML and friends
npm test              # Vitest + Testing Library on jsdom
npm run build         # tsc + vite build -> web/dist
```

The `web` CI job runs the same four commands. What the suites cover:

- `src/api/contract.test.ts`: the types in `contract.gen.ts` are regenerated from `contract.json`
  and compared to the committed file, so the client's types and the contract cannot diverge (fix
  with `npx vitest -u` after changing the contract). `src/mock/mock.test.ts` checks the mock
  backend's shapes and the clarification flow against the same file; the Python side checks the real
  app (`tests/api/test_web_contract.py`).
- `src/api/client.test.ts`: requests, error mapping, the memory and data source token headers,
  SSE de-duplication, and the fall-back to `?after=` polling.
- `src/lib/*.test.ts`: reducer (every fixture event is handled; one test per event kind), markdown,
  charts, evidence, agents, memory and URL helpers.
- `src/app`, `src/pages`, `src/components`: the composer, a full mock run (clarification, report,
  trace), auto-answer, cancel, resume, memories used, the Langfuse link, recent runs per API base,
  replay mode, the memory page, the report tab, SVG charts, tree keyboard navigation, data sources.
- `src/security/xss.test.tsx`: the 47-payload XSS corpus rendered through `<Markdown>` in a real DOM, a
  whole run with hostile data in every field, and source guards. `tests/security/test_web_source.py`
  repeats the source guards without Node.

## Safety

All server text is rendered as React text nodes. The markdown renderer builds React elements from
an AST (no HTML passthrough); every `href` goes through `safeHref` (http(s) and `#/` only;
`javascript:`, `data:`, `mailto:` and relative paths become plain text), external links get
`rel="noopener noreferrer"`, and the Langfuse link needs an http(s) `trace_url`. Payloads are masked
again client-side before display. The build has no inline script, so the CSP (`script-src 'self'`)
holds. Fonts load from Google Fonts when online and fall back to system fonts offline.
