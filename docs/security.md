# Security model and test index

Scope: the analysis service (API, pipeline, tool gateway, SQL execution, memory, console). Threat
model in one paragraph: **everything that is data is hostile** (column values, schema
descriptions, memory text, report text, model replies, request bodies, headers, run and artifact
ids), the model itself is **untrusted for authorization** (it can be talked into any call), and the
operator is trusted. Single tenant: the live API has no authentication, so deploy it behind a
trusted network or proxy (see `docs/security-findings.md`, SEC-11).

## What is enforced where

| Concern | Enforced by | Notes |
|---|---|---|
| Only a read-only `SELECT` ever reaches a connector | `connectors/sql_guard.py` (sqlglot AST, denied nodes and functions, function allowlist `sql_functions.py`, static cost/shape check `sql_cost.py`), `sql/validator.py`, `SafeExecutor` validates before the connector | `docs/sql-safety.md`. Fails closed on parse errors; never echoes the payload. |
| Which agent may call which tool in which phase | `ToolSpec(agents, phases)` + `PolicyGateway` (typed args, size caps, budgets) | Denied calls never run the tool and do not consume budget. `docs/tools.md`. |
| Artifacts belong to a run | provenance `query_id` run prefix, checked by stats tools, `record_finding`, API artifact routes | Relies on server-generated fixed-length run ids (SEC-07). |
| Audit trail | every gateway call emits `tool_call` / `tool_result` with a content-distinct call id | A reused model call id cannot hide a second call (SEC-06). |
| Prompt injection from data | data only ever travels in Human/Tool messages; system prompts are built from constants; memory is quoted, escaped and wrapped in an untrusted block; strict reply schemas | Models cannot widen tools: the bound toolset is constant and the gateway re-checks. |
| Verdicts cannot be talked up | `combine` takes the worst severity; the verifier can only downgrade; invalid replies are `uncertain` | `docs/verification.md`. |
| Secrets | `events/payload.py::default_redact` on events, API views, replay fixtures, memory gate | Key-name and value-shape rules, idempotent. Connector credentials are `SecretStr`. |
| Memory poisoning | write gate (`memory/gate.py`, `safety.py`): unicode tricks, injection, secrets, PII, URLs, evidence, caps; candidates only until a human approves; workspace-scoped store | `docs/memory.md`. |
| Code execution | sandbox contract (`tests/sandbox/contract.py`) | Covered by its own suite; `docs/sandbox.md`. Not duplicated here. |
| HTTP surface | body-size middleware and security headers (both modes), CORS allowlist without credentials, per-client rate limit on run starts, read-only demo mode (403 on writes), digit-only cursors, static mount rooted at `dataworker/web` and limited to an allowlist of web assets, CSP / Referrer-Policy / Permissions-Policy, caps on concurrent SSE streams | `docs/api.md`. |
| Rendering | `web/src/components/Markdown.tsx`: React text nodes, a fixed element set, `safeHref` (http(s) and `#/` only); no `dangerouslySetInnerHTML` (ESLint rule and tests) | `docs/web-ui.md`. |

## Test index (`tests/security/`, offline, no integration marks)

| File | What it attacks |
|---|---|
| `test_sql_cost_and_functions.py` | SEC-05 resource-exhaustion shapes (huge generators, string blow-ups, cross joins, absurd LIMIT/OFFSET) and SEC-04 unknown functions are rejected with repairable codes; extension point; every gold reference SQL and stored fixture SQL still passes |
| `test_sql_bypass.py` + `sql_corpus.py` | ~150 payloads (stacked/nested statements, CTE writes, file export/read, JVM/UDF, session/admin, catalog escapes, parser stress); guard, validator and executor each reject; legitimate queries still pass; every denied function in 13 positions |
| `test_tool_gateway_abuse.py` | phase/role/tool-name spelling tricks, role matrix, cross-run artifact ids (stats tools, `record_finding`), traversal ids, oversized/malformed args, audit events, call-id reuse, budgets |
| `test_prompt_injection.py` + `payloads.py` | injection corpus in column values, critic/verifier/repair/reflect inputs, schema descriptions, report text; asserts message structure and refused tool calls |
| `test_memory_poisoning.py` | gate corpus (injection, unicode tricks, secrets, PII, URLs), workspace isolation, evidence, flood cap, read-path quoting of rows inserted behind the gate |
| `test_safety_multilingual.py` | write-gate injection phrases in other languages and inside base64 / hex, with ordinary non-English text still passing |
| `test_sandbox_escapes.py` | AST gate misses (aliases, `attrgetter`, re-exported `sys`/`os`, `polars.io`), `ctypes` reached through code labelled as a library file, and the same escapes run against the local and Docker sandboxes with a host canary |
| `test_memory_reflection_poisoning.py` | reflector candidates: injection from data columns and tool results, secret/PII redaction, cross-workspace isolation |
| `test_secret_leakage.py` | credential shapes through the redactor, sinks, tool audit log, replay fixtures, API views, tracebacks |
| `test_api_abuse.py` | body limits, rate limit, read-only demo mode, artifact/run id scoping, CORS, Last-Event-ID, static traversal, headers (CSP), static allowlist, SSE stream caps |
| `test_web_source.py` | static guard (no Node needed): no `dangerouslySetInnerHTML`, `innerHTML`, `eval` or `srcdoc` in `web/src`, ESLint bans them, hrefs go through `safeHref`. The 47 XSS payloads run through the React components in the `web` CI job (`web/src/security/xss.test.tsx`) |
| `test_docs_index.py` | this table lists only files that exist, and every file is listed |

Related suites: `tests/sandbox/` (sandbox contract and local runner: escape basics), `tests/verification/test_agent.py` (verifier
isolation, forbidden tools, timeouts), `tests/connectors/` (guard unit tests), `web/test/`.

## Strict xfails

There is none at the moment (SEC-04, 05, 08, 09, 10 were closed). An open finding is encoded as `xfail(strict=True)`: the suite stays green, and fixing the issue
turns the test into an unexpected pass that fails the build until the marker is removed. Search
for `SEC-` in `tests/security/`.
