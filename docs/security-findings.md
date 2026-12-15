# Security findings (ADA-248)

Found while writing `tests/security/`. Severity is for a deployment exposed to untrusted users.

## Fixed (each has a regression test)

| ID | Severity | Finding | Fix |
|---|---|---|---|
| SEC-01 | Low | `sql_guard` accepted statement nodes nested in a query (`WITH x AS (CACHE TABLE t)`, `REFRESH`, `ANALYZE`, `LOAD DATA`, `KILL`, `SELECT * FROM (DESCRIBE t)`). Spark's parser rejects them today, but the guard relied on that differential. | Denied statement node list added to the AST walk (`connectors/sql_guard.py`). |
| SEC-02 | Medium | Stats tools (`describe_data`, `correlation`, ...) read any artifact id with no run check: an agent (or injected instruction) could read another run's data. | Provenance `query_id` must carry the calling run's prefix, else `not_found` (`tools/stats_tools.py`). |
| SEC-03 | Medium-Low | `default_redact` missed `password=` in JDBC/libpq strings, Python reprs (`password='x'`), `Authorization: Basic`, AWS/GitHub/Slack/Google keys, JWTs, PEM keys, and leaked part of a password containing `@` in URLs. | Patterns extended; still idempotent; every repetition bounded (an unbounded prefix class in the first draft was quadratic on long input, caught by `test_redactor_is_linear_on_hostile_input`) (`events/payload.py`). |
| SEC-04a | Low | `Last-Event-ID` of 5000 digits (or Unicode digits) caused `ValueError` and HTTP 500. | ASCII digits, length-bounded, else 400 (`api/server.py`). |
| SEC-06 | Low/Medium | A reused model `call_id` made the event sink dedupe the second call's audit events (and could drop a second `record_finding`). | Gateway suffixes the call id with a content hash when the same id arrives with different content; true replays still dedupe (`tools/context.py`, `tools/gateway.py`). |
| SEC-12 | Medium | Live mode had no request body size limit (a 5 MB body was fully parsed) and no security headers; both only existed in demo-replay mode. | Middleware now always installed; live cap = max(`max_request_bytes`, 4 x `max_objective_chars` + 4 KiB) (`api/server.py`). |
| SEC-04 | Low | Unknown function names (UDFs, other dialects, typos) were accepted by the guard; `current_user`, `assert_true`, `raise_error` too. | Allowlist of Spark built-ins for calls sqlglot cannot type; anything else is `unknown_function` (repairable, with close-name suggestions). `register_allowed_functions()` / `DATAWORKER_SQL_EXTRA_FUNCTIONS` is the extension point. The three identity/error functions are denied (`connectors/sql_functions.py`, `sql_guard.py`). Gold-task and fixture SQL are a regression test. |
| SEC-05 | Medium/Low | Resource-exhaustion SQL passed the guard (`range(1e12)`, `explode(sequence(1, 2e9))`, `repeat('a', 2e9)`, cross joins of ranges). | Static cost/shape check: literal generator and string sizes over a bound, cross joins and joins without a linking predicate (unless one side is a provable single row), absurd LIMIT/OFFSET are `resource_limit`. Data-dependent sizes remain with the executor timeout, row cap and cost gate (`connectors/sql_cost.py`, `docs/sql-safety.md`). |
| SEC-08 | Low | No Content-Security-Policy / `frame-ancestors` on the console. | CSP `default-src 'self'; script-src 'self'; frame-ancestors 'none'` (plus fonts, `data:` images, `connect-src` extendable by `CSP_CONNECT_SRC`) on every response except `/docs`; the console had one inline style attribute (moved to `app.css`) and was checked in a browser in mock and live-demo modes; `Referrer-Policy` and `Permissions-Policy` were already set (`replay/guard.py`). |
| SEC-09 | Info/Low | The console static mount also served `package.json`, `contract.json` and `test/*.mjs`. | `AllowlistStaticFiles`: only `index.html`, `app.css`, root `*.js` and `assets/**` media/json; dotfiles, source maps and everything else are 404 (`api/static.py`). |
| SEC-10 | Medium (live mode) | No cap on concurrent SSE streams; each held a worker thread until `sse_max_s`. | Global (`sse_max_streams`, 32) and per-client (`sse_max_streams_per_client`, 4) caps: 429 `too_many_streams` with `Retry-After`; the live stream is now async (no pool thread while idle) and the slot is released on end, error, cancel or disconnect (`api/streams.py`). |

## Open

| ID | Severity | Finding | Recommended fix |
|---|---|---|---|
| SEC-07 | Info | Artifact ownership is `query_id.startswith(f"{run_id}-")`; sound only while run ids are fixed length without `-` (they are: `run_` + 32 hex). | Store `run_id` in provenance and compare equality. |
| SEC-11 | Medium (by design) | The live API has no authentication or per-user authorization; any client that can reach it can start runs and read all runs and artifacts by id. Run ids are unguessable but not secrets. | Deploy behind an authenticating proxy, or add an auth dependency and bind runs to a principal. |
| SEC-13 | Info | Rate limiting covers run creation only; cancel/answer/resume on an existing run id are not limited. | Add the limiter to the write dependency if abuse is observed. |
| SEC-14 | Info | The verifier's "artifact ops" tools do not exist in the registry yet, so its allowlist is read-only SQL, stats and `execute_python`. | Add them to the `verifier` allowlist when the toolset lands. |

## Verified robust (no finding)

Phase/role/tool-name spelling tricks and malformed or deeply nested JSON args at the gateway; the
SQL corpus at guard, validator and executor level; CORS (no wildcard, no credentials, preflight
for other methods and headers rejected); the rate limiter ignoring `X-Forwarded-For` unless
trusted; artifact and run id traversal; static mount traversal variants; the renderer against 45
XSS payloads; the memory gate against unicode look-alike, zero-width, bidi and full-width
injection text.
