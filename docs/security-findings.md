# Security findings (ADA-248)

Found while writing `tests/security/`. Severity is for a deployment exposed to untrusted users.

## Fixed in this change (each has a regression test)

| ID | Severity | Finding | Fix |
|---|---|---|---|
| SEC-01 | Low | `sql_guard` accepted statement nodes nested in a query (`WITH x AS (CACHE TABLE t)`, `REFRESH`, `ANALYZE`, `LOAD DATA`, `KILL`, `SELECT * FROM (DESCRIBE t)`). Spark's parser rejects them today, but the guard relied on that differential. | Denied statement node list added to the AST walk (`connectors/sql_guard.py`). |
| SEC-02 | Medium | Stats tools (`describe_data`, `correlation`, ...) read any artifact id with no run check: an agent (or injected instruction) could read another run's data. | Provenance `query_id` must carry the calling run's prefix, else `not_found` (`tools/stats_tools.py`). |
| SEC-03 | Medium-Low | `default_redact` missed `password=` in JDBC/libpq strings, Python reprs (`password='x'`), `Authorization: Basic`, AWS/GitHub/Slack/Google keys, JWTs, PEM keys, and leaked part of a password containing `@` in URLs. | Patterns extended; still idempotent; every repetition bounded (an unbounded prefix class in the first draft was quadratic on long input, caught by `test_redactor_is_linear_on_hostile_input`) (`events/payload.py`). |
| SEC-04a | Low | `Last-Event-ID` of 5000 digits (or Unicode digits) caused `ValueError` and HTTP 500. | ASCII digits, length-bounded, else 400 (`api/server.py`). |
| SEC-06 | Low/Medium | A reused model `call_id` made the event sink dedupe the second call's audit events (and could drop a second `record_finding`). | Gateway suffixes the call id with a content hash when the same id arrives with different content; true replays still dedupe (`tools/context.py`, `tools/gateway.py`). |
| SEC-12 | Medium | Live mode had no request body size limit (a 5 MB body was fully parsed) and no security headers; both only existed in demo-replay mode. | Middleware now always installed; live cap = max(`max_request_bytes`, 4 x `max_objective_chars` + 4 KiB) (`api/server.py`). |

## Open

| ID | Severity | Finding | Recommended fix |
|---|---|---|---|
| SEC-05 | Medium/Low | Resource-exhaustion SQL passes the guard (`range(1e12)`, `explode(sequence(1, 2e9))`, `repeat('a', 2e9)`, cross joins of ranges). Bounded only by executor timeout, row cap and the cost gate. | Reject known generator functions with large literals in the guard, or require the cost gate (dry-run plan size) in every deployment. |
| SEC-04 | Low | Unknown function names (UDFs) are accepted by the guard; safe only because no UDFs are registered. `current_user`, `assert_true`, `raise_error` also accepted (informational). | Switch the guard to a function allowlist for production connectors. |
| SEC-07 | Info | Artifact ownership is `query_id.startswith(f"{run_id}-")`; sound only while run ids are fixed length without `-` (they are: `run_` + 32 hex). | Store `run_id` in provenance and compare equality. |
| SEC-08 | Low | No Content-Security-Policy / `frame-ancestors` on the console. (strict xfail in `test_api_abuse.py`) | Add CSP `default-src 'self'; frame-ancestors 'none'` in `SecurityHeadersMiddleware` after checking the console under it in a browser. |
| SEC-09 | Info/Low | The console static mount also serves `package.json`, `contract.json`, `mock.js`, `fixture.js` and `test/*.mjs`. (strict xfail) | Serve from a build output or mount an allowlist. |
| SEC-10 | Medium (live mode) | No cap on concurrent SSE streams; each holds a worker thread until `sse_max_s` (default 3600 s), so a few dozen streams can starve the API. (strict xfail) | Per-client and global stream caps, shorter `sse_max_s`, or an async stream implementation. |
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
