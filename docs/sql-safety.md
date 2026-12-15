# SQL safety: defence in depth

The agent writes Spark SQL. Nothing it writes is trusted. Four layers each assume the one
above them has failed.

| # | Layer | Where | Covers |
|---|-------|-------|--------|
| 1 | DB role / mounts | Postgres role `analyst_ro` (SELECT only, `default_transaction_read_only`), read-only file mounts | Writes, DDL, access to other schemas. **The only layer that is a real security boundary.** |
| 2 | AST validator | `dataworker/sql` (`validate_sql`), `connectors/sql_guard.py` | One statement, SELECT only, no path reads or table functions outside an allowlist, only catalog tables and columns. Reports all problems with codes and hints. |
| 3 | Function deny list | `DENIED_FUNCTIONS` in `sql_guard.py` | JVM reflection, file path leaks, Postgres file/large-object/`dblink` access, `pg_sleep`, sequence side effects, `query_to_xml`-style "run this string" functions. |
| 4 | Limits | `dataworker/execution` (`SafeExecutor`) | Statement timeout and cancel, row cap, preview `LIMIT`, optional EXPLAIN cost gate, bounded output to the LLM. |

Connectors have no write path. Query results are written to Parquet artifacts by
`SafeExecutor` (trusted code, polars), never by the engine; the agent only sees an
`artifact_id`, a summary and a short head.

## What each layer does NOT cover

1. **DB role**: does not stop expensive reads, nor reads of everything the role may `SELECT`
   (no row-level or PII policy). It cannot enforce a timeout the engine ignores.
2. **Validator**: parsing differences between sqlglot and the real engine are possible (a
   statement sqlglot sees as one SELECT but Spark executes differently). Column checks are a
   repair aid: with `LATERAL VIEW`, table functions or struct field access they stay silent.
   Only unqualified tables are accepted; schema-qualified names are rejected.
3. **Deny list**: a list of known-bad names. It cannot know functions it was never told about,
   so it is not the control for anything the role can do. It is deliberately broad for
   Postgres names in case a pass-through connector is added later (today Spark JDBC pushes
   down only filters/aggregates/limits, not arbitrary function calls).
4. **Limits**: the timeout is only as good as the connector's cancel (Spark job-group cancel;
   JDBC also has a driver timeout). The cost gate only works if the plan carries statistics.
   Row caps bound what is returned, not what is scanned. Artifacts store decimals, dates and
   timestamps as strings because connectors return JSON-safe values.

## Preview mode

`SafeExecutor.execute(sql, preview=True)` injects (or lowers) `LIMIT n` on the outermost query,
including set operations. Aggregates are limited too: proving "one row" statically is brittle
and a redundant LIMIT is free. A `LIMIT` inside a subquery does not count.

## Errors

Failures raise `ExecutionError` with `code`, `message` (repair oriented, includes close-match
suggestions for unknown tables/columns), `retryable` (same request may succeed) and
`repairable` (a changed query may succeed).

## Result types

Connectors keep a JSON-safe boundary: DECIMAL cells are strings (`"705220.61"`) and the column type is a string such as `decimal(38,2)`. `SafeExecutor` (`to_frame`) is the one place that turns them into numbers, using only the column's declared `data_type` (never by guessing at a string's content), via `dataworker/connectors/typing.py`:

| declared type | artifact (polars / Parquet) |
| --- | --- |
| `decimal(p, s)`, `p <= 15` (bare `decimal` = `decimal(10,0)`) | `Float64` (exact: 15 digits fit a float64) |
| `decimal(p, s)`, `15 < p <= 38` | exact `Decimal(p, s)` (Parquet decimal128) |
| `decimal(p, s)`, `p > 38` | string (polars cannot hold it) |
| integer types sent as strings | `Int64` |
| string, boolean, date, timestamp | unchanged (`'01310'` stays `'01310'`) |

Verification, stats tools, the Python tool, compaction and the report read typed artifacts, so none of them parse numeric strings. `head` cells of exact decimals stay strings (JSON-safe). The eval comparator reuses the same helper with `decimals_as_float=True`. A cell that does not parse is left as is, and `ColumnSummary.data_type` keeps the declared type.
