# SQL repair loop (ADA-63)

Code: `dataworker/repair/`. The loop runs one SQL attempt, classifies the outcome, and either
accepts it, asks the model for a repaired query, or **escalates** to the orchestrator (a
Verify -> Plan retry). It never raises for model mistakes.

```
generate_fn() -> execute -> classify -> ok? -> done
                                |
                 repairable? --no--> escalate (or accept a legitimately empty result)
                                |
                 budget/attempts left? --no--> escalate
                                |
                 repair prompt -> model -> extract SQL -> same SQL as before? --yes--> escalate
                                |
                                +--> execute (validated first) ...
```

## Classification (ADA-64)

`dataworker/repair/classify.py`. Validator issue codes are used when present; otherwise the
executor error code and message decide.

| Class | Source (examples) | Repairable by the model? | Action |
|---|---|---|---|
| `ok` | rows, nothing fishy | n/a | return result |
| `syntax` | `parse_error`, `empty`, `multiple_statements`, `table_function`, Spark `ParseException`, no SQL produced | yes | repair prompt with the parse error |
| `unknown_reference` | `unknown_table`, `unknown_column`, `qualified_table`, `not_found`, `cannot resolve`, `UNRESOLVED_*` | yes | repair prompt with "Did you mean" suggestions + schema slice |
| `semantic` | other `invalid_query`: type mismatch, ambiguous reference, GROUP BY, division by zero, cast failure | yes | repair prompt with the error text |
| `policy` | `not_select` (write/DDL), `forbidden_construct`, `path_read`, `denied_function`, read-only violation | **no** | stop at once, no model call; escalate with replan advice. Wins over other issues in the same statement |
| `timeout_or_cost` | `timeout`, `cost_limit_exceeded` | yes (by narrowing) | prompt says to filter/aggregate/select fewer columns; identical SQL is rejected |
| `source_unavailable` | `source_unavailable`, `cancelled`, `artifact_write_failed`, `internal` | no | escalate; the adapter asks for `retry_execute` rather than a replan |
| `empty_result` | valid SQL, 0 rows | only if a heuristic finds a cause | see below; without evidence the empty result is accepted with a warning |
| `suspicious_result` | valid SQL, result looks wrong | yes | repair prompt with the evidence |

### Empty-result heuristics

Applied to the parsed SQL, using the optional `TaskContext` facts:

* a string literal compared to a column with known `enum_values`: wrong casing or unknown value;
* an ISO date literal outside `data_ranges[column]` (or the fallback `date_range`);
* an injected `ValueProbe` says a literal never occurs in its column (at most 3 probes, one row
  each, run by the caller through the safe executor; `None` = unknown = no evidence);
* three or more plain inner joins: suggest a LEFT JOIN to find which one drops rows.

### Suspicious-result heuristics (`ClassifierConfig`)

| Heuristic | Rule |
|---|---|
| all NULL | every column has `null_count == row_count` |
| zero sum | one row, query has `SUM(`/`AVG(`, every column min = max = 0 |
| join fan-out | query joins, has no GROUP BY/DISTINCT/aggregate, `row_count >= 20` and either `row_count > 1.5 x left_key_distinct`, or the `key_column` has `distinct x 1.5 < row_count` |

Counts from a truncated result are lower bounds, so the rules stay valid.

## Loop (ADA-65)

`RepairLoop(generate_fn, executor, classifier, max_attempts=3, model=..., budget=..., event_sink=...)`.

* **Prompt** (`prompts.py`, `RepairPromptBuilder` protocol so the text2sql templates can replace
  it): question, previous SQL, class + error code + message + suggestions, schema slice from the
  caller, one line per earlier failed attempt (last 5), and an explicit instruction to change
  the query.
* **No data leaks**: only error text, SQL and schema go in. Every free-text field is
  secret-redacted (`events.payload.default_redact`), whitespace-collapsed and capped (error 600
  chars, SQL 4000, schema 6000, history line 160). A data-like payload in an error message is
  cut.
* **Validation**: `SafeExecutor.execute` validates before touching the connector, so an
  invalid repaired statement costs no query.
* **Duplicate detection**: SQL is normalized (sqlglot, Spark dialect) and compared with every
  earlier attempt; a repeat stops the loop immediately.
* **Budget**: `RepairBudget(max_tokens=20_000, max_seconds=120)`, checked before each model
  call. Tokens come from `usage_metadata` (estimated from text length if absent).
* **Records**: each try is an `Attempt` (sql hash, class, error code, outcome, tokens), with
  no SQL text or rows.
* **Events**: `EventType.TOOL_RESULT` with node `repair` and payload `kind` of
  `repair_attempt` or `repair_escalated` (no new DB enum value, no migration). Sink errors are
  swallowed; no `run_id` means no events.

## Escalation (ADA-66)

`RepairOutcome(status="escalate", reason, attempts, suggestions_for_replan, failure_class,
result)` is returned when: the class is not repairable, `max_attempts` is reached, the model
repeats SQL / returns none / fails, or the budget is spent. If a result exists (e.g. still
empty) it is attached.

`to_node_errors(outcome)` returns a `NodeResult`: `verdict=REPLAN` (`RETRY_EXECUTE` for
`source_unavailable`), short `errors` (reason and replan hints, capped), one `FindingRef`, and
`tokens_used`. On success it returns the token spend, any warnings as `errors`, and a finding
only if repair was needed. The Verify -> Plan retry then spends the orchestrator's normal retry
budget.

## Not done

Wiring into the real Execute node and the text2sql schema-slice builder; a concrete
`ValueProbe`; year-function and `BETWEEN` date checks.

## Python and statistics tools

`execute_python` and the statistics tools have their own repair path, off by default (`PIPELINE_PYTHON_REPAIR`). It is described in `docs/sandbox.md` (section "Python repair loop").
