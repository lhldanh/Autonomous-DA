# LLM call queue and scan budget (ADA-195, ADA-166)

## LLM call queue (`dataworker/llm/queue.py`)

One `LlmCallQueue` per process sits between every `ManagedChatModel` and the provider, so the
planner, critic and parallel investigators share the provider's limits instead of each retrying
alone. `get_chat_model` itself stays queue-free unless you pass `queue=` (or set
`ManagedChatModel.queue`), but `build_pipeline` wires it: with `PipelineConfig.llm_max_concurrency`
> 0 (default 4, from `LLM_MAX_CONCURRENCY`) every `ManagedChatModel` its model factory returns is
routed through one process-wide queue per distinct limit set (`llm_queue=` overrides it), and a
cancelled run's waiting calls are dropped. Set `PIPELINE_LLM_MAX_CONCURRENCY=0` for the old
behaviour. See `docs/pipeline.md`.

```python
from dataworker.llm import get_chat_model, shared_queue

queue = shared_queue(settings)  # built once from the LLM_* settings below
model = get_chat_model(settings, caller="planner", queue=queue)
queue.cancel_run(run_id)  # drop that run's waiting calls (LlmQueueCancelled)
queue.stats()  # dict: calls, retries, depth, waits, timeouts, ...
```

What it does, per attempt:

- **Concurrency**: at most `LLM_MAX_CONCURRENCY` provider requests in flight (default 4).
- **Rate limits**: token buckets for requests and tokens per minute (`LLM_REQUESTS_PER_MINUTE`,
  `LLM_TOKENS_PER_MINUTE`, unset = unlimited). Tokens are charged with a ~4 chars/token estimate
  at admission and trued up to the provider's reported usage afterwards (overshoot becomes debt).
- **Order**: lowest priority number first (planner 0, critic/verifier/reporter 1, investigator 2,
  background 3, derived from the `caller` label), FIFO inside a priority. Only the head of the line
  is admitted, so a large request is not starved by small ones. Priority is strict: a stream of
  planner calls delays investigators (there is no aging).
- **429/503**: `Retry-After`, `retry-after-ms` or `x-ratelimit-reset-requests|tokens` is honoured
  (capped by `max_retry_after_s`, 60 s); without a hint, exponential backoff with full jitter.
  The pause is applied to **all** admissions (the limit is shared), the sleep happens outside the
  slot, and after `LLM_MAX_ATTEMPTS` the call raises `LLMRetryExhausted`.
- **Bounded wait**: waiting longer than `LLM_QUEUE_MAX_WAIT_S` (default 120) raises
  `LlmQueueTimeout`. It is final (not retried) and shows up as a failed `UsageEvent`.
- **Cancellation**: `cancel_run(run_id)` wakes and drops that run's waiting calls and refuses its
  new ones until `clear_run(run_id)`. `cancel_agent(agent_run_id)` does the same for one agent
  run (calls are tagged with `call(..., agent_id=...)`; `ManagedChatModel` uses the ambient
  `agent_scope`), so a timed-out investigator loses its queued calls while its siblings' calls
  continue (`clear_agent`, or `clear_run`, lifts it). A request already on the wire is not
  interrupted.
- **Metrics**: `on_event` receives plain dicts (`{"kind": "llm_queue", "outcome":
  "completed|rate_limited|timeout|cancelled", "wait_s", "attempt", "queue_depth", "run_id", ...}`)
  ready to be written as run events; `stats()` has the aggregates.

Only 429/503 are retried by the queue. Timeouts, 5xx and connection errors stay with
`ManagedChatModel`'s retry loop, which takes a fresh queue slot per attempt (the two never multiply
on the same error).

### Timeouts and retries: settings and recommendation

| Setting | Default | Meaning |
| --- | --- | --- |
| `LLM_TIMEOUT_S` | 60 | per-request timeout |
| `LLM_MAX_ATTEMPTS` | 5 | attempts per logical call (retry loop and 429 loop) |
| `LLM_BACKOFF_BASE_S` / `LLM_BACKOFF_MAX_S` | 1 / 30 | backoff ceiling = min(max, base * 2^(n-1)), full jitter |
| `LLM_MAX_CONCURRENCY` | 4 | in-flight requests (queue only) |
| `LLM_REQUESTS_PER_MINUTE`, `LLM_TOKENS_PER_MINUTE` | unset | provider tier limits (queue only) |
| `LLM_QUEUE_MAX_WAIT_S` | 120 | longest wait for admission (queue only) |

The 129 s planner call seen in a real run is one 60 s timeout, a ~1 s backoff and a slow second
attempt. `worst_case_latency_s(timeout, attempts, base, max)` gives the bound without queueing
(5 attempts at 60 s: 315 s). Recommendation: for reasoning models set `LLM_TIMEOUT_S=120` and
`LLM_MAX_ATTEMPTS=3` (worst case ~243 s, fewer wasted full-length retries); set the two per-minute
limits to ~80% of the provider tier and `LLM_MAX_CONCURRENCY` to 2-3 locally. Defaults are
unchanged so existing behaviour is the same.

## Scan budget (`dataworker/tools/cost.py`)

`estimate_query_cost(connector, sql)` returns a `CostEstimate(scan_bytes, partitions, files,
est_rows, confidence, method, tables, notes)` **without running the query**. It never raises.

| Source | How | Method / confidence |
| --- | --- | --- |
| File sources with hive partitions | file sizes per partition directory (`partition_stats`, listing only), minus partitions ruled out by simple predicates | `partition_pruning` / `partition_listing`, medium |
| Table with only a size | `TableInfo.size_bytes` | `table_size`, low |
| Plan with statistics (e.g. JDBC) | `EXPLAIN` text `sizeInBytes` / `rowCount` | `explain_stats`, low |
| Nothing known | `scan_bytes=None` | `jdbc_heuristic` / `unknown` |

Pruning understands `=`, `<>`, `<`, `<=`, `>`, `>=`, `IN (literals)` and `BETWEEN` on partition
columns, joined by `AND`, per SELECT scope (CTEs and subqueries included). `OR`, `NOT`, functions
on the column and non-literal values are not analysed, so they never prune (the estimate stays an
upper bound). A table joined twice counts twice. Parquet column pruning, other filters and LIMIT
early-stop are not credited, so the number is a ceiling, labelled `approximate` (Spark has no real
dry run). Parquet footers are not read: pyarrow is not a dependency and listing is enough for
partition-level sizes.

`ScanBudget(max_bytes_per_query=10 GiB, max_bytes_per_run=50 GiB, max_files_per_query,
max_est_rows_per_query, deny_unknown=False)` is enforced by `ScanBudgetHook`:

```python
hook = ScanBudgetHook(connector, ScanBudget(), tools=("execute_sql",))
gateway = PolicyGateway(registry, sink, hooks=[hook], observers=[hook.observe])
```

Before the handler runs, an over-budget call is refused with a typed `ToolError`:

- `scan_budget_exceeded` (repairable): hint names the largest table's partition columns to filter
  on, or suggests selecting fewer columns, aggregating before joining, or sampling.
- `scan_budget_exhausted`: the run's cumulative budget would be exceeded. Repairable only while
  some budget remains; otherwise the hint says to reuse artifacts and finish.
- `scan_budget_unknown` (only with `deny_unknown=True`): no estimate possible. By default unknown
  estimates pass, since the executor's timeout and row cap remain the real guards.

Allowed calls reserve their estimate against the run, trued up afterwards. The `tool_result` /
`error` event payload carries `scan: {estimate, denied, executed, actual}`; `actual` has rows
returned and elapsed time, and `bytes_scanned` plus `estimate_ratio` once an executor reports
measured bytes (Spark metrics are not wired yet, so today actual bytes are absent).

Gateway additions (backwards compatible): a hook may return `HookDenial(code, message, repairable,
hint)` instead of a string, and `PolicyGateway(observers=...)` calls
`observer(spec, args, ctx, outcome) -> dict | None` after each validated call and merges the dict
into the outcome event.

## Not covered

- Budgets and the per-run counters are in memory (lost on restart), like `ToolBudget`.
- No real Spark or JDBC run was used to validate estimates against actual scans; estimates are
  tested against fake connectors and real files on disk only.
- The queue and the scan budget are wired through `build_pipeline(config=...)`; the scan budget only
  guards investigator SQL on the gateway path (fan-out), not the single-agent `run_sql` loop. A cache
  hit (`docs/pipeline.md`, shared SQL cache) is charged like a miss.
- Neither has been run against a real provider or Spark by the author.

## Model tiers and LLM cost (ADA-276)

Plan §6: the orchestrator and verifier can run on a stronger model than the investigators. All
models are OpenAI ids; each tier variable falls back to `LLM_MODEL`, so **with none set every call
uses `LLM_MODEL` exactly as before**.

| Variable | Callers (`get_chat_model(..., caller=)`) |
| --- | --- |
| `LLM_MODEL_PLANNER` | `plan`, `planner`, `plan_critic`, `clarifier` |
| `LLM_MODEL_INVESTIGATOR` | `investigator*`, `text2sql` (SQL generation) |
| `LLM_MODEL_ORCHESTRATOR` | `reflect`, `reporter`, `orchestrator` |
| `LLM_MODEL_SYNTHESIZER` | `synthesizer` (falls back to `LLM_MODEL_ORCHESTRATOR`, then `LLM_MODEL`) |
| `LLM_MODEL_VERIFIER` | `verifier*`, `critic`, `fault_critic`, `eval_judge` |

Any other label (`probe`, `naive_text2sql`, `tool_selection`, ...) is the `default` tier: `LLM_MODEL`.
`get_chat_model` resolves the model with `ModelTiers.model_for(caller)` (`dataworker/llm/tiers.py`),
so `UsageEvent.model` and the `llm_call` event's `payload.model` hold the model actually used.
A tier variable alone is enough for its callers; other callers still need `LLM_MODEL`.

Cost: `PriceTable` holds USD per 1M input/output tokens for a few OpenAI models (check the
provider's price page) and matches dated snapshots by prefix (`gpt-4.1-mini-2025-04-14` is
`gpt-4.1-mini`). Add or override with `LLM_PRICES='{"my-model": [1.0, 4.0]}'`. A model without a
price has cost `null`, which makes its tier and the run total `null` too; nothing is guessed.

```python
recorder.by_tier(run_id)  # {tier: TierUsage(calls, tokens, cost_usd, models)}
summarize_by_tier(rows, PriceTable.from_settings(settings))
```

API: `GET /runs/{id}/usage` returns tokens, cost and models per tier for the run, built from its
persisted `llm_call` events (tier from the event's node, price from its model):
`{"run_id", "tiers": [{"tier", "calls", "input_tokens", "output_tokens", "cost_usd", "models"}],
"total_tokens", "total_cost_usd"}`.

## Dollar budget (`max_cost_usd`)

Plan §6 budgets in tokens, but with tiers a token costs different money per tier, so a run can also
carry a dollar budget. **Default off: with no `max_cost_usd` nothing below is built and behaviour,
events and reports are unchanged.**

| Where | How |
| --- | --- |
| `BudgetConfig.max_cost_usd` | `float \| None`; wins over the environment |
| `PIPELINE_MAX_COST_USD` | `PipelineConfig.max_cost_usd`, used when the `BudgetConfig` has none |
| CLI | `--max-cost-usd USD` |
| API | `POST /runs` `options.max_cost_usd` (0 < x <= 10000) |

**Meter** (`dataworker/llm/cost.py`, `CostMeter`): a per-run recorder fed by every
`ManagedChatModel` (`cost_meter` field, attached by `build_pipeline`) that prices each
`UsageEvent` with the `PriceTable` and keeps spend per tier and per agent run. Its `snapshot()`
gives spent, remaining and cost per tier. `BudgetTracker.record_step` folds the dollars accrued
since the last node into `BudgetUsage.cost_usd` (checkpointed, so a resumed run continues from the
stored number); `BudgetUsage.cost_metered` / `cost_unpriced` say whether the meter ran and whether
a model had no price.

**Unpriced models.** A model with no price makes the meter `unknown` (status `unknown`, never
free): a `cost_unpriced` event is logged once per model (`{model, caller, enforcement:
"tokens_only"}`), the dollar budget stops being enforced for the rest of the run (no admission
refusals, no dollar share in carving, `cost_budget_exhausted` cannot fire) and the token budget
still applies. The partial and full report footers say `cost: unknown`.

**Enforcement points**

1. Before each LLM call: `ManagedChatModel` asks the meter (`admit`) and raises
   `CostBudgetExceeded` without calling the provider (before the queue and retry loop) when the
   run's dollars, or the calling investigator's share, are used up. The phase node that was
   running (`guard_nodes` in `dataworker/pipeline/cost_wiring.py`) turns it into an error on its
   `NodeResult`; the graph's budget check then routes to `partial`. The `partial`, `report` and
   `reflect` nodes suspend the meter first: the report is always written. Calls already in flight
   finish, so the run overshoots by at most the calls in flight (not zero).
2. Investigator loop: `decide_stop` stops with `StopReason.COST_BUDGET` (agent status
   `budget_exhausted`, findings kept) once the run's dollars or the investigator's share
   (`AgentBudget.max_cost_usd`, registered with the meter when it starts) are spent.
3. Fan-out carving: `carve_sub_budgets` splits the remaining dollars like the tokens
   (`reserve_fraction` held back, equal shares, `FanOutConfig.min_agent_cost_usd` = 0.005 limits how
   many start, the last wave releases the reserve). Inside a wave a `_TokenPool` hands out dollar
   grants as investigators start; what a finished investigator did not spend returns to the pool,
   and no investigator starts once the pool cannot give the minimum.
4. Orchestrator loop (`orchestrator_tools`): the status block gets a `Cost:` line (spent, left),
   and the loop stops (`budget`) when the meter is exhausted.
5. Between nodes: `BudgetTracker.exhausted` returns `BudgetReason.COST` (`cost_budget_exhausted`)
   when `cost_usd >= max_cost_usd`; the partial report says the dollar budget was used up.

**Events and report.** A `cost_budget` event (node `pipeline`, `payload.kind`) is emitted after each
phase node with `phase`, `spent_usd`, `max_usd`, `remaining_usd`, `status`, `by_tier` (calls,
tokens, `cost_usd`) and `unpriced_models`. Reports with a meter gain a `cost: $0.1234` line (the
`## Run` footer of a full report, `## Usage` of a partial one).

**Prices must be checked.** The built-in `PriceTable` prices were typed from memory, not read from
the provider's price page. Verify them (or override with `LLM_PRICES`) before trusting a dollar
budget; a wrong price makes the budget wrong in the same proportion.

Limits: the meter and agent shares are in memory; between a resume and the first graph step the
meter only knows this process's spend (the fan-out rebases it from graph state when Execute starts).
In orchestrator-loop mode `spawn_investigation` also grants a dollar share (`budget_usd`, the
investigator's `AgentBudget.max_cost_usd`) from the same pool and with the wave rules; see
docs/orchestrator-fanout.md.
Cost is not charged by the eval harness paths that build models outside `build_pipeline`.
