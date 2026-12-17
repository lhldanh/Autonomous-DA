# Orchestrator fan-out (ADA-183, ADA-187)

Parallel investigators for the Execute phase. Code: `dataworker/orchestrator/fanout.py`; tests:
`tests/orchestrator/test_fanout.py`. Opt-in: `build_pipeline(config=PipelineConfig(fanout=True))`
builds and wires it (see `docs/pipeline.md`); the single-agent pipeline stays the default. No migration: it reuses `app.agent_run`
(0003) and the existing plan, ledger and event stores.

## Shape

```mermaid
flowchart LR
    plan --> execute
    subgraph execute [FanOut.execute: one node]
        direction TB
        ready[ready steps of the plan] --> carve[carve sub-budgets]
        carve --> pool[thread pool, max_parallel]
        pool --> settle[settle each agent run as it ends]
        settle --> collect[collect, ordered by step id]
        collect -->|next wave| ready
    end
    execute --> verify
    verify -->|"replan (failed step out of attempts)"| plan
    verify -->|"retry_execute (failed step, attempts left)"| execute
```

`FanOut(...).nodes(base)` returns `base` with `execute` replaced and `verify` wrapped. It is a
normal `GraphState -> NodeResult` node, so `graph.py` is untouched. GraphState stays small: the
plan, briefs, results and findings live in the plan repository, `agent_run` and the ledger.

### Why a thread pool and not `Send`

`Send` maps one node over N payloads and joins through channel reducers. The orchestrator's
`budget` channel has a single writer (`_step` charges it after every node) and no reducer, and
node results are validated as one closed `NodeResult`. Using `Send` would need a reducer on
`budget`, a second node shape for the investigator branch, and its own timeout and cancel
handling. A bounded pool inside the node gives the same parallelism with one place for the
timeout, cancel and budget logic, and each investigator is still the unchanged W3 subgraph run
through `run_with_brief`. Trade-off: parallel branches are not separate LangGraph tasks, so a
crash mid-node re-runs the node (investigations are short; agent runs of the lost pass are
reused or re-created, see Resume).

## Sub-budgets

`carve_sub_budgets(ready, config, budgets, usage)` is pure. Of the run's remaining tokens and
seconds, `reserve_fraction` (0.25) is never handed out (verify and report still need it). The
rest is split equally, capped per agent (`per_agent_max_tokens` 60k, `per_agent_max_steps` 12).
When it cannot give every ready step `min_agent_tokens` (2k), fewer start and the others wait for
a later wave or a retry; with nothing spendable no agent starts and the reason is an `errors`
entry (the graph then routes to `partial` if the run budget is really exhausted). The sum of
sub-budgets never exceeds the spendable part. Later waves see the tokens earlier waves spent.
The sub-budget goes into the brief (`AgentBudget`), the `agent_run` row, and
`brief.investigator_config()` (which only lowers caps). Per-investigator timeout is
`min(timeout_s, remaining seconds * (1 - reserve))`.

## Agent runs and briefs

Per step: `InvestigatorBrief` from `default_brief` (step description as the question, the
hypothesis statement and id, the step id, `expected_evidence` as expected output; inject your own
`brief_builder` to add schema slices and metric definitions). One `agent_run` row, role
`investigator`, parent = the orchestrator row (`agent_run_id(run, None, "orchestrator")`, created
and started on the first pass). Ids are deterministic per (step, invocation, attempt).

## Running

- Bounded by `max_parallel` (default 3). Steps are taken in plan order, `max_investigators` per
  wave (30 max), `max_waves` waves per pass (steps unlocked by earlier waves run in later ones).
- Every investigator gets a private scratch ledger (`AgentContext.ledger`) and a stop event.
  The default runner (`make_investigator_runner(factory)`) builds the investigator with the
  stop event as its `cancel_check`, and `run_with_brief` with `agent_run_id`, so its events are
  tagged through `events.agent_scope`.
- Invocation numbers (`budget.steps * 1000 + wave * 30 + index`) are unique per investigator,
  which keeps the subgraph's event idempotency keys apart.
- The node thread polls `cancel_check(run_id)` and the timeouts every `poll_interval_s` and
  settles each agent run as it finishes (status, usage, findings count, plan step).

## Collect (deterministic reduce)

After each wave, ordered by step id (never by finish time):

- successful investigators' scratch findings are copied into the run ledger; refs the ledger does
  not hold are dropped and reported;
- `NodeResult.findings` is the refs in that order, `tokens_used` the sum, so the run budget is
  charged through the normal node accounting; the orchestrator row accumulates the usage too;
- a step is `done` only when its investigator completed with at least one finding (the same
  rule as single-agent `to_node_result`, which fan-out reuses per step); otherwise it is
  `failed` with a caveat. Findings of an investigator that stopped early are still merged
  (verify judges them), as in single-agent mode;
- an exception or timeout fails that agent run and step only. Siblings are untouched.

`agent_run` statuses: `succeeded`, `budget_exhausted` (step/token cap), `failed` (tool errors,
exception, timeout), `cancelled`.

## Cancellation

The run's cancel signal (`cancel_check`, e.g. `RunManager.is_cancel_requested`) is polled while
investigators run and checked between waves. On cancel: queued investigators never start, running
ones get their stop event set (the subgraph raises `RunCancelled` at its next node boundary),
every unfinished agent run is finalized `cancelled`, steps they were running return to `pending`
(so a resume can run them), the orchestrator row is `cancelled`, the pool is joined and the node
raises `RunCancelled`, which `RunManager.run_graph` already turns into a cancelled run.

Timeouts use the same stop event. Python threads cannot be killed: a runner that never honours
the stop event is abandoned after `stop_grace_s` (the agent run is finalized `failed`, "did not
stop") and its thread exits whenever the call returns. The default runner always honours it.

## Replan

`FanOut.wrap_verify(inner)` runs the real verify, and when it returned PASS looks at steps left
`failed`:

- attempts left (`ReplanPolicy.max_step_attempts`, default 2): the step returns to `pending` and
  the verdict is `retry_execute` (bounded by the graph's per-phase retry budget);
- out of attempts: `evaluate_replan(...)` with a `StepFailure` per step. REPLAN becomes verdict
  `replan`, routes to the existing Plan node, and `FanOut.replan_decision` (pass it as
  `make_plan_node(replan_provider=...)`) gives the planner the reason. `replan_triggered` /
  `replan_blocked` events come from `emit_replan_verdict`;
- `max_replans` or a low budget blocks the replan: the run carries on to the report with an
  `errors` entry "replan blocked (...)".

A verdict the inner verify chose itself (replan, retry_execute) is left alone.

## Events

All use `EventType.TOOL_RESULT`, node `execute`, and a payload `kind` (no new enum values):
`fan_out_started` and `fan_out_collected` (tagged with the orchestrator agent run),
`investigator_started` and `investigator_finished` (tagged with the investigator's agent run).
Everything the subgraph emits is tagged by `agent_scope`. Idempotency keys make a replayed node
emit each once.

## Resume

Agent runs are created idempotently. On re-entry, a row still `pending`/`running` is reused; a
row already finished is history and the next attempt slot is used, so nothing is lost or counted
twice. Plan steps left `running` by a crash are reset to `pending`, unless the run's ledger
already holds findings for that step: then the step is marked `done` and not run again (see
[persistence.md](persistence.md)).

## Wiring and known gaps

```python
fan = FanOut(
    run_id=run_id,
    plans=plan_repo,
    agents=agent_repo,
    ledger=ledger,
    runner=make_investigator_runner(factory),
    budgets=budgets,
    sink=sink,
    cancel_check=manager.is_cancel_requested,
)
graph = build_graph(
    fan.nodes(base_nodes), budgets, sink=sink, cancel_check=manager.is_cancel_requested
)
# plan node: make_plan_node(..., replan_provider=fan.replan_decision)
# at the end of the run: fan.finish_orchestrator()
```

- `build_pipeline(config=PipelineConfig(fanout=True))` does the wiring above
  (`dataworker/pipeline/fanout_wiring.py`): the investigator factory is
  `chat_model_factory("investigator")`, each investigator gets its own registry (the toolset),
  gateway and tool budget, plus the run's scan budget, shared SQL cache and LLM queue
  (`docs/pipeline.md`). The pipeline's own plan node supplies the replan reason (failed steps and
  their caveats), so `replan_decision` is not needed there; `Pipeline.run` closes the
  orchestrator agent run.
- Blocked replans end in the full report with the failure recorded as an error, not in `partial`
  (the transition table has no verify-to-partial edge for it). Follow-up: let a node request it.
- `max_sql_calls` is enforced by the investigator at its gateway (`InvestigatorConfig.max_sql_calls`,
  lowered from the brief's budget); the pipeline sets it from `PipelineConfig.max_sql_calls`.
- The orchestrator agent run is closed by `finish_orchestrator()` (or on cancel), not by a node.
