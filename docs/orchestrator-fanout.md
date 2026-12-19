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
rest is a pool, split equally, capped per agent (`per_agent_max_tokens` 60k,
`per_agent_max_steps` 12). An orchestrator-chosen `sub_budget_tokens` below `floor_agent_tokens` (40k, 4-6
model calls of 5-9k tokens) is raised to it, at most its equal share of the pool. When it cannot give every ready step `min_agent_tokens` (2k), fewer
start and the others wait for a later wave or a retry; with nothing spendable no agent starts and
the reason is an `errors` entry (the graph then routes to `partial` if the run budget is really
exhausted). The sum of grants never exceeds the pool.

Unspent budget returns to the pool:

- inside a wave, investigators are started as pool slots free up (not all at once) and each is
  granted `available / still waiting` at that moment, so tokens a finished investigator did not
  use go to the ones queued behind it (grants of the running ones are held back until they end);
- across waves and retries the carve sees the tokens actually spent so far, not the grants;
- the `reserve_fraction` reserve is released into the pool when no wave remains (the last allowed
  wave, or no unstarted step is left). Whether any investigator starts is still decided with the
  reserve held back, and each grant is still capped, so verify / report keep their floor.

Scan bytes are not part of the sub-budget: the run's scan budget is enforced by the gateway
(`PipelineConfig.scan_budget_bytes`) and is already shared by all investigators.

The grant goes into the brief (`AgentBudget`), the `agent_run` row, and
`brief.investigator_config()` (which only lowers caps). Per-investigator timeout is its share of
the wall time left, `remaining seconds * (1 - reserve) / rounds` where rounds =
`ceil(investigators still to start / max_parallel)`, capped at `timeout_s` (`share_timeout`).

## Agent runs and briefs

Per step: `InvestigatorBrief` from `default_brief` (step description as the question, the
hypothesis statement and id, the step id, `expected_evidence` as expected output; inject your own
`brief_builder` to add schema slices and metric definitions; the pipeline's `BriefAssembler` also
fills memories, known findings, constraints, do-nots and a stop condition, see docs/agent-runs.md). One `agent_run` row, role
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
- an exception or timeout fails that agent run and step only. Siblings are untouched. The run
  ledger gets a synthetic `inconclusive` finding (agent `orchestrator`, no evidence, caveat = the
  reason, step id set) per failed attempt; an investigator that ran out of budget or recorded
  nothing gets one too. It is not put in the graph state, so the verifier never judges it;
- merged findings are stamped with their `step_id` and a share of the agent's usage.

`agent_run` statuses: `succeeded`, `budget_exhausted` (step/token cap), `failed` (tool errors,
exception, timeout), `cancelled`.

## Cancellation

Every investigator has one cancel token (`dataworker/execution/cancel.py`, `AgentContext.token`;
`ctx.stop` is its event). It is set, first reason wins, by:

| reason | set when |
| --- | --- |
| `user` | the run's cancel signal (`cancel_check`, e.g. `RunManager.is_cancel_requested`) fires |
| `timeout` | the investigator used its time share (`share_timeout`) |
| `budget` | the wave's time pool is spent while it still runs |
| `replan` | the orchestrator calls `FanOut.cancel_investigation(step_id, reason)` (thread-safe; only that investigator's token is set, siblings carry on); a step still waiting for a slot is dropped too, see below |

While a runner runs, its token is the ambient `current_token()` (a `ContextVar`, like
`agent_scope`), so nothing between the fan-out and the work needs a new parameter. Setting it:

- cancels the in-flight query: `SafeExecutor` registers `connector.cancel_query(query_id)` for the
  duration of `execute_query` (Spark: the job group), and the interrupted call raises
  `Cancelled`. `cancel_query` used to run only on the executor's own timeout;
- kills a running sandbox call: `LocalSubprocessSandbox` and `DockerSandbox` register their kill
  (process group / `docker kill`) and also poll the token, and return `ErrorKind.CANCELLED`
  (tool error `python_cancelled`), never a crash or OOM;
- drops that agent's queued LLM calls: `ManagedChatModel` tags each queue call with the
  `agent_run` id and registers `LlmCallQueue.cancel_agent(agent_run_id)` on the token. Waiting
  calls of that agent raise `LlmQueueCancelled`; other agents' calls are untouched
  (`cancel_run` still drops a whole run). A request already sent to the provider is not
  interrupted;
- stops the loop cooperatively: the investigator checks the token before each LLM call
  (`model` node), before the tools of a reply run and after they return, and the gateway hook
  `cancel_hook` refuses each further tool call with `investigator_cancelled` (so the calls of one
  reply stop at the first cancelled one). Outside a fan-out there is no token and nothing changes.

After a user cancel: queued investigators never start, every unfinished agent run is finalized
`cancelled`, steps they were running return to `pending` (so a resume can run them), the
orchestrator row is `cancelled`, the pool is joined and the node raises `RunCancelled`, which
`RunManager.run_graph` already turns into a cancelled run. A `timeout` fails the agent run (and
the step, so replan/retry logic sees it); `budget` and `replan` cancel it and put the step back
to `pending`.

Python threads cannot be killed: a runner that never honours its token (and does no interruptible
work) is still abandoned after `stop_grace_s` (the agent run is finalized `failed`, "did not
stop") and its thread exits whenever the call returns. The default runner honours it.

Each cancelled or timed-out investigator emits `investigator_cancelled` (see Events) with the
reason and what was interrupted.

### Cancelling a step that has not started

`cancel_investigation` also reaches a step that is still waiting: in a wave, the steps behind the
`max_parallel` slots have no ticket yet (they are registered in `FanOut._waiting` until one is
made), and in the orchestrator session a ticket may not have been picked up by its pool thread.
Such a step is never started: its agent run is finalized `cancelled` (event `investigator_cancelled`
with `started: false`) and its plan step becomes `cancelled`, a terminal status (`planning.md`), with
the reason as caveat. The return value lists agent run ids; a step without one is reported as
`queued:<step id>`. Nothing later brings it back: `next_ready_steps` offers only `pending` steps
(so neither a later wave, a retry pass nor the orchestrator fallback runs it), and steps that depend
on it stay blocked until a replan. A run-level (`user`) cancel or a budget stop is not a drop: those
steps stay `pending` so a resume can run them. A step that was already running keeps the older
behaviour (token set, back to `pending`, skipped by the fallback for the rest of the pass).

## Orchestrator agent (`PIPELINE_ORCHESTRATOR_TOOLS`, default off)

By default the orchestrator is plain code: `FanOut.execute` runs the ready steps in waves. With
`PipelineConfig(fanout=True, orchestrator_tools=True)` (`PIPELINE_ORCHESTRATOR_TOOLS=1`) an
orchestrator **agent** takes the scheduling decisions instead: which ready steps to spawn and with
what sub-budget, when to cancel a stuck or low-value investigator, when to ask the user and when
to stop. Everything below the decision is unchanged: the same `InvestigatorBrief` builder, the same
`AgentBudget` in the brief and the `agent_run` row, the same runner, cancel token, settle and
collect code (`FanOut._ticket`, `_work`, `_settle`, `_collect`). With the flag off none of this
runs and `execute` is the code described above (`FanOut.orchestrator_loop is None`).

```mermaid
flowchart TB
    subgraph execute [FanOut.execute with orchestrator_loop]
        direction TB
        turn["turn: reap, context + status, model"] --> calls["tool calls through the PolicyGateway"]
        calls --> sess["OrchestratorSession: spawn / collect / cancel / clarify"]
        sess --> fan["FanOut ticket, pool, cancel token, settle, collect"]
        calls --> turn
        turn -->|"plain text reply"| stop([stop])
        turn -->|"failed call or turn cap"| fb["deterministic waves for the rest"]
    end
```

Code: `dataworker/orchestrator/agent.py` (loop), `session.py` (tool backend),
`dataworker/tools/orchestrator_tools.py` (specs, see [tools.md](tools.md#orchestrator-tools-orchestration-toolbox-pipeline_orchestrator_tools)).
Tests: `tests/orchestrator/test_orchestrator_agent.py`, `tests/tools/test_orchestrator_tools.py`.

### What the agent sees

The model is built from `chat_model_factory("orchestrator")`, so `LLM_MODEL_ORCHESTRATOR` tiering
applies, and every call is an `llm_call` event. Each turn's prompt is
`build_orchestrator_context(...)`: rules, objective, the plan outline and the findings ledger
(claims, evidence ids, caveats), under the usual context budgets, plus a status block: slots in
use, spawns left, tokens unassigned in the pool, seconds left, the ready steps and the handles with
their state. It never sees SQL, rows, schema, briefs or an investigator's messages;
`collect_findings` returns claim, status, evidence ids and caveat only. The last
`history_turns` (4) turns of its own calls and results stay in the prompt.

### Guards (not left to the model)

| guard | where | what happens beyond it |
| --- | --- | --- |
| `orchestrator_max_turns` (12) model calls per pass | loop | stops; the deterministic waves run the steps still pending |
| `max_calls_per_turn` (4) tool calls per reply | loop | the extra calls get a `too_many_calls` error |
| `max_parallel` running investigators | `spawn` | `parallelism_limit` error (collect or cancel to free a slot) |
| `max_investigators * max_waves` (at most 30) spawns per pass, one per step | `spawn` | `spawn_limit` / `not_ready` error |
| token pool: `(run budget left) * (1 - reserve_fraction)` minus the grants of the running ones | `spawn` | `budget_exceeded`: below `min_agent_tokens`, or a `sub_budget_tokens` above the pool or `per_agent_max_tokens` |
| dollar pool (only with `max_cost_usd`): `(dollars left) * (1 - reserve_fraction)` minus the grants of the running ones, split like the tokens | `spawn` | `budget_exceeded` (not repairable) when the share is below `min_agent_cost_usd`; the grant is the investigator's `AgentBudget.max_cost_usd` (`budget_usd` in the result). Dollars it did not spend are back in the pool once it settles; `spawn` and `collect_findings` return `pool_usd_left` |
| time: `(seconds left) * (1 - reserve_fraction)` | `spawn` | `budget_exceeded`; the per-investigator timeout is its share, as in a wave |
| the loop's own model calls | loop | charged to the run like an investigator's (`tokens_used`), so they shrink the pool; below `min_agent_tokens` of run budget the loop stops |
| tool call budgets (`ORCHESTRATOR_CALL_LIMITS`) | gateway | `budget_exceeded` |

So the sum of grants never exceeds the spendable part of the run budget whatever the model asks
for; verify and report keep their reserve.

### Settling, timeouts, cancel

One thread drives everything: the investigators run on the session's pool, but they are settled
(agent run finished, step done / failed, findings merged into the run ledger, tokens charged) on
the loop thread, by `reap()`, which every tool call and the wait inside `collect_findings` run.
`reap()` applies the same rules as a wave: per-investigator timeout (`TIMEOUT` token), `stop_grace_s`
abandonment, and the run's cancel signal (`USER` on every token). A timeout is therefore enforced
between tool calls and while `collect_findings` waits, not during a model call.
`collect_findings(wait=any|all)` waits at most `collect_wait_s` (30 s).

`cancel_investigation` is `FanOut.cancel_investigation(step_id, REPLAN, reason)`: that
investigator's token only (running query cancelled at the connector, sandbox process killed, queued
LLM calls dropped). A running step returns to `pending` and the orchestrator does not re-run it; one
whose investigator had not started becomes `cancelled`. The fallback scheduler skips steps the
agent cancelled (`OrchestratorOutcome.skip`) and cannot pick up a `cancelled` one. A user cancel
cancels all tokens, settles them, closes the pool and raises `RunCancelled` as before.

### Stopping and falling back

| the loop ends because | fallback to the waves | what remains |
| --- | --- | --- |
| the model replies without a tool call after spawning at least once ("finished") | no | unspawned steps stay `pending` (a decision) |
| the model replies without a tool call and spawned nothing while steps are ready (`no_progress`) | yes | |
| nothing is ready and nothing runs (`complete`), or no budget to start (`budget`) | no | |
| `orchestrator_max_turns` used (`turn_cap`) | yes | |
| the model call raised, or the loop hit a bug (`failed`) | yes | |

Before any of this the running investigators are drained (settled; their timeouts bound the wait).
A fallback adds an `errors` entry ("orchestrator: turn_cap; the deterministic scheduler runs the
remaining steps") and runs the wave loop above with the tokens already spent counted.

### Events and the agent tree

`orchestrator_started` (tools, limits, pool), one `orchestrator_decision` per tool call, and
`orchestrator_stopped` (reason, turns, spawned, refusals, own tokens, fallback, error), all
`tool_result` events of node `execute` tagged with the orchestrator's agent run. A decision is
`{turn, tool, args, reason, ok, code, message}`: `reason` is the text the model wrote with the call
(clipped to 300 chars), `args` are clipped, `code` / `message` are set for a refusal. The gateway
additionally records its usual `tool_call` / `tool_result` pair per call (node `orchestrator`).
`orchestrator_clarification` records a `request_clarification` (`status`: `asked`, `paused` or
`deferred`, see below). The
orchestrator row (role `orchestrator`, root of the tree) now also carries the loop's own tokens and
steps; investigators are its children as before.

### Clarification during Execute

`request_clarification(question)` has three outcomes:

| run | what happens | tool result |
| --- | --- | --- |
| a `clarification_port` answers | the answer is returned (tests, a policy that can answer) | `asked` |
| interactive (`build_pipeline(clarification=True, interactive=True)`, `FanOut.interactive`) | the question is parked: no new `spawn_investigation` (`clarification_pending`), the loop stops after the current reply, the investigators already running are **not** cancelled and settle; Execute then returns `needs_clarification` with the question and the graph pauses at `await_clarification` | `pending` |
| not interactive | nobody can answer: the question is recorded as an assumption (`ClarifiedObjective.assumptions`, shown with the report; the node's `errors` list it too) and the agent continues on the assumption it stated | `deferred` |

On the pause the node's results are already in graph state (done steps, findings, tokens), so the
checkpoint holds them. The graph edge is `execute -> await_clarification -> execute` (the table's
`execute -> execute`, `docs/orchestrator.md`); `build_graph`'s pause node returns to the phase that
asked. It works with the Postgres checkpointer: the question (`clarification_execute_asked`
checkpoint event) and the answer (`clarification_execute`, written by the next Execute pass, once per
round) are events, so a resume in another process finds them.

The answer joins the objective context through the existing mechanism: `record_execute_answer`
appends `- <question> -> <answer>` to the `Clarifications` section of the `ClarifiedObjective`, and
`load_clarified_objective` returns it (so the planner, verify and the report see it too).
`FanOut.objective_for(state)` gives that text to the investigator briefs and to the orchestrator's
context of the resumed pass; without an answered Execute question it is `state.objective`
unchanged. The resumed Execute re-reads the plan: `done` steps are not offered again, so only the
steps still `pending` run, by a new orchestrator session (new spawn cap, same run budget).
`max_clarifications` is per run: rounds Understand used count, and a question beyond it is refused
(`budget_exceeded`). One question per pass; a second one in the same reply is refused.

### Limitations

- The pause needs a run that can ask (`clarification=True`, `interactive=True`) and the event log;
  the deterministic wave scheduler never asks.
- The orchestrator's question is not parsed into options: the user answers in free text, which goes
  into the `Clarifications` section as written.
- One investigation per plan step per pass; a retry is a new pass (verify's `retry_execute`).
- Settling happens on the loop thread, so a timeout is noticed when the loop next runs `reap()`
  (at the latest after one model call plus `poll_interval_s`).
- [Open-ended analyses](real-runs.md) exercised the orchestrator. The [Olist comparison](eval.md#reported-results) does not measure the effect of its scheduling policy in isolation.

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

A verdict the inner verify chose itself (replan, retry_execute) is left alone, but for REPLAN the
trigger (`finding_rejected`, affected steps = rejected ones) is evaluated and logged and
`replan_decision` returns it.

After the inner verify, and before the checks above, hypotheses are updated: an `open` hypothesis
whose steps have all settled (none pending/running) and whose findings are all `refuted` becomes
`refuted` (`update_hypothesis`; a `hypothesis_refuted` event). A refutation is a result: a step the
verifier rejected, a failed step or an inconclusive one keeps the hypothesis open (no verified
evidence is not evidence against), and a refutation alone never triggers a replan. The trigger
`hypothesis_refuted` fires only when a hypothesis is refuted AND another is left unanswered (open,
nothing pending or running for it, no finished step). `evaluate_replan` also receives the findings
of the latest Execute pass tagged `schema_assumption_invalid` (trigger of the same name); both are
logged with `replan_triggered` like the others. Crash and timeout: retry up to
`max_step_attempts`, then the `step_failed` trigger. Whatever the trigger, the reason the planner
sees lists the refuted hypotheses of the previous plan as settled results (with their finding
ids), and the investigator brief's `do_not` names them; the report lists them as
`Refuted: <hypothesis> (evidence f-...)`.

`build_pipeline` sets `parts.replan_source` to `FanOut.replan_decision`. The Plan node consults
that source before its local checks so the planner receives the trigger, reason and affected
steps. [Regression tests](../tests/pipeline/test_replan_wiring.py) cover both hypothesis and
schema triggers.

## Events

All use `EventType.TOOL_RESULT`, node `execute`, and a payload `kind` (no new enum values):
`fan_out_started` and `fan_out_collected` (tagged with the orchestrator agent run),
`investigator_started`, `investigator_finished` and `investigator_cancelled` (tagged with the
investigator's agent run). With the orchestrator agent also `orchestrator_started`, `orchestrator_decision`, `orchestrator_stopped` and `orchestrator_clarification` (see above).
`investigator_cancelled` is emitted just before `investigator_finished`
for an investigator stopped by its token: `reason` (`user|timeout|budget|replan`), `status`,
`started` (false when it never left the queue), `interrupted` (the operations the token reached:
`[{kind: sql|python, target: query id or sandbox id, ok}]`) and `abandoned` (the thread ignored
the stop).
`fan_out_started` is emitted each time investigators are started (several per wave when there are
more steps than `max_parallel`), listing the agent runs just created; `hypothesis_refuted` comes
from the verify wrapper.
Everything the subgraph emits is tagged by `agent_scope`. Idempotency keys make a replayed node
emit each once.

## Resume

A graph resumed after a pause for a question (above) needs none of this: the checkpoint holds the
first pass's results.

Agent runs are created idempotently. On re-entry, a row still `pending`/`running` is reused; a
row already finished is history and the next attempt slot is used, so nothing is lost or counted
twice. Plan steps left `running` by a crash are reset to `pending`, unless the run's ledger
already holds findings for that step: then the step is marked `done` and not run again (see
[persistence.md](persistence.md)).

### Investigator resume (`PIPELINE_INVESTIGATOR_RESUME`, default off)

By default an investigator is compiled with `checkpointer=False`: a killed Execute re-runs the
steps that were still running from their first message (idempotent by step id, but the tokens spent
before the kill are lost). With the flag (and `fanout`) the pipeline compiles each investigator
with the run's checkpointer, on a thread of its own, `<run id>:investigator:<agent run id>`
(`checkpoint_thread`; a LangGraph root graph ignores `checkpoint_ns`, so the isolation is by thread
id, and the config carries `run_id` for events and cancel checks, `run_id_from_config`). The agent
run id is deterministic per (step, slot, attempt), so the next Execute pass over a step whose agent
run was left `running` gets the same thread:

- an interrupted investigation continues from the node that did not finish: the model calls and
  tool results before it are not repeated, and `steps` / `tokens_used` come from the checkpoint,
  so the step and token caps cover the whole investigation and the result (and the agent run's
  final usage, which `finish` sets as a total) counts each call once. The SQL-call cap is rebuilt
  from the stored tool messages (`SqlCallLimit.restore`);
- one that had finished returns its stored result without a model call (the process died before
  `Execute` collected it);
- a checkpoint whose findings are missing from the scratch ledger (`ctx.ledger`, in memory: it died
  with the process) is deleted and the step starts over, because `record_finding` output cannot be
  rebuilt from the stored refs.

The tool node that was interrupted runs again (a query may execute twice; the run-scoped SQL cache
absorbs identical ones). Checkpoints of finished investigators stay in the checkpointer's tables
until the run's own are pruned. Nothing changes with the flag off.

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
