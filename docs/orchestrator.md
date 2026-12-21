# Orchestrator graph

A LangGraph `StateGraph` built in `dataworker/orchestrator/`. `graph.py` is the only module there
that imports `langgraph` (version pinned `>=1.3,<1.4` in `pyproject.toml`); everything else is
plain Python/Pydantic and unit-tested without an LLM.

```mermaid
stateDiagram-v2
    [*] --> understand
    understand --> clarify: ambiguous metric / time window
    understand --> explore
    clarify --> await_clarification: pause (interrupt)
    await_clarification --> understand: user answer
    explore --> plan
    plan --> execute
    execute --> verify
    execute --> await_clarification: orchestrator question (interactive)
    await_clarification --> execute: user answer
    verify --> plan: replan (retry)
    verify --> execute: retry_execute (retry)
    verify --> report: pass
    report --> reflect
    understand --> partial: budget
    clarify --> partial: budget
    explore --> partial: budget
    plan --> partial: budget
    execute --> partial: budget
    verify --> partial: budget / retries used up
    partial --> reflect
    reflect --> [*]
```

## Transition table

Defined in `phases.py` as data, validated at import (every phase has an entry, all reachable from
`understand`, only `reflect` is terminal, every phase can reach a terminal). Conditional edges are
generated from it, and routing asserts each chosen edge is declared.

| From | To |
|---|---|
| understand | clarify, explore, partial |
| clarify | understand, partial |
| explore | plan, partial |
| plan | execute, partial |
| execute | verify, partial, execute (the pause below) |
| verify | plan, execute, report, partial |
| report | reflect |
| partial | reflect |
| reflect | (end) |

## Budgets

`BudgetConfig`: `max_steps` (40), `max_seconds` (600), `max_tokens` (500k), `max_retries_per_phase`
(2, keyed by the re-entered phase), `max_retries_total` (4), `max_clarifications` (2). Usage lives in
graph state (`BudgetUsage`); `BudgetTracker` is pure with an injectable clock. Limits are checked
between nodes, so a node is never cut midway; the budget is exceeded by at most the tail nodes
(`partial`, `reflect`), which always run. Wall-clock is the sum of node durations, so time spent
paused (clarification) or crashed is not charged. Exhausting any budget, or verify failing after
its retries, goes to `partial`: findings so far, phases and plan steps not done, and why.

`max_cost_usd` (default none) adds a dollar budget: `BudgetUsage.cost_usd` is charged from the run's
cost meter after every node and exhaustion is `BudgetReason.COST` (`cost_budget_exhausted`). With no
dollar budget nothing changes. Details: docs/llm-queue-and-cost.md.

## Clarify: pause and resume

`clarify` runs the injected node, then `await_clarification` calls LangGraph `interrupt()`. The run
returns with `__interrupt__`; continue with `graph.invoke(resume_input(answer), config)` on the
same `thread_id`. This works with `MemorySaver` and the Postgres saver (both need a checkpointer;
`build_graph` falls back to an in-memory one). The pause node is not wrapped by `instrument_node`
because `interrupt()` raises, which would be logged as a node error.

The same pause node serves a question the orchestrator agent asks during Execute (the edge
`execute -> execute` of the table, routed through `await_clarification`): the node returns
`needs_clarification` with the question, `decide_next` counts it as one clarification round
(`max_clarifications` is per run, Understand's rounds included), and after the answer the pause
returns to the phase that asked (`state.phase`), so `execute` runs again with the plan, the done
steps and the findings of the first pass intact. See `docs/orchestrator-fanout.md`.

Known follow-up: `RunManager.run_graph` treats any return from `invoke` as success and resumes
with `invoke(None)`; it must learn to detect a pending interrupt (`snapshot.next`) and to pass
`resume_input(answer)`.

## State

`GraphState` holds ids and short strings only: objective, phase, plan step ids, finding refs
(id + claim of at most 300 chars), budget usage, clarification fields, errors, report. Models forbid
extra fields and cap sizes (oversized objective/claims/id lists are rejected, errors and reports
are truncated). Nodes return a closed `NodeResult`; raw tool output stays in events/artifacts.

## Extension points

- `execute` can be replaced by the parallel investigators of `orchestrator/fanout.py`
  (`FanOut(...).nodes(base)`), see `docs/orchestrator-fanout.md`. It is a bounded pool inside the
  node, so the graph and the `budget` channel are unchanged.
- Real nodes are passed in as `OrchestratorNodes(...)`; events and cancel come from
  `build_graph(..., sink=..., cancel_check=run_manager.is_cancel_requested)`.
