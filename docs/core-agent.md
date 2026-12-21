# Core agent: how the parts fit

The core agent is the pipeline of `dataworker/pipeline/` running the phase graph of
`dataworker/orchestrator/`. Most capabilities are behind a `PIPELINE_*` flag that is off by
default; each is described in its own page. This page shows how they combine and holds the
reference tables, three of which are generated from the code (see "Keeping this page current").

Reading order: [architecture.md](architecture.md) for the data flow, this page for the phases,
roles, flags and events, then the page named in the "where documented" column of a flag.

## Phases

The phases and their edges are the `TRANSITIONS` table in `dataworker/orchestrator/phases.py`.
`Replan` is not a phase: it is the `verify -> plan` edge taken with a `replan` verdict. With `clarification=True` and `orchestrator_tools`, a question of the orchestrator pauses the graph
and re-enters Execute (`execute -> execute`). `Partial` (a partial report) is reachable from every phase before Report when a budget runs out.

```mermaid
stateDiagram-v2
    [*] --> Understand
    Understand --> Clarify: ambiguous term
    Clarify --> Understand: user answer (graph pauses)
    Understand --> Explore
    Explore --> Plan

    state Plan {
        [*] --> Draft
        Draft --> Critique: plan_critique on
        Critique --> Draft: verdict revise, at most plan_critique_rounds
        Critique --> [*]: verdict ok
        Draft --> [*]: plan_critique off
    }

    Plan --> Execute

    state Execute {
        [*] --> Sequential: fanout off
        [*] --> Waves: fanout on
        [*] --> OrchestratorLoop: fanout and orchestrator_tools on
        OrchestratorLoop --> Waves: turn cap or failed model call
    }

    Execute --> Verify

    state Verify {
        [*] --> L1
        L1 --> L2: verify_finding, a critic or verifier agent is built
        L1 --> [*]
        L2 --> [*]
    }

    Verify --> Report: verdict pass
    Verify --> Execute: verdict retry_execute
    Verify --> Replan: verdict replan
    Replan --> Plan: planner gets the reason
    Report --> Reflect
    Understand --> Partial: budget
    Clarify --> Partial: budget
    Explore --> Partial: budget
    Plan --> Partial: budget
    Execute --> Partial: budget
    Verify --> Partial: budget or retries used up
    Partial --> Reflect
    Reflect --> [*]
```

What happens in each phase (see [pipeline.md](pipeline.md) for the first-version table):

- **Understand, Clarify**: records the objective, notes ambiguous metric terms; with
  `clarification=True` an ambiguous term pauses the run for an answer
  ([clarification.md](clarification.md)).
- **Explore**: records the tables the connector exposes.
- **Plan**: the planner writes a plan tree of hypotheses and steps. With `plan_critique`, checks
  without a model and then an LLM critic review it before Execute; a `revise` verdict sends the
  issues back to the planner, at most `plan_critique_rounds` times, outside the replan budget
  ([planning.md](planning.md)).
- **Execute**: three schedulers exist. With `fanout` off, one node runs each ready step through
  schema linking, Text-to-SQL and the repair loop. With `fanout` on, investigators (ReAct agents)
  run ready steps in waves of at most `max_investigators_per_wave`, `max_parallel_investigators`
  at a time. With `fanout` and `orchestrator_tools` on, an orchestrator agent decides what to
  spawn, collect and cancel; when it reaches `orchestrator_max_turns` or its model call fails, the
  wave scheduler takes over the remaining steps ([orchestrator-fanout.md](orchestrator-fanout.md)).
- **Verify**: level 1 (`verify_step`) are deterministic checks on each finding; level 2
  (`verify_finding`) is the LLM critic and/or the isolated verifier agent, if built; the verdict is
  `pass`, `retry_execute` or `replan`, bounded by the retry budgets
  ([verification.md](verification.md)). Level 3 (`verify_report`) is the audit of the report's
  figures against stored results and runs in the Report phase.
- **Replan**: the planner is called again with the trigger (`step_failed`, `finding_rejected`,
  `hypothesis_refuted`, `schema_assumption_invalid`) and the reason; `replan_triggered` or
  `replan_blocked` is emitted. At most `max_replans` (2 by default) per policy
  ([planning.md](planning.md)).
- **Report**: deterministic markdown from the plan tree and stored artifacts, then the level 3
  audit. With `synthesis` enabled, a model generates an additional [grounded answer](synthesis.md).
- **Reflect**: with `reflect` on, one LLM call proposes candidate memories for human review
  ([reflect.md](reflect.md)).

## One orchestrated run

`fanout` and `orchestrator_tools` on, with `max_cost_usd`, `brief_memory` and `verifier_agent`
set. Events are named in parentheses; each is described in the event table below.

```mermaid
sequenceDiagram
    participant X as Execute node (FanOut)
    participant O as Orchestrator agent
    participant I as Investigator
    participant V as Verifier agent
    participant M as Memory manager
    participant C as Cost meter

    X->>O: start loop (orchestrator_started)
    loop until stop, orchestrator_max_turns or a failed model call
        O->>C: model call admitted?
        C-->>O: yes, or refused once the dollar budget is spent
        O->>X: tool call: spawn_investigation, collect_findings, cancel_investigation, request_clarification
        X-->>O: result or refusal (orchestrator_decision)
    end
    Note over X,I: spawn_investigation
    X->>M: relevant approved memories for the brief
    M-->>X: memories (memory_used)
    X->>I: brief (brief_built) in a worker thread (investigator_started)
    loop ReAct steps
        I->>C: model call admitted?
        I->>X: tool call through the policy gateway
        X-->>I: result (sql_cache_hit when the SQL was already run)
    end
    I-->>X: findings (investigator_finished)
    X-->>O: collect_findings returns the findings
    O-->>X: stops with a plain-text reply (orchestrator_stopped)
    X->>C: cost_budget snapshot at each phase boundary
    Note over X,V: Verify phase
    X->>V: finding and its evidence only
    V->>C: model call admitted?
    V-->>X: verdict (verifier)
    X->>M: a claim that rests on a memory and is not reproduced by the verifier proposes its deprecation (memory_deprecation_proposed)
    X->>M: Reflect phase proposes candidate memories (reflection)
```

Cost control: every model call made through the shared model wrapper is admitted and priced by the
meter; `admit` raises `CostBudgetExceeded` once the dollars are used up, and the graph's budget
check then routes to the partial report. A model without a price switches dollar enforcement off
for the rest of the run and is reported once (`cost_unpriced`); the token budget still applies.

## Agent roles

Generated from `ALLOWLIST` and `ORCHESTRATOR_ALLOWLIST` (`dataworker/tools/toolset.py`),
`ALLOWED_SECTIONS` (`dataworker/context/isolation.py`) and `tier_for_caller`
(`dataworker/llm/tiers.py`). The tool column is what the policy gateway permits the role in some
phase; the phase split is in [tools.md](tools.md). A role without a model call in the default
pipeline still appears where the code defines it: the orchestrator calls a model only with
`orchestrator_tools`, and the reporter (`pipeline/report.py`) makes no model call.

<!-- BEGIN GENERATED: roles -->
| Role | Tools (allowlist) | Context sections (whitelist) | Model tier |
|---|---|---|---|
| `orchestrator` | `spawn_investigation`, `collect_findings`, `cancel_investigation`, `request_clarification` | `findings`, `instruction`, `metrics`, `objective`, `plan_outline`, `system_rules` | `orchestrator` |
| `planner` | `list_tables`, `describe_schema`, `search_schema`, `profile_table`, `find_joins`, `get_metric_definition`, `recall_memory`, `explain_query` | `findings`, `instruction`, `memory`, `metrics`, `objective`, `plan_outline`, `replan_reason`, `schema`, `system_rules` | `planner` |
| `investigator` | `list_tables`, `describe_schema`, `search_schema`, `profile_table`, `find_joins`, `get_metric_definition`, `recall_memory`, `sample_table`, `explain_query`, `execute_sql`, `count_rows_where`, `distinct_values`, `materialize_rollup`, `describe_artifact`, `preview_artifact`, `join_artifacts`, `filter_artifact`, `aggregate_artifact`, `chart_spec`, `execute_python`, `describe_data`, `correlation`, `linear_regression`, `compare_groups`, `chi_square`, `adjust_p_values`, `logistic_regression`, `proportion_test`, `mann_whitney`, `compare_means_summary`, `heterogeneity_test`, `record_finding`, `cite_evidence` | `brief`, `findings`, `schema`, `scratchpad`, `system_rules`, `tool_results` | `investigator` |
| `verifier` | `get_metric_definition`, `execute_sql`, `count_rows_where`, `distinct_values`, `describe_artifact`, `preview_artifact`, `join_artifacts`, `filter_artifact`, `aggregate_artifact`, `execute_python`, `describe_data`, `correlation`, `linear_regression`, `compare_groups`, `chi_square`, `adjust_p_values`, `logistic_regression`, `proportion_test`, `mann_whitney`, `compare_means_summary`, `heterogeneity_test`, `cite_evidence` | `claim`, `evidence`, `schema`, `system_rules` | `verifier` |
| `reporter` | `get_metric_definition`, `describe_artifact`, `chart_spec`, `cite_evidence` | `findings`, `instruction`, `metrics`, `objective`, `plan_node`, `plan_outline`, `system_rules`, `tool_results` | `orchestrator` |
| `synthesizer` | none | `findings`, `hypotheses`, `instruction`, `objective`, `system_rules` | `orchestrator` |
<!-- END GENERATED: roles -->

Model callers that are not agent roles:

<!-- BEGIN GENERATED: callers -->
| Caller label | Model tier |
|---|---|
| `clarifier` | `planner` |
| `plan_critic` | `planner` |
| `critic` | `verifier` |
| `text2sql` | `investigator` |
| `reflect` | `orchestrator` |
| `synthesizer` | `orchestrator` |
<!-- END GENERATED: callers -->

`LLM_MODEL_<TIER>` selects the model of a tier and falls back to `LLM_MODEL`; a caller label not
in the table is the `default` tier ([llm-queue-and-cost.md](llm-queue-and-cost.md)).

## Flag reference

Every field of `PipelineConfig` (`dataworker/pipeline/config.py`). A field is set in code
(`PipelineConfig(fanout=True)`) or by the environment variable of the table; explicit arguments
win over the environment. `on` and `off` are the boolean defaults.

<!-- BEGIN GENERATED: flags -->
| Field | Env var | Default | Description | What it changes; where documented |
|---|---|---|---|---|
| `fanout` | `PIPELINE_FANOUT` | `off` | Run the Execute phase with investigators. | Execute runs investigators in parallel waves instead of the non-fan-out Execute node; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `max_parallel_investigators` | `PIPELINE_MAX_PARALLEL_INVESTIGATORS` | `3` | Thread pool size of the fan-out: investigators running at the same time. | Pool size of the fan-out; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `orchestrator_tools` | `PIPELINE_ORCHESTRATOR_TOOLS` | `off` | Let an orchestrator agent decide what to spawn, cancel and when to stop (needs fanout); off keeps the deterministic wave scheduler. | A model-driven orchestrator with four dispatch tools schedules the fan-out; the wave scheduler is its fallback; [orchestrator-fanout.md](orchestrator-fanout.md), [tools.md](tools.md) |
| `orchestrator_max_turns` | `PIPELINE_ORCHESTRATOR_MAX_TURNS` | `12` | Orchestrator model calls per Execute pass; then the wave scheduler runs. | Turn cap of the orchestrator loop per Execute pass; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `investigator_resume` | `PIPELINE_INVESTIGATOR_RESUME` | `off` | Checkpoint each investigator with the run's checkpointer so a resumed Execute continues it from its last node (needs fanout); off: it restarts from scratch. | Per-investigator checkpoints, so a resumed Execute continues an interrupted investigator; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `stuck_detection` | `PIPELINE_STUCK_DETECTION` | `off` | Detect a stuck investigator (repeated calls, repeated errors, no progress, oscillation): corrective hint, then a narrowed toolset, then stop as inconclusive. | Hint, then narrowed toolset, then stop for an investigator that repeats itself; [investigator.md](investigator.md) |
| `scratchpad` | `PIPELINE_SCRATCHPAD` | `off` | Give investigators a `note` tool and a pinned, bounded scratchpad of working notes that history compaction never digests (needs the toolset). | A `note` tool and a pinned, bounded scratchpad that compaction never digests; [investigator.md](investigator.md), [context.md](context.md) |
| `max_investigators_per_wave` | `PIPELINE_MAX_INVESTIGATORS_PER_WAVE` | `6` | Investigators launched per wave; further ready steps wait for the next wave. | Investigators launched per wave; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `investigator_timeout_s` | `PIPELINE_INVESTIGATOR_TIMEOUT_S` | `120.0` | Cap in seconds per investigator (its share of the time left is often lower). | Wall-clock cap per investigator; [orchestrator-fanout.md](orchestrator-fanout.md) |
| `python_repair` | `PIPELINE_PYTHON_REPAIR` | `off` | Repair failed execute_python and statistics calls (PIPELINE_PYTHON_REPAIR): classify the failure, let a model fix the code or arguments under the AST gate, the gateway and the budgets; the investigator sees only the final outcome. | Failed execute_python and statistics calls get a repair loop and a static check; [repair-loop.md](repair-loop.md), [sandbox.md](sandbox.md) |
| `python_repair_max_attempts` | `PIPELINE_PYTHON_REPAIR_MAX_ATTEMPTS` | `2` | Repair attempts per failed execute_python or statistics call. | Attempt cap of that repair loop; [repair-loop.md](repair-loop.md) |
| `max_sql_calls` | `PIPELINE_MAX_SQL_CALLS` | `12` | Data queries per investigator; 0 means no cap. | Data queries per investigator (also its brief budget); [agent-runs.md](agent-runs.md) |
| `shared_cache` | `PIPELINE_SHARED_CACHE` | `on` | Share identical SQL results between investigators of a run. | Identical SQL of different investigators runs once per run; [pipeline.md](pipeline.md) |
| `cache_max_entries` | `PIPELINE_CACHE_MAX_ENTRIES` | `256` | Entries of the run-scoped SQL result cache. | Size of that cache; [pipeline.md](pipeline.md) |
| `toolset` | `PIPELINE_TOOLSET` | `on` | Investigators get build_registry's 27 tools, not just 5. | Investigators get the 27-tool registry instead of 5 tools; [tools.md](tools.md) |
| `tool_retrieval` | `PIPELINE_TOOL_RETRIEVAL` | `off` | Show investigators only the top-K tools for their task (plus a core set). | Each investigator sees only allowlist tools matching its task (`tool_narrowing` event); [tools.md](tools.md) |
| `tool_retrieval_k` | `PIPELINE_TOOL_RETRIEVAL_K` | `8` | Optional tools retrieved per investigator; core tools are extra. | How many tools tool_retrieval selects; [tools.md](tools.md) |
| `scan_budget_bytes` | `PIPELINE_SCAN_BUDGET_BYTES` | `53687091200` | Estimated scan per run (investigator SQL); 0 is off. | Run-wide cap on the estimated bytes scanned by investigator SQL; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `max_cost_usd` | `PIPELINE_MAX_COST_USD` | `unset` | Dollar budget for the run (PIPELINE_MAX_COST_USD); an explicit `BudgetConfig.max_cost_usd` wins. None: no dollar budget. | Dollar budget: refuses model calls once spent, `cost_budget` event per phase; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `llm_max_concurrency` | `PIPELINE_LLM_MAX_CONCURRENCY` | `4` | In-flight LLM requests through the shared queue; 0 is off. | Concurrency of the shared LLM call queue; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `llm_requests_per_minute` | `PIPELINE_LLM_REQUESTS_PER_MINUTE` | `unset` | Provider request rate limit of the shared LLM queue; unset means no limit. | Request rate limit of that queue; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `llm_tokens_per_minute` | `PIPELINE_LLM_TOKENS_PER_MINUTE` | `unset` | Provider token rate limit of the shared LLM queue; unset means no limit. | Token rate limit of that queue; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `llm_queue_max_wait_s` | `PIPELINE_LLM_QUEUE_MAX_WAIT_S` | `120.0` | Seconds a call may wait in the shared LLM queue before it fails. | Longest wait in that queue; [llm-queue-and-cost.md](llm-queue-and-cost.md) |
| `memory` | `PIPELINE_MEMORY` | `off` | Put approved workspace memory in the prompts. | Approved workspace memory is retrieved into planner prompts (`memory_used` event); [memory.md](memory.md) |
| `brief_memory` | `PIPELINE_BRIEF_MEMORY` | `off` | Put relevant approved memories in each investigator brief (needs `memory`); an investigator whose brief carries memories reads memory only through it. | Approved memories are added to investigator briefs; [memory.md](memory.md), [agent-runs.md](agent-runs.md) |
| `brief_memory_tokens` | `PIPELINE_BRIEF_MEMORY_TOKENS` | `600` | Token budget of the memory section of an investigator brief. | Token budget of that brief section; [memory.md](memory.md) |
| `reflect` | `PIPELINE_REFLECT` | `off` | Run the Reflect phase that proposes candidate memories (one LLM call). | The Reflect phase proposes candidate memories for review; [reflect.md](reflect.md) |
| `retrieval_mode` | `PIPELINE_RETRIEVAL_MODE` | `keyword` | hybrid adds embedding retrieval (EMBEDDING_* settings) to schema and memory. | `hybrid` adds vector retrieval (RRF) to schema and memory retrieval; [hybrid-retrieval.md](hybrid-retrieval.md) |
| `verify_step` | `PIPELINE_VERIFY_STEP` | `on` | Level 1: deterministic step checks. | Verify level 1: deterministic checks per finding; [verification.md](verification.md) |
| `verify_finding` | `PIPELINE_VERIFY_FINDING` | `on` | Level 2: finding checks (critic, verifier agent), if built. | Verify level 2: critic or verifier agent, when one is built; [verification.md](verification.md) |
| `verify_report` | `PIPELINE_VERIFY_REPORT` | `on` | Level 3: audit of the final report. | Verify level 3: audit of the report's figures against stored results; [verification.md](verification.md) |
| `critic` | `PIPELINE_CRITIC` | `off` | Build the L2 LLM critic when `critic=` is not passed. | Builds the level 2 LLM critic; [verification.md](verification.md) |
| `verifier_agent` | `PIPELINE_VERIFIER_AGENT` | `off` | Build the isolated verifier agent (needs `verify_finding`). | Builds the isolated verifier agent for level 2; [verification.md](verification.md) |
| `synthesis` | `PIPELINE_SYNTHESIS` | `off` | Write a grounded `## Answer` section (answer, key points, limits) at the top of the final and partial reports; one LLM call, deterministic fallback. | A grounded `## Answer` section (answer, key points, limits) on top of the final and partial reports; `synthesis_built` and `synthesis_fallback` events; [synthesis.md](synthesis.md) |
| `plan_critique` | `PIPELINE_PLAN_CRITIQUE` | `off` | Critique the plan before Execute (checks + LLM critic `plan_critic`); a `revise` verdict replans, at most `plan_critique_rounds` times, outside the replan budget. | Checks and an LLM critique of the plan before Execute (`plan_critique` event); [planning.md](planning.md) |
| `plan_critique_rounds` | `PIPELINE_PLAN_CRITIQUE_ROUNDS` | `1` | Most critique rounds (plan revisions) per run. | Revision cap of that critique; [planning.md](planning.md) |
| `context_total_tokens` | `PIPELINE_CONTEXT_TOTAL_TOKENS` | `40000` | Token budget of a whole built prompt. | Whole-prompt token budget of the Context Builder; [context.md](context.md) |
| `context_system_tokens` | `PIPELINE_CONTEXT_SYSTEM_TOKENS` | `4000` | Token budget of the system section. | Token budget of one prompt section; [context.md](context.md) |
| `context_objective_tokens` | `PIPELINE_CONTEXT_OBJECTIVE_TOKENS` | `2000` | Token budget of the objective section. | Token budget of one prompt section; [context.md](context.md) |
| `context_metrics_tokens` | `PIPELINE_CONTEXT_METRICS_TOKENS` | `3000` | Token budget of the metric definitions section. | Token budget of one prompt section; [context.md](context.md) |
| `context_schema_tokens` | `PIPELINE_CONTEXT_SCHEMA_TOKENS` | `10000` | Token budget of the schema section. | Token budget of one prompt section; [context.md](context.md) |
| `context_plan_tokens` | `PIPELINE_CONTEXT_PLAN_TOKENS` | `3000` | Token budget of the plan outline section. | Token budget of one prompt section; [context.md](context.md) |
| `context_plan_node_tokens` | `PIPELINE_CONTEXT_PLAN_NODE_TOKENS` | `1000` | Token budget of the step currently worked on. | Token budget of one prompt section; [context.md](context.md) |
| `context_findings_tokens` | `PIPELINE_CONTEXT_FINDINGS_TOKENS` | `8000` | Token budget of the findings section. | Token budget of one prompt section; [context.md](context.md) |
| `context_tool_results_tokens` | `PIPELINE_CONTEXT_TOOL_RESULTS_TOKENS` | `6000` | Token budget of the recent tool results section. | Token budget of one prompt section; [context.md](context.md) |
| `brief_schema_tokens` | `PIPELINE_BRIEF_SCHEMA_TOKENS` | `2000` | Schema slice of an investigator brief (tokens). | Schema slice of an investigator brief; [context.md](context.md), [agent-runs.md](agent-runs.md) |
| `context_memory_tokens` | `PIPELINE_CONTEXT_MEMORY_TOKENS` | `8000` | Token budget of the memory section. | Token budget of one prompt section; [context.md](context.md) |
| `context_reason_tokens` | `PIPELINE_CONTEXT_REASON_TOKENS` | `600` | Token budget of the reason section (replan reason). | Token budget of one prompt section; [context.md](context.md) |
| `context_scratchpad_tokens` | `PIPELINE_CONTEXT_SCRATCHPAD_TOKENS` | `800` | Token budget of the investigator's pinned scratchpad. | Token budget of the investigator's pinned scratchpad section; [context.md](context.md), [investigator.md](investigator.md) |
| `context_last_k_tool_results` | `PIPELINE_CONTEXT_LAST_K_TOOL_RESULTS` | `5` | How many recent tool results a prompt may carry. | Recent tool results a prompt may carry; [context.md](context.md) |
<!-- END GENERATED: flags -->

## Event kinds

`tool_result` and `checkpoint` events carry a `payload.kind` ([run-events.md](run-events.md)). The
kind strings below are read from the code constants; the emitter modules and payload keys are
written by hand next to them in `dataworker/pipeline/flag_docs.py`. Payloads are redacted and
capped at 16 KiB by the sink. Kinds that are not in this table show up as a generic line in the
CLI trace (`python -m dataworker.cli trace <run_id>`) and as a "Tool result" row in the web trace.

<!-- BEGIN GENERATED: events -->
| Kind | Event type | Emitted by (under dataworker/) | Payload keys besides `kind` |
|---|---|---|---|
| `run_started` | `tool_result` | `pipeline/nodes.py`, `pipeline/build.py` | objective |
| `pipeline_configured` | `tool_result` | `pipeline/build.py` | every PipelineConfig field |
| `schema_explored` | `tool_result` | `pipeline/nodes.py` | tables |
| `ambiguity_assumed` | `tool_result` | `pipeline/nodes.py` | notes |
| `verified` | `tool_result` | `pipeline/nodes.py` | verdict, steps, rejected, empty_results, unreadable, critic, verifier, skipped_levels, repeated_sql (only when a retry re-ran a rejected query) |
| `verification_skipped` | `tool_result` | `pipeline/nodes.py` | level, reason |
| `finding_deduplicated` | `tool_result` | `pipeline/nodes.py` | dropped, kept, reason |
| `final_report` | `tool_result` | `pipeline/nodes.py` | report_kind, markdown, markdown_truncated |
| `cost_budget` | `tool_result` | `pipeline/cost_wiring.py` | phase, spent_usd, max_usd, remaining_usd, status, by_tier, unpriced_models |
| `cost_unpriced` | `tool_result` | `pipeline/cost_wiring.py`, `llm/cost.py` | model, caller, enforcement, max_usd |
| `context_built` | `tool_result` | `context/events.py`, `investigator/graph.py` | agent, source, budget, total_tokens, truncated, compacted, dropped, excluded, sections (prompt) or original_tokens, kept_verbatim_messages, digested_* (history) |
| `plan_saved` | `tool_result` | `planning/node.py`, `planning/critique.py` | rev, steps, replan |
| `plan_critique` | `tool_result` | `planning/critique.py` | round, rounds, rev, verdict, critic, n_issues, by_kind, by_severity, issues, critic_error; error (verdict revise_failed) |
| `synthesis_built` | `tool_result` | `pipeline/synthesis.py` | key_points, dropped_sentences, dropped, tokens, findings, confidence, model_confidence, confidence_ceiling, ceiling_rules, ceiling_inputs, fallback, partial |
| `synthesis_fallback` | `tool_result` | `pipeline/synthesis.py` | reason, findings, dropped_sentences |
| `replan_triggered` | `tool_result` | `planning/replan.py` | trigger, reason, affected_step_ids, keep_findings, from_rev |
| `replan_blocked` | `tool_result` | `planning/replan.py` | trigger, blocked_by, rev |
| `brief_built` | `tool_result` | `agents/brief.py` | prompt_version, agent_run_id, plan_step_ids, quality_score, quality_missing, schema_slice_ids, schema_tables, memory_ids, known_finding_ids, budget, counts |
| `fan_out_started` | `tool_result` | `orchestrator/fanout.py` | wave, step_ids, agent_run_ids, max_parallel, sub_budget, timeout_s, deferred |
| `investigator_started` | `tool_result` | `orchestrator/fanout.py` | step_id, agent_run_id, invocation, budget |
| `investigator_finished` | `tool_result` | `orchestrator/fanout.py` | step_id, agent_run_id, status, findings, tokens, error |
| `investigator_cancelled` | `tool_result` | `orchestrator/fanout.py` | step_id, agent_run_id, reason, status, started, interrupted, abandoned |
| `fan_out_collected` | `tool_result` | `orchestrator/fanout.py` | steps, done, failed, findings, tokens |
| `hypothesis_refuted` | `tool_result` | `orchestrator/fanout.py` | hypothesis_id, steps |
| `orchestrator_started` | `tool_result` | `orchestrator/agent.py` | max_turns, tools, max_parallel, pool_tokens |
| `orchestrator_decision` | `tool_result` | `orchestrator/agent.py` | turn, tool, args, reason, ok, code, message |
| `orchestrator_stopped` | `tool_result` | `orchestrator/agent.py` | reason, turns, spawned, refusals, tokens, fallback, error |
| `orchestrator_clarification` | `tool_result` | `orchestrator/session.py` | question, status, phase |
| `step_stopped_early` | `tool_result` | `orchestrator/fanout.py` | step_id, agent_run_id, stop_reason, findings, tokens, caveat |
| `investigator_stuck` | `tool_result` | `investigator/graph.py`, `investigator/stuck.py` | detector, rung, evidence, tool, pattern, narrowed_tools |
| `finalize_nudge` | `tool_result` | `investigator/graph.py` | agent, step |
| `wrap_up_hint` | `tool_result` | `investigator/graph.py` | agent, step, tokens_used, tokens_left |
| `scratchpad_note` | `tool_result` | `investigator/scratchpad.py`, `tools` | agent, note_kind, size, evicted, unverified, preview |
| `tool_narrowing` | `tool_result` | `investigator/graph.py`, `tools/retrieval.py` | k, allowed, selected, retrieved, core, dropped, spec_tokens_before, spec_tokens_after |
| `sql_cache_hit` | `tool_result` | `execution/executor.py` | coalesced, artifact_id, normalized_sql |
| `repair_attempt` | `tool_result` | `repair/loop.py`, `repair/python_repair.py` | index, class, error_code, outcome; sql_hash (SQL); tool, tokens, gate_class (Python) |
| `repair_escalated` | `tool_result` | `repair/loop.py` | reason, class, attempts |
| `verification` | `tool_result` | `verification/node.py` | finding_id, severity, l1, critic (verdict, reasons, caveats, guard, valid, prompt_version) |
| `verifier` | `tool_result` | `verification/agent.py` | finding_id, severity, verdict, stop, reasons, differences, evidence_artifact_ids, agent_run_id, prompt_version, memory_veto, tokens_used, steps, sql_calls, call_tokens, tools_called, budget_tokens, budget_steps, wrapped_up, salvaged |
| `memory_deprecation_proposed` | `tool_result` | `verification/memory_veto.py` | memory_id, finding_id, reason, workspace_id |
| `memory_used` | `tool_result` | `memory/manager.py` | workspace_id, memories (id, kind, key, version) |
| `memory_decision` | `tool_result` | `memory/manager.py` | action, workspace_id, outcome, reason, memory_kind, key, content_sha256, memory_id, detail, actor |
| `reflection` | `tool_result` | `memory/reflect.py`, `pipeline/reflect.py` | prompt_version, workspace_id, llm_used, tokens, proposed, dropped_evidence_ids, dropped_llm_candidates, errors, decisions; failed, error |
| `clarification_asked` | `checkpoint` | `clarify/node.py` | questions |
| `clarification_resolved` | `checkpoint` | `clarify/node.py` | clarified, interactive |
| `clarification_assumed` | `checkpoint` | `clarify/node.py` | clarified, interactive |
| `clarification_skipped` | `checkpoint` | `clarify/node.py` | none |
| `clarification_execute_asked` | `checkpoint` | `clarify/node.py` | round, question |
| `clarification_execute` | `checkpoint` | `clarify/node.py` | round, clarified, assumed |
<!-- END GENERATED: events -->

## Reading the new events

`python -m dataworker.cli trace <run_id>` prints one line per event. These kinds have a dedicated
line: `orchestrator_started`, `orchestrator_decision`, `orchestrator_stopped`,
`investigator_cancelled`, `investigator_stuck`, `repair_attempt`, `context_built` (agent, tokens
used of budget, number of truncated sections), `cost_budget`, `plan_critique`, `replan_triggered`
(with its trigger), `verification_skipped`, `memory_used`, `sql_cache_hit` (marked when coalesced
with an in-flight query), `tool_narrowing` and `scratchpad_note`. The web console labels the same
kinds in `web/src/lib/events.ts`.

## Keeping this page current

The flag, role, caller and event tables sit between `BEGIN GENERATED` and `END GENERATED`
markers. Regenerate them after changing a flag, a role or an event kind:

```
uv run python -m dataworker.pipeline.flag_docs --write
```

`tests/pipeline/test_flag_docs.py` fails when a table differs from the generated one, when a
`PipelineConfig` field has no `Field(description=...)` or no line in `FLAG_NOTES`, and when a
module-level event-kind constant (`EVENT_*`, `KIND_*`, `*_KIND`) is neither listed in `EVENTS`
nor in `NOT_RUN_EVENTS` in `dataworker/pipeline/flag_docs.py`. `--check` runs the staleness check
without pytest. The prose around the tables and the two diagrams are written by hand and are not
checked.
