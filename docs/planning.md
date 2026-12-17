# Plan tree: hypotheses, evidence, steps

The planner turns an objective into a small tree: **hypotheses** that could answer it, and
**steps** that gather evidence for or against each one. Each step is one read-only SQL or
aggregation. The tree lives in our own tables (`app.plan_*`); the LangGraph state holds only the
step ids (`GraphState.plan_step_ids`, `done_step_ids`).

Code: `dataworker/planning/` (`models`, `repository`, `orm`, `planner`, `prompts`, `replan`, `node`).

## Model

```mermaid
erDiagram
    PlanTree ||--|{ Hypothesis : has
    PlanTree ||--|{ PlanStep : has
    Hypothesis ||--o{ Hypothesis : "parent (refines)"
    Hypothesis ||--|{ PlanStep : "is tested by"
    PlanStep }o--o{ PlanStep : "depends_on"
    PlanTree {
        int rev
    }
    Hypothesis {
        string id
        string statement
        enum status "open supported refuted inconclusive"
        float confidence
        string parent
    }
    PlanStep {
        string id
        string hypothesis_id
        string description
        string tool_hint
        string intent
        list depends_on
        enum status
        string expected_evidence
        string assigned_to
        int attempts
        string result_summary_id
        list artifact_ids
        string caveat
    }
```

`PlanTree` validates on construction: unique ids, every step points at an existing hypothesis,
dependencies and `parent` links exist and are acyclic, at most 8 hypotheses and 30 steps, and
short text caps (300 chars for statements, descriptions, evidence and caveats). Ids match
`[A-Za-z0-9_.:-]{1,40}`. Models are frozen; `mark_step` / `mark_hypothesis` return copies.

## Status transitions

Step (`STEP_TRANSITIONS`; re-applying the current status is a no-op):

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running
    pending --> skipped
    running --> done
    running --> failed
    running --> skipped
    failed --> pending: retry
    failed --> skipped
    done --> rejected: verifier rejects the finding
    rejected --> pending: retry
    rejected --> skipped
    skipped --> [*]
```

Entering `running` needs every dependency `done` and counts one attempt (`attempts`). A failed,
skipped or rejected dependency blocks its dependants. `next_ready_steps(tree)` returns pending
steps whose dependencies are all done, in plan order, and ignores steps under a refuted hypothesis.

Hypothesis (`HYPOTHESIS_TRANSITIONS`): `open` goes to `supported`, `refuted` or `inconclusive`;
each of those can only go back to `open` (new evidence), never directly to another verdict.

`render_for_prompt(tree, budget_chars)` gives a compact outline (ids, statuses, one-line
descriptions, expected evidence, caveats, "result: <id>"). It never includes results or artifact
ids, always fits the budget (shortening lines first, then dropping trailing steps with an
"omitted" note).

## Persistence and revisions (migration `0002_plan_tree`)

| Table | Key | Notes |
| --- | --- | --- |
| `app.plan_revision` | `(run_id, rev)` | `reason` (why it replaced the previous one), `prompt_version`, `created_at` |
| `app.plan_hypothesis` | `(run_id, rev, id)` | `position`, `status`, `confidence`, `parent_id`, `superseded_by_rev` |
| `app.plan_step` | `(run_id, rev, id)` | all step fields, `depends_on` and `artifact_ids` as JSONB, `superseded_by_rev` |

All three reference `app.analysis_run` with `ON DELETE CASCADE`; steps also reference their
hypothesis. Status columns are VARCHAR + CHECK (the `_enum` pattern of `db/models.py`). The
downgrade drops the three tables.

Revision semantics: a plan, first or replan, is a full snapshot saved as revision `N+1`
(`tree.rev` must equal latest + 1, else `PlanRevisionConflict`). Saving sets `superseded_by_rev`
on every row of the older revision; **nothing is deleted**, so progress and statuses of old plans
stay readable (`get_revision`, `list_revisions`). Reads and updates (`update_step`,
`update_hypothesis`) act on the current revision only. Writes lock the run row, so plan writes for
one run are serial.

Ids are namespaced by revision (`r2.s1`): the orchestrator's `done_step_ids` only grows, so a
replanned `s1` must not look done because the old `s1` was.

`PlanRepository` has `InMemoryPlanRepository` and `PostgresPlanRepository`. Both apply the same
pure functions from `models`; `tests/planning/test_repository_contract.py` runs one contract
against both (the Postgres variant is marked `integration`).

## Planner

`Planner(model, max_steps=12, structured_output=False).plan(PlannerInput)` returns a `PlanResult`
(tree, tokens, attempts). The model answers with a `PlanDraft` (hypotheses and steps only; it
cannot set statuses or results). `PROMPT_VERSION` (`plan-v2`) is stored with every revision. The
prompt tells the model to start from hypotheses, make each step one read-only SQL/aggregation,
prefer few steps, state expected evidence, and use only tables in the schema slice.

Parsing: by default a JSON object is extracted from the reply and validated strictly;
`structured_output=True` uses `with_structured_output(PlanDraft)` instead. On a validation error
the model gets ONE repair turn showing the errors; a second failure raises `PlanningError`
(`errors`, `attempts`). Token use of both calls is reported.

`make_plan_node(planner, repo, run_id=..., metrics_text=..., schema_slice=..., replan_provider=...,
sink=...)` is a `GraphState -> NodeResult` for `OrchestratorNodes.plan`; it returns
`plan_step_ids` and `tokens_used`. With a stored plan it replans, using `replan_provider(state)`
or else the state's REPLAN verdict. `PlanningError` propagates (no plan, nothing to execute).

## Replan triggers

`evaluate_replan(...)` is a pure function returning `ReplanVerdict(choice, decision, blocked_by)`
with `ReplanDecision(trigger, reason, affected_step_ids, keep_findings)`. Checked in this order:

| Trigger | Fires when | `keep_findings` |
| --- | --- | --- |
| `step_failed` | the repair loop returned `status="escalate"` for a step that is `failed` with `attempts >= max_step_attempts` (default 2). Not for `source_unavailable`: a new plan cannot fix an outage | true |
| `finding_rejected` | the verifier's verdict is `REPLAN` (`RETRY_EXECUTE` is not a replan) | false: findings of the affected steps are removed from the planner's context |
| `hypothesis_refuted` | a hypothesis is `refuted` and no `open` hypothesis has pending/running steps left | true |
| `schema_assumption_invalid` | a finding of the latest Execute pass carries the tag `schema_assumption_invalid` in its caveat or a suggested follow-up (minimal form: the investigator reports it, there is no schema diffing). `evaluate_replan(schema_notes=[SchemaNote(...)])` | true |

Fan-out sets hypothesis status: after Verify, an `open` hypothesis whose steps have all settled
and whose findings are all `refuted` (or whose steps the verifier rejected) is marked `refuted`
through `update_hypothesis`, which is what makes `hypothesis_refuted` fire with real arguments
(`docs/orchestrator-fanout.md`).

Guards: a fired trigger is not obeyed when it would exceed `max_replans` (default 2, counted as
saved revisions minus one: `count_replans`), or when fewer than `min_remaining_steps` (4)
orchestrator steps or `min_remaining_tokens` (20 000) tokens remain. The verdict is then
`PARTIAL` with `blocked_by` set (`replan_limit`, `low_step_budget`, `low_token_budget`), meaning:
do not return `Verdict.REPLAN`, report what is known.

Adapter: `to_planner_input(decision, previous, ...)` builds the `PlannerInput` (previous plan,
reason text from `describe_reason(decision, previous)`: the trigger, its reason, the affected
steps and the affected hypotheses, plus one line of advice for `hypothesis_refuted` (do not test
the refuted ones again) and `schema_assumption_invalid` (re-plan against the real schema)). The
affected hypotheses are those of the affected steps and, for a refutation, the `refuted` ones of
the previous plan.

In the pipeline, `PipelineNodes.replan_decision` asks `PipelineParts.replan_source` first
(`build_pipeline` sets it to `FanOut.replan_decision`, which hands a decision over once) and only
then falls back to its own checks (verifier-rejected steps, failed steps). So the re-plan prompt
carries the fan-out's `hypothesis_refuted` / `schema_assumption_invalid` trigger and reason, not
the generic "replan requested by the orchestrator". `emit_replan_verdict` writes `tool_result` events
from node `plan` with `kind` `replan_triggered` or `replan_blocked` (idempotent per revision);
`make_plan_node` writes `plan_saved` (with the replan details on a replan). Event failures never
break planning.
