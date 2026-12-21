# Plan tree: hypotheses, evidence, steps

The planner turns an objective into a small tree: **hypotheses** that could answer it, and
**steps** that gather evidence for or against each one. Each step is one read-only SQL or
aggregation. The tree lives in our own tables (`app.plan_*`); the LangGraph state holds only the
step ids (`GraphState.plan_step_ids`, `done_step_ids`).

Code: `dataworker/planning/` (`models`, `repository`, `orm`, `planner`, `prompts`, `replan`, `node`, `critique`).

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
    pending --> cancelled: orchestrator drops it before it starts
    running --> done
    running --> failed
    running --> skipped
    failed --> pending: retry
    failed --> skipped
    done --> rejected: verifier rejects the finding
    rejected --> pending: retry
    rejected --> skipped
    skipped --> [*]
    cancelled --> [*]
```

Entering `running` needs every dependency `done` and counts one attempt (`attempts`). A failed,
skipped, cancelled or rejected dependency blocks its dependants. `cancelled` (migration
`0007_plan_step_cancelled`, the `status` CHECK of `app.plan_step`) is terminal like `skipped`: the
orchestrator dropped the step while it still waited for a slot, so it never ran; the report lists
it as "cancelled before it started" and hypothesis refutation ignores it. `next_ready_steps(tree)` returns pending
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
cannot set statuses or results). `PROMPT_VERSION` (`plan-v4`) is stored with every revision. The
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

## Plan self-critique (`PIPELINE_PLAN_CRITIQUE`, default off)

`dataworker/planning/critique.py`. Between Plan and Execute the first plan is checked, and revised
when it has real problems. `PIPELINE_PLAN_CRITIQUE_ROUNDS` (default 1, at most 3) caps the rounds.
Only the first plan is critiqued; execution replans are not.

1. **Deterministic pass** (`deterministic_checks`, no model). Each issue is
   `{kind, ref, severity, suggestion}`; `high` and `medium` ask for a revision, `low` is advisory.

   | kind | severity | flagged when |
   | --- | --- | --- |
   | `evidence_uncovered` | high | a hypothesis (the evidence that must be collected) has no step, neither of its own nor through a refining child hypothesis |
   | `orphan_step` | high | a step belongs to no hypothesis of the plan |
   | `objective_uncovered` | high | the objective (4+ content words) shares no word with any hypothesis or step |
   | `dependency_cycle`, `missing_dependency` | high | steps wait on each other, or on a step id that is not in the plan |
   | `duplicate_hypothesis`, `duplicate_step` | medium | token-set Jaccard of two statements / descriptions is at least 0.8 |
   | `no_success_criterion`, `untestable_criterion` | medium | a step's expected evidence is empty, or vague ("some insight", fewer than 3 content words) |
   | `fan_in_over_budget` | medium | a step depends on more steps than one wave runs (`min(max_plan_steps, max_investigators_per_wave)`) |
   | `no_refutation` | low | neither the hypothesis nor the expected evidence of its steps says what would refute it (a wording heuristic) |

   `PlanTree` already rejects cycles, dangling dependencies and unknown hypotheses when it is
   built, so those checks are a second line of defence for trees that skip validation.
2. **LLM critic** (`LlmPlanCritic`, caller `plan_critic`, planner tier in `llm/tiers.py`): one
   call whose whole context is the objective, the plan tree and a schema summary (no findings,
   memory or metrics). It replies `{issues: [{kind, ref, severity, suggestion}], verdict:
   ok|revise}`; unknown kinds become `other`. The run continues when the call fails or the reply
   is unusable: the event records `critic: "error"` and the deterministic result stands.
3. **Revision.** On `revise` the issues go back to the planner through the replan input path:
   `critique_decision` builds a `ReplanDecision` with the new trigger `plan_critique`
   (`ReplanTrigger.PLAN_CRITIQUE`, never returned by `evaluate_replan`), `to_planner_input` makes
   the input, and the issue list is appended to the reason. The result is saved as the next plan
   revision (reason starts with `Trigger: plan_critique.`) and logged like a replan:
   `replan_triggered` and `plan_saved` with the replan details. After at most ROUNDS revisions the
   latest plan is executed. A planner error while revising keeps the current plan (the event
   verdict is `revise_failed`).

The critique never consumes the run's replan budget: `count_replans(list_revisions(run))` skips
revisions whose reason starts with the `plan_critique` trigger (a plain integer still counts every
revision after the first), so `max_replans` is spent only by execution replans. Its model tokens
are added to the plan node's `tokens_used`.

Events (`tool_result`, node `plan`, one per round, key `plan_critique:<rev>`): `{kind:
"plan_critique", round, rounds, rev, verdict (ok|revise|revise_failed), critic (skipped|ok|error),
critic_error?, n_issues, by_kind, by_severity, issues[:10]}`. With the flag off none of this
exists: no extra model call, event or revision.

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

## Model steps and repeated hypotheses

The planner prompt (`plan-v4`) lists the statistics tools, so steps for "fit / predict / which factors matter / significant" objectives are phrased to use them. It asks for the simplest query that answers (a SQL aggregate for "quantify the effect"), a model only when the objective asks to fit, predict, control or adjust, and for "differs by group" one aggregate per group tested with `compare_means_summary` / `proportion_test`; the plan critic is told not to demand causal designs or models and sees the one-line-per-table list, not a clipped DDL. The deterministic critique has `model_requested_but_no_model_step` (high): the objective asks for a model but no step names one. On a replan, hypotheses that repeat each other or a recorded finding (normalised topic overlap) get one revision with the repeated ones named (`duplicate_hypothesis`, ref `hN~finding-id`). Tool narrowing for an investigator ranks tools against the step question and hypothesis only, not the whole brief.
