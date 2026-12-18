"""Explicit replan triggers (pure functions) and the adapter from a decision to the Planner.

Four triggers, checked in this order, then two guards:

1. `step_failed`: the repair loop escalated a step AND the step is out of attempts.
2. `finding_rejected`: the verifier returned REPLAN (the orchestrator's verdict).
3. `hypothesis_refuted`: a hypothesis was refuted AND another is left unanswered with no step to
   run. A refutation alone is a result, not a reason to replan.
4. `schema_assumption_invalid`: a finding says the schema is not what the plan assumed (its
   caveat or a follow-up carries the tag `schema_assumption_invalid`).

Guards (a trigger that fires is still not obeyed when): the run is out of replans
(`max_replans`), or too little step / token budget remains for a new plan to be worth executing.
Both route to PARTIAL: report what is known instead of starting a plan that cannot finish.
"""

from __future__ import annotations

import contextlib
import enum
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.orchestrator.budget import BudgetConfig, BudgetUsage
from dataworker.orchestrator.state import FindingRef, Verdict
from dataworker.planning.models import (
    Hypothesis,
    HypothesisStatus,
    PlanTree,
    StepStatus,
)
from dataworker.planning.planner import PlannerInput
from dataworker.planning.repository import RevisionInfo
from dataworker.repair.classify import FailureClass
from dataworker.repair.loop import RepairOutcome

PLAN_NODE = "plan"
EVENT_KIND_REPLAN = "replan_triggered"
EVENT_KIND_REPLAN_BLOCKED = "replan_blocked"
EVENT_KIND_PLAN_SAVED = "plan_saved"
MAX_REASON = 300
MAX_AFFECTED = 30
SCHEMA_ASSUMPTION_TAG = "schema_assumption_invalid"


class ReplanTrigger(enum.StrEnum):
    STEP_FAILED = "step_failed"
    FINDING_REJECTED = "finding_rejected"
    HYPOTHESIS_REFUTED = "hypothesis_refuted"
    SCHEMA_ASSUMPTION_INVALID = "schema_assumption_invalid"
    # Not an execution trigger: the plan self-critique (PIPELINE_PLAN_CRITIQUE) asks for a better
    # plan BEFORE Execute. `evaluate_replan` never returns it and `count_replans` ignores it.
    PLAN_CRITIQUE = "plan_critique"


class ReplanDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger: ReplanTrigger
    reason: str = Field(max_length=MAX_REASON)
    affected_step_ids: list[str] = Field(default_factory=list, max_length=MAX_AFFECTED)
    # False when the verifier rejected the evidence itself: the planner must not build on it.
    keep_findings: bool = True


class ReplanChoice(enum.StrEnum):
    CONTINUE = "continue"  # no trigger: keep executing the current plan
    REPLAN = "replan"
    PARTIAL = "partial"  # a trigger fired but replanning is not allowed: report what we have


class BlockReason(enum.StrEnum):
    REPLAN_LIMIT = "replan_limit"
    LOW_STEP_BUDGET = "low_step_budget"
    LOW_TOKEN_BUDGET = "low_token_budget"


@dataclass(frozen=True)
class ReplanPolicy:
    max_replans: int = 2
    max_step_attempts: int = 2  # a failed step is retried until it has run this many times
    min_remaining_steps: int = 4  # orchestrator steps (plan + execute + verify + a spare)
    min_remaining_tokens: int = 20_000


@dataclass(frozen=True)
class SchemaNote:
    """A finding that reports a wrong schema assumption (built from the finding by the caller)."""

    finding_id: str
    step_id: str | None
    text: str


@dataclass(frozen=True)
class StepFailure:
    step_id: str
    outcome: RepairOutcome


class ReplanVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    choice: ReplanChoice
    decision: ReplanDecision | None = None  # set for REPLAN and PARTIAL (the trigger that fired)
    blocked_by: BlockReason | None = None


_NO_REPLAN_HELP = frozenset({FailureClass.SOURCE_UNAVAILABLE})  # a new plan cannot fix an outage


def _clip(text: str, limit: int = MAX_REASON) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check_step_failed(
    tree: PlanTree, failures: Sequence[StepFailure], max_step_attempts: int
) -> ReplanDecision | None:
    """Escalated repair outcome on a step that has used all its attempts."""
    exhausted: list[StepFailure] = []
    for f in failures:
        if f.outcome.status != "escalate" or f.outcome.failure_class in _NO_REPLAN_HELP:
            continue
        step = tree.step(f.step_id)
        if step.status is StepStatus.FAILED and step.attempts >= max_step_attempts:
            exhausted.append(f)
    if not exhausted:
        return None
    first = exhausted[0]
    hint = first.outcome.suggestions_for_replan[:1]
    reason = f"step {first.step_id} failed after repair ({first.outcome.failure_class.value}): " + (
        first.outcome.reason or "no reason given"
    )
    if hint:
        reason += f" Suggestion: {hint[0]}"
    return ReplanDecision(
        trigger=ReplanTrigger.STEP_FAILED,
        reason=_clip(reason),
        affected_step_ids=[f.step_id for f in exhausted][:MAX_AFFECTED],
    )


def check_finding_rejected(
    verdict: Verdict | None, rejected_step_ids: Sequence[str] = (), reason: str = ""
) -> ReplanDecision | None:
    """The verifier said REPLAN. (RETRY_EXECUTE re-runs steps and is not a replan.)"""
    if verdict is not Verdict.REPLAN:
        return None
    return ReplanDecision(
        trigger=ReplanTrigger.FINDING_REJECTED,
        reason=_clip(reason or "the verifier rejected a finding"),
        affected_step_ids=list(rejected_step_ids)[:MAX_AFFECTED],
        keep_findings=False,
    )


def dependents_of(tree: PlanTree, step_ids: Sequence[str]) -> list[str]:
    """`step_ids` plus every unfinished step that depends on one of them, directly or not, in plan
    order. A step waiting for a rejected parent can never run (its dependency is not done), so a
    replan must hand it back to the planner together with the parent."""
    wanted = set(step_ids)
    grew = True
    while grew:
        grew = False
        for s in tree.steps:
            if s.id in wanted or s.status is StepStatus.DONE:
                continue
            if any(d in wanted for d in s.depends_on):
                wanted.add(s.id)
                grew = True
    return [s.id for s in tree.steps if s.id in wanted]


def check_hypothesis_refuted(tree: PlanTree) -> ReplanDecision | None:
    """A refuted hypothesis is a result, never a reason to replan by itself.

    The plan has run out of road only when a hypothesis is refuted AND another one is left
    unanswered: open, nothing running or pending for it, and no step of it done (its steps were
    skipped or cancelled). Hypotheses that have a finished step are answered; failed and
    rejected steps have their own triggers (`step_failed`, `finding_rejected`).
    """
    refuted = [h for h in tree.hypotheses if h.status is HypothesisStatus.REFUTED]
    if not refuted:
        return None
    live = {
        s.hypothesis_id for s in tree.steps if s.status in (StepStatus.PENDING, StepStatus.RUNNING)
    }
    answered = {s.hypothesis_id for s in tree.steps if s.status is StepStatus.DONE}
    unanswered = [
        h
        for h in tree.hypotheses
        if h.status is HypothesisStatus.OPEN and h.id not in live and h.id not in answered
    ]
    if not unanswered or any(
        h.status is HypothesisStatus.OPEN and h.id in live for h in tree.hypotheses
    ):
        return None
    refuted_ids = {h.id for h in refuted}
    affected = [
        s.id
        for s in tree.steps
        if s.hypothesis_id in refuted_ids and s.status in (StepStatus.PENDING, StepStatus.RUNNING)
    ]
    names = "; ".join(f"{h.id}: {h.statement}" for h in refuted)
    left = "; ".join(f"{h.id}: {h.statement}" for h in unanswered)
    return ReplanDecision(
        trigger=ReplanTrigger.HYPOTHESIS_REFUTED,
        reason=_clip(f"refuted: {names}; still unanswered with no step to run: {left}"),
        affected_step_ids=affected[:MAX_AFFECTED],
    )


def has_schema_tag(*texts: str | None) -> bool:
    """True when any of the texts (a caveat, a follow-up) carries the schema-assumption tag."""
    return any(t is not None and SCHEMA_ASSUMPTION_TAG in t.lower() for t in texts)


def check_schema_assumption_invalid(notes: Sequence[SchemaNote]) -> ReplanDecision | None:
    """New schema knowledge invalidates an assumption the plan was built on (minimal form: the
    investigator tagged its finding; there is no schema diffing)."""
    if not notes:
        return None
    first = notes[0]
    steps = list(dict.fromkeys(n.step_id for n in notes if n.step_id))
    return ReplanDecision(
        trigger=ReplanTrigger.SCHEMA_ASSUMPTION_INVALID,
        reason=_clip(f"schema assumption invalid (finding {first.finding_id}): {first.text}"),
        affected_step_ids=steps[:MAX_AFFECTED],
    )


def is_critique_revision(info: RevisionInfo) -> bool:
    """A revision made by the plan self-critique (its reason starts with the trigger)."""
    return (info.reason or "").startswith(f"Trigger: {ReplanTrigger.PLAN_CRITIQUE.value}")


def count_replans(revisions: int | Sequence[RevisionInfo]) -> int:
    """Replans made so far (the first plan is not a replan).

    Given the saved `RevisionInfo`s, revisions made by the plan self-critique are not counted: they
    happen before Execute and never use the run's replan budget. Given a plain count (the number
    of revisions), every revision after the first counts.
    """
    if isinstance(revisions, int):
        return max(0, revisions - 1)
    return max(0, len([r for r in revisions if not is_critique_revision(r)]) - 1)


def evaluate_replan(
    tree: PlanTree,
    *,
    policy: ReplanPolicy = ReplanPolicy(),
    budget_config: BudgetConfig,
    usage: BudgetUsage,
    replans_done: int,
    step_failures: Sequence[StepFailure] = (),
    verdict: Verdict | None = None,
    rejected_step_ids: Sequence[str] = (),
    verdict_reason: str = "",
    schema_notes: Sequence[SchemaNote] = (),
) -> ReplanVerdict:
    decision = (
        check_step_failed(tree, step_failures, policy.max_step_attempts)
        or check_finding_rejected(verdict, rejected_step_ids, verdict_reason)
        or check_hypothesis_refuted(tree)
        or check_schema_assumption_invalid(schema_notes)
    )
    if decision is None:
        return ReplanVerdict(choice=ReplanChoice.CONTINUE)
    blocked = _blocked_by(policy, budget_config, usage, replans_done)
    if blocked is not None:
        return ReplanVerdict(choice=ReplanChoice.PARTIAL, decision=decision, blocked_by=blocked)
    return ReplanVerdict(choice=ReplanChoice.REPLAN, decision=decision)


def _blocked_by(
    policy: ReplanPolicy, cfg: BudgetConfig, usage: BudgetUsage, replans_done: int
) -> BlockReason | None:
    if replans_done >= policy.max_replans:
        return BlockReason.REPLAN_LIMIT
    if cfg.max_steps - usage.steps < policy.min_remaining_steps:
        return BlockReason.LOW_STEP_BUDGET
    if cfg.max_tokens - usage.tokens < policy.min_remaining_tokens:
        return BlockReason.LOW_TOKEN_BUDGET
    return None


# -- adapter --------------------------------------------------------------------------------
_ADVICE = {
    ReplanTrigger.HYPOTHESIS_REFUTED: (
        "Do not test the refuted hypotheses again: propose different ones."
    ),
    ReplanTrigger.SCHEMA_ASSUMPTION_INVALID: (
        "Re-plan against the real schema: drop steps that rely on the invalid assumption."
    ),
    ReplanTrigger.PLAN_CRITIQUE: (
        "Nothing has run yet. Fix the issues listed below and keep the parts of the plan that "
        "are sound."
    ),
}
_STATEMENT_SHORT = 80


def affected_hypotheses(decision: ReplanDecision, previous: PlanTree | None) -> list[Hypothesis]:
    """Hypotheses the replan is about: those of the affected steps and, for a refutation, the
    refuted ones of the previous plan. Empty without a previous plan."""
    if previous is None:
        return []
    ids = {s.hypothesis_id for s in previous.steps if s.id in set(decision.affected_step_ids)}
    if decision.trigger is ReplanTrigger.HYPOTHESIS_REFUTED:
        ids |= {h.id for h in previous.hypotheses if h.status is HypothesisStatus.REFUTED}
    return [h for h in previous.hypotheses if h.id in ids]


def settled_results(previous: PlanTree | None) -> str:
    """The refuted hypotheses of the previous plan as answers, with the evidence of each: the
    planner must not test them again. Empty when none was refuted."""
    if previous is None:
        return ""
    parts: list[str] = []
    for h in previous.hypotheses:
        if h.status is not HypothesisStatus.REFUTED:
            continue
        ids = [s.result_summary_id for s in previous.steps_for(h.id) if s.result_summary_id]
        evidence = f" (evidence {', '.join(ids[:3])})" if ids else ""
        parts.append(f"refuted {h.id}: {_clip(h.statement, _STATEMENT_SHORT)}{evidence}")
    if not parts:
        return ""
    return "; ".join(parts[:5]) + ". Do not plan steps to test them again."


def describe_reason(decision: ReplanDecision, previous: PlanTree | None = None) -> str:
    """The text the planner sees: trigger, reason, the steps and hypotheses whose approach failed
    (hypotheses need the previous plan) and what the new plan must do about it."""
    text = f"Trigger: {decision.trigger.value}. {decision.reason}"
    if decision.affected_step_ids:
        text += f" Affected steps: {', '.join(decision.affected_step_ids)}."
    hyps = affected_hypotheses(decision, previous)
    if hyps:
        shown = "; ".join(f"{h.id} ({_clip(h.statement, _STATEMENT_SHORT)})" for h in hyps[:5])
        text += f" Affected hypotheses: {shown}."
    settled = settled_results(previous)
    if settled:
        text += f" Settled results (verified answers, not failures): {settled}"
    if decision.trigger in _ADVICE:
        text += f" {_ADVICE[decision.trigger]}"
    if not decision.keep_findings:
        text += " Findings from the affected steps were rejected: do not rely on them."
    return text


def to_planner_input(
    decision: ReplanDecision,
    previous: PlanTree,
    *,
    objective: str,
    metrics_text: str = "",
    schema_slice: str = "",
    findings: Sequence[FindingRef] = (),
) -> PlannerInput:
    """Previous plan + reason in, ready for `Planner.plan`. Rejected findings are filtered out of
    the context when `keep_findings` is false (the affected steps' result ids)."""
    if not decision.keep_findings:
        rejected = {
            s.result_summary_id
            for s in previous.steps
            if s.id in set(decision.affected_step_ids) and s.result_summary_id
        }
        findings = [f for f in findings if f.id not in rejected]
    return PlannerInput(
        objective=objective,
        metrics_text=metrics_text,
        schema_slice=schema_slice,
        findings=findings,
        previous=previous,
        replan_reason=describe_reason(decision, previous),
    )


def replan_event_payload(decision: ReplanDecision, *, from_rev: int) -> dict[str, object]:
    return {
        "kind": EVENT_KIND_REPLAN,
        "trigger": decision.trigger.value,
        "reason": decision.reason,
        "affected_step_ids": decision.affected_step_ids,
        "keep_findings": decision.keep_findings,
        "from_rev": from_rev,
    }


def blocked_event_payload(verdict: ReplanVerdict, *, rev: int) -> dict[str, object]:
    assert verdict.decision is not None and verdict.blocked_by is not None
    return {
        "kind": EVENT_KIND_REPLAN_BLOCKED,
        "trigger": verdict.decision.trigger.value,
        "blocked_by": verdict.blocked_by.value,
        "rev": rev,
    }


def emit_replan_verdict(
    sink: EventSink | None, run_id: str | None, verdict: ReplanVerdict, *, rev: int
) -> None:
    """Record a REPLAN or PARTIAL verdict. Telemetry never breaks planning: failures are
    swallowed. Keys make a node re-run after resume emit each event once."""
    if sink is None or run_id is None or verdict.decision is None:
        return
    if verdict.choice is ReplanChoice.REPLAN:
        payload, key = replan_event_payload(verdict.decision, from_rev=rev), f"replan:{rev}"
    elif verdict.choice is ReplanChoice.PARTIAL:
        payload, key = blocked_event_payload(verdict, rev=rev), f"replan_blocked:{rev}"
    else:
        return
    with contextlib.suppress(Exception):
        sink.emit(
            run_id, EventType.TOOL_RESULT, node=PLAN_NODE, payload=payload, idempotency_key=key
        )
