"""The plan tree: hypotheses, each backed by steps that gather evidence.

Pure, frozen Pydantic models. Updates return copies (`mark_step`, `mark_hypothesis`) so a tree
read from a repository can never be mutated behind its back, and so the in-memory and Postgres
repositories apply exactly the same rules. Free-text fields are short by construction: the tree
holds ids and one-liners, never result data (that lives in artifacts and the event tables).
"""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_HYPOTHESES = 8
MAX_STEPS = 30
MAX_STATEMENT = 300
MAX_DESCRIPTION = 300
MAX_EVIDENCE = 300
MAX_CAVEAT = 300
MAX_HINT = 64
MAX_DEPENDS = 10
MAX_ARTIFACTS = 20
MAX_ID = 40

ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"
Id = Annotated[str, StringConstraints(min_length=1, max_length=MAX_ID, pattern=ID_PATTERN)]
RefId = Annotated[str, Field(min_length=1, max_length=64)]  # artifact / summary ids from elsewhere


class PlanError(ValueError):
    """Base class for plan tree errors."""


class UnknownStep(PlanError, KeyError):
    pass


class UnknownHypothesis(PlanError, KeyError):
    pass


class IllegalTransition(PlanError):
    pass


class HypothesisStatus(enum.StrEnum):
    OPEN = "open"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"


class StepStatus(enum.StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"
    REJECTED = "rejected"  # finished, but the verifier rejected its finding
    CANCELLED = "cancelled"  # dropped by the orchestrator before it started; never run


STEP_TRANSITIONS: dict[StepStatus, frozenset[StepStatus]] = {
    StepStatus.PENDING: frozenset({StepStatus.RUNNING, StepStatus.SKIPPED, StepStatus.CANCELLED}),
    StepStatus.RUNNING: frozenset({StepStatus.DONE, StepStatus.FAILED, StepStatus.SKIPPED}),
    # failed / rejected -> pending is a retry; the attempt counter grows when it runs again.
    StepStatus.FAILED: frozenset({StepStatus.PENDING, StepStatus.SKIPPED}),
    StepStatus.DONE: frozenset({StepStatus.REJECTED}),
    StepStatus.REJECTED: frozenset({StepStatus.PENDING, StepStatus.SKIPPED}),
    StepStatus.SKIPPED: frozenset(),
    StepStatus.CANCELLED: frozenset(),  # terminal, like skipped: a new plan revision may redo it
}

HYPOTHESIS_TRANSITIONS: dict[HypothesisStatus, frozenset[HypothesisStatus]] = {
    HypothesisStatus.OPEN: frozenset(
        {HypothesisStatus.SUPPORTED, HypothesisStatus.REFUTED, HypothesisStatus.INCONCLUSIVE}
    ),
    # New evidence may reopen a closed hypothesis, but a verdict does not flip to another verdict.
    HypothesisStatus.SUPPORTED: frozenset({HypothesisStatus.OPEN}),
    HypothesisStatus.REFUTED: frozenset({HypothesisStatus.OPEN}),
    HypothesisStatus.INCONCLUSIVE: frozenset({HypothesisStatus.OPEN}),
}

# A step in one of these states will not run again without an explicit retry.
LIVE_STEP_STATUSES = frozenset({StepStatus.PENDING, StepStatus.RUNNING})


class Hypothesis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Id
    statement: str = Field(min_length=1, max_length=MAX_STATEMENT)
    status: HypothesisStatus = HypothesisStatus.OPEN
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parent: Id | None = None  # a more general hypothesis this one refines


class PlanStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Id
    hypothesis_id: Id
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION)
    tool_hint: str | None = Field(default=None, max_length=MAX_HINT)  # e.g. "run_sql"
    intent: str | None = Field(default=None, max_length=MAX_HINT)  # e.g. "aggregate", "compare"
    depends_on: list[Id] = Field(default_factory=list, max_length=MAX_DEPENDS)
    status: StepStatus = StepStatus.PENDING
    expected_evidence: str | None = Field(default=None, max_length=MAX_EVIDENCE)
    assigned_to: str | None = Field(default=None, max_length=MAX_HINT)  # investigator id
    attempts: int = Field(default=0, ge=0)
    result_summary_id: RefId | None = None  # pointer to the finding / summary, never the data
    artifact_ids: list[RefId] = Field(default_factory=list, max_length=MAX_ARTIFACTS)
    caveat: str | None = Field(default=None, max_length=MAX_CAVEAT)


class PlanTree(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rev: int = Field(default=1, ge=1)
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=MAX_HYPOTHESES)
    steps: list[PlanStep] = Field(min_length=1, max_length=MAX_STEPS)

    @model_validator(mode="after")
    def _check_structure(self) -> PlanTree:
        h_ids = [h.id for h in self.hypotheses]
        s_ids = [s.id for s in self.steps]
        _no_duplicates(h_ids, "hypothesis")
        _no_duplicates(s_ids, "step")
        h_set, s_set = set(h_ids), set(s_ids)
        for h in self.hypotheses:
            if h.parent is not None and h.parent not in h_set:
                raise ValueError(f"hypothesis {h.id!r} has unknown parent {h.parent!r}")
        _check_acyclic(
            {h.id: [h.parent] if h.parent else [] for h in self.hypotheses}, "hypothesis"
        )
        for s in self.steps:
            if s.hypothesis_id not in h_set:
                raise ValueError(f"step {s.id!r} refers to unknown hypothesis {s.hypothesis_id!r}")
            if len(set(s.depends_on)) != len(s.depends_on):
                raise ValueError(f"step {s.id!r} lists a dependency twice")
            for dep in s.depends_on:
                if dep not in s_set:
                    raise ValueError(f"step {s.id!r} depends on unknown step {dep!r}")
        _check_acyclic({s.id: list(s.depends_on) for s in self.steps}, "step dependency")
        return self

    # -- lookups ---------------------------------------------------------------------------
    def step(self, step_id: str) -> PlanStep:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise UnknownStep(step_id)

    def hypothesis(self, hypothesis_id: str) -> Hypothesis:
        for h in self.hypotheses:
            if h.id == hypothesis_id:
                return h
        raise UnknownHypothesis(hypothesis_id)

    def steps_for(self, hypothesis_id: str) -> list[PlanStep]:
        return [s for s in self.steps if s.hypothesis_id == hypothesis_id]

    @property
    def step_ids(self) -> list[str]:
        return [s.id for s in self.steps]


def _no_duplicates(ids: Sequence[str], what: str) -> None:
    seen: set[str] = set()
    for i in ids:
        if i in seen:
            raise ValueError(f"duplicate {what} id {i!r}")
        seen.add(i)


def _check_acyclic(edges: dict[str, list[str]], what: str) -> None:
    """Kahn's algorithm over `node -> things it points at`; leftover nodes form a cycle."""
    remaining = {n: set(t) for n, t in edges.items()}
    while True:
        free = [n for n, t in remaining.items() if not t]
        if not free:
            break
        for n in free:
            del remaining[n]
        for t in remaining.values():
            t.difference_update(free)
    if remaining:
        raise ValueError(f"{what} cycle among {sorted(remaining)}")


# -- operations -----------------------------------------------------------------------------
def next_ready_steps(tree: PlanTree) -> list[PlanStep]:
    """Pending steps whose dependencies are all done, in plan order.

    A dependency that failed, was skipped or was rejected does NOT count as satisfied: the step
    stays blocked until the dependency is retried or the plan is revised. Steps under a refuted
    hypothesis are not offered: their question has already been answered.
    """
    done = {s.id for s in tree.steps if s.status is StepStatus.DONE}
    refuted = {h.id for h in tree.hypotheses if h.status is HypothesisStatus.REFUTED}
    return [
        s
        for s in tree.steps
        if s.status is StepStatus.PENDING
        and s.hypothesis_id not in refuted
        and all(d in done for d in s.depends_on)
    ]


def mark_step(
    tree: PlanTree,
    step_id: str,
    status: StepStatus,
    *,
    result_summary_id: str | None = None,
    artifact_ids: Sequence[str] | None = None,
    caveat: str | None = None,
    assigned_to: str | None = None,
) -> PlanTree:
    """Move a step to `status` along a legal edge; optional fields are set only when given.

    Re-applying the status a step already has is a no-op (safe after a resumed node re-runs).
    Entering `running` needs every dependency done and counts one attempt.
    """
    step = tree.step(step_id)
    updates: dict[str, object] = {}
    if result_summary_id is not None:
        updates["result_summary_id"] = result_summary_id
    if artifact_ids is not None:
        updates["artifact_ids"] = list(artifact_ids)
    if caveat is not None:
        updates["caveat"] = caveat
    if assigned_to is not None:
        updates["assigned_to"] = assigned_to
    if status is not step.status:
        if status not in STEP_TRANSITIONS[step.status]:
            raise IllegalTransition(f"step {step_id!r}: {step.status.value} -> {status.value}")
        if status is StepStatus.RUNNING:
            by_id = {s.id: s for s in tree.steps}
            blocked = [d for d in step.depends_on if by_id[d].status is not StepStatus.DONE]
            if blocked:
                raise IllegalTransition(f"step {step_id!r} is blocked by {blocked}")
            updates["attempts"] = step.attempts + 1
        updates["status"] = status
    new_step = PlanStep.model_validate({**step.model_dump(), **updates})
    return tree.model_copy(
        update={"steps": [new_step if s.id == step_id else s for s in tree.steps]}
    )


def mark_hypothesis(
    tree: PlanTree,
    hypothesis_id: str,
    status: HypothesisStatus,
    *,
    confidence: float | None = None,
) -> PlanTree:
    hyp = tree.hypothesis(hypothesis_id)
    if status is not hyp.status and status not in HYPOTHESIS_TRANSITIONS[hyp.status]:
        raise IllegalTransition(
            f"hypothesis {hypothesis_id!r}: {hyp.status.value} -> {status.value}"
        )
    data = {**hyp.model_dump(), "status": status}
    if confidence is not None:
        data["confidence"] = confidence
    new_hyp = Hypothesis.model_validate(data)
    return tree.model_copy(
        update={"hypotheses": [new_hyp if h.id == hypothesis_id else h for h in tree.hypotheses]}
    )


# -- rendering ------------------------------------------------------------------------------
_MIN_BUDGET = 40
_ELLIPSIS = "…"


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + _ELLIPSIS


def render_for_prompt(tree: PlanTree, budget_chars: int = 3_000) -> str:
    """Compact outline for a prompt: statuses, one-line descriptions and caveats.

    Never includes results, artifact contents or summaries (only that a result exists), so it is
    safe to hand to a model. Always at most `budget_chars` long: it first shortens each line,
    then drops trailing steps and says how many were omitted.
    """
    budget = max(budget_chars, _MIN_BUDGET)
    for desc_len, with_extra in ((160, True), (80, False), (40, False)):
        lines = _outline(tree, desc_len, with_extra)
        text = "\n".join(lines)
        if len(text) <= budget:
            return text
    return _fit(lines, budget, total_steps=len(tree.steps))


def _outline(tree: PlanTree, desc_len: int, with_extra: bool) -> list[str]:
    lines = [f"plan rev {tree.rev}"]
    for h in tree.hypotheses:
        conf = f" conf={h.confidence:.2f}" if h.confidence is not None else ""
        lines.append(f"H {h.id} [{h.status.value}{conf}] {_clip(h.statement, desc_len)}")
        for s in tree.steps_for(h.id):
            deps = f" after {','.join(s.depends_on)}" if s.depends_on else ""
            line = f"  S {s.id} [{s.status.value}]{deps} {_clip(s.description, desc_len)}"
            if with_extra:
                if s.expected_evidence:
                    line += f" | expect: {_clip(s.expected_evidence, 80)}"
                if s.caveat:
                    line += f" | caveat: {_clip(s.caveat, 80)}"
                if s.result_summary_id:
                    line += f" | result: {s.result_summary_id}"
            lines.append(line)
    return lines


def _fit(lines: list[str], budget: int, total_steps: int) -> str:
    kept: list[str] = []
    used = 0
    for line in lines:
        footer_room = 40  # reserve space for the omission note
        if used + len(line) + 1 > budget - footer_room:
            break
        kept.append(line)
        used += len(line) + 1
    shown = sum(1 for line in kept if line.startswith("  S "))
    note = f"(+{total_steps - shown} steps omitted)"
    text = "\n".join([*kept, note])
    return text if len(text) <= budget else text[:budget]


def safe_id(raw: str) -> str:
    """Coerce arbitrary text to a valid `Id` (used when namespacing model-chosen ids)."""
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", raw)[:MAX_ID] or "_"
