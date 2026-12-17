"""The Planner: objective + context in, a validated `PlanTree` out.

The model replies with a `PlanDraft` (hypotheses and steps only: it cannot set statuses, attempts
or results). The draft becomes a `PlanTree` whose ids are namespaced by revision, so ids stay
unique across replans (the orchestrator's `done_step_ids` only ever grows). A reply that fails
validation gets ONE automatic repair turn showing the errors; if that fails too, `PlanningError`.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import BuiltContext
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.orchestrator.state import FindingRef
from dataworker.planning.context import build_planner_context, planner_messages
from dataworker.planning.models import (
    ID_PATTERN,
    MAX_DEPENDS,
    MAX_DESCRIPTION,
    MAX_EVIDENCE,
    MAX_HINT,
    MAX_HYPOTHESES,
    MAX_STATEMENT,
    MAX_STEPS,
    Hypothesis,
    PlanStep,
    PlanTree,
    safe_id,
)
from dataworker.planning.prompts import PROMPT_VERSION, build_repair_messages

DEFAULT_MAX_STEPS = 12
# Short, so that the revision prefix ("r12.") still fits the 40-char id limit.
DraftId = Annotated[str, StringConstraints(min_length=1, max_length=30, pattern=ID_PATTERN)]


class PlanningError(Exception):
    """The model could not produce a valid plan (after the repair attempt)."""

    def __init__(self, message: str, errors: Sequence[str] = (), attempts: int = 0) -> None:
        super().__init__(message)
        self.errors = list(errors)
        self.attempts = attempts


class DraftHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: DraftId
    statement: str = Field(min_length=1, max_length=MAX_STATEMENT)
    parent: DraftId | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class DraftStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: DraftId
    hypothesis_id: DraftId
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION)
    tool_hint: str | None = Field(default=None, max_length=MAX_HINT)
    intent: str | None = Field(default=None, max_length=MAX_HINT)
    depends_on: list[DraftId] = Field(default_factory=list, max_length=MAX_DEPENDS)
    expected_evidence: str | None = Field(default=None, max_length=MAX_EVIDENCE)


class PlanDraft(BaseModel):
    """What the model is allowed to say. Structural checks happen when it becomes a PlanTree."""

    model_config = ConfigDict(extra="forbid")

    hypotheses: list[DraftHypothesis] = Field(min_length=1, max_length=MAX_HYPOTHESES)
    steps: list[DraftStep] = Field(min_length=1, max_length=MAX_STEPS)

    def to_tree(self, rev: int) -> PlanTree:
        """Namespace every id with the revision (`r2.s1`) and build the validated tree."""

        def ns(i: str) -> str:
            return safe_id(f"r{rev}.{i}")

        return PlanTree(
            rev=rev,
            hypotheses=[
                Hypothesis(
                    id=ns(h.id),
                    statement=h.statement,
                    confidence=h.confidence,
                    parent=ns(h.parent) if h.parent else None,
                )
                for h in self.hypotheses
            ],
            steps=[
                PlanStep(
                    id=ns(s.id),
                    hypothesis_id=ns(s.hypothesis_id),
                    description=s.description,
                    tool_hint=s.tool_hint,
                    intent=s.intent,
                    depends_on=[ns(d) for d in s.depends_on],
                    expected_evidence=s.expected_evidence,
                )
                for s in self.steps
            ],
        )


@dataclass(frozen=True)
class PlannerInput:
    objective: str
    metrics_text: str = ""
    schema_slice: str = ""
    findings: Sequence[FindingRef] = ()
    previous: PlanTree | None = None
    replan_reason: str | None = None
    memory_text: str = ""  # a pre-rendered, quoted workspace-memory block (untrusted data)
    # Called with every built prompt context (for the `context_built` event); never affects it.
    on_context: Callable[[BuiltContext], None] | None = field(default=None, compare=False)

    @property
    def rev(self) -> int:
        return self.previous.rev + 1 if self.previous else 1


@dataclass(frozen=True)
class PlanResult:
    tree: PlanTree
    tokens_used: int = 0
    attempts: int = 1  # model calls; 2 means the repair turn was needed
    prompt_version: str = PROMPT_VERSION
    errors: list[str] = field(default_factory=list)  # validation errors the repair turn fixed


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """The first JSON object in the reply (fenced or bare). Raises ValueError if none parses."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start = cand.find("{")
        if start < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand[start:])
        except json.JSONDecodeError:
            continue
        return obj
    raise ValueError("no JSON object found in the reply")


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content)


def _tokens(response: BaseMessage, prompt: Sequence[BaseMessage]) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    chars = sum(len(_text(m)) for m in prompt) + len(_text(response))
    return chars // 4 + 1


def _format_errors(exc: ValidationError) -> list[str]:
    out = []
    for e in exc.errors(include_url=False, include_input=False):
        loc = ".".join(str(p) for p in e["loc"])
        out.append(f"{loc}: {e['msg']}" if loc else e["msg"])
    return out[:10]


def _clip(text: Any, limit: int) -> Any:
    if isinstance(text, str) and len(text) > limit:
        return text[: limit - 1].rstrip() + "\u2026"
    return text


def _clip_long_texts(data: Any) -> Any:
    """Shorten over-long free-text fields instead of rejecting a plan that is otherwise valid.

    A one-line description that runs a few characters past the limit carries the same plan;
    failing the whole run for it (two attempts, then ``PlanningError``) turned good plans into
    errors. Only the three free-text fields are clipped; structure, ids and types stay strict.
    """
    if not isinstance(data, dict):
        return data
    out = dict(data)
    hyps = out.get("hypotheses")
    if isinstance(hyps, list):
        out["hypotheses"] = [
            {**h, "statement": _clip(h.get("statement"), MAX_STATEMENT)}
            if isinstance(h, dict)
            else h
            for h in hyps
        ]
    steps = out.get("steps")
    if isinstance(steps, list):
        out["steps"] = [
            {
                **st,
                "description": _clip(st.get("description"), MAX_DESCRIPTION),
                "expected_evidence": _clip(st.get("expected_evidence"), MAX_EVIDENCE),
            }
            if isinstance(st, dict)
            else st
            for st in steps
        ]
    return out


class Planner:
    """`structured_output=True` asks the provider for the `PlanDraft` schema directly
    (`with_structured_output`); a failure there falls back to the same repair turn as the JSON
    path. The default parses a JSON object from plain text, which works with any chat model."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        structured_output: bool = False,
        budgets: ContextBudgets = DEFAULT_BUDGETS,
        counter: TokenCounter = DEFAULT_COUNTER,
    ) -> None:
        if not 1 <= max_steps <= MAX_STEPS:
            raise ValueError(f"max_steps must be in 1..{MAX_STEPS}")
        self.model = model
        self.max_steps = max_steps
        self.structured_output = structured_output
        self.budgets = budgets
        self.counter = counter

    def plan(self, inp: PlannerInput) -> PlanResult:
        built = build_planner_context(
            objective=inp.objective,
            metrics_text=inp.metrics_text,
            schema_slice=inp.schema_slice,
            findings=inp.findings,
            previous=inp.previous,
            replan_reason=inp.replan_reason,
            max_steps=self.max_steps,
            max_hypotheses=MAX_HYPOTHESES,
            memory_text=inp.memory_text,
            budgets=self.budgets,
            counter=self.counter,
        )
        if inp.on_context is not None:
            with contextlib.suppress(Exception):  # telemetry never breaks planning
                inp.on_context(built)
        messages = planner_messages(built)
        tokens = 0
        reply, tree, errors, used = self._first_try(messages, inp.rev)
        tokens += used
        if tree is not None:
            return PlanResult(tree, tokens)

        repair = build_repair_messages(messages, reply, errors, self.max_steps)
        response = self.model.invoke(repair)
        tokens += _tokens(response, repair)
        tree2, errors2 = self._parse(_text(response), inp.rev)
        if tree2 is None:
            raise PlanningError(
                "planner output invalid after one repair attempt", errors2, attempts=2
            )
        return PlanResult(tree2, tokens, attempts=2, errors=errors)

    # -- internals -----------------------------------------------------------------------
    def _first_try(
        self, messages: list[BaseMessage], rev: int
    ) -> tuple[str, PlanTree | None, list[str], int]:
        if not self.structured_output:
            response = self.model.invoke(messages)
            reply = _text(response)
            tree, errors = self._parse(reply, rev)
            return reply, tree, errors, _tokens(response, messages)
        runnable = self.model.with_structured_output(PlanDraft, include_raw=True)
        out: Any = runnable.invoke(messages)
        raw: BaseMessage = out["raw"]
        used = _tokens(raw, messages)
        reply = _text(raw)
        draft = out.get("parsed")
        if isinstance(draft, PlanDraft):
            tree, errors = self._build(draft, rev)
            return reply, tree, errors, used
        err = out.get("parsing_error")
        return reply, None, [f"structured output not parsed: {err}"], used

    def _parse(self, reply: str, rev: int) -> tuple[PlanTree | None, list[str]]:
        try:
            data = extract_json(reply)
        except ValueError as exc:
            return None, [str(exc)]
        try:
            draft = PlanDraft.model_validate(_clip_long_texts(data))
        except ValidationError as exc:
            return None, _format_errors(exc)
        return self._build(draft, rev)

    def _build(self, draft: PlanDraft, rev: int) -> tuple[PlanTree | None, list[str]]:
        if len(draft.steps) > self.max_steps:
            return None, [f"too many steps: {len(draft.steps)} > {self.max_steps}; merge or drop"]
        try:
            return draft.to_tree(rev), []
        except ValidationError as exc:
            return None, _format_errors(exc)
