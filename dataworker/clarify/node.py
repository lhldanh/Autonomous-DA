"""Plug the clarification flow into the orchestrator graph.

Division of labour (the graph's pause node is unchanged: it is the only place that calls
`interrupt()`, because the instrumented step nodes would record an interrupt as an error):

* Understand (wrapped): after the inner node, detect ambiguity. None -> carry on without
  pausing. Some -> emit `clarification_asked` and set `needs_clarification` with a plain-text
  rendering of the questions; the graph routes Understand -> Clarify -> pause. On the pass after
  the user answered, parse the reply into a `ClarifiedObjective` and emit it.
* Clarify: checks that the questions were recorded; the pause node then raises the interrupt,
  whose payload comes from `ClarificationFlow.pause_payload` (structured questions + options).
* Non-interactive mode never pauses: it applies each question's default and records the
  assumption explicitly as a `clarification_assumed` event.

State stays untouched beyond existing fields. Everything structured (questions, the resolved
objective) is stored as run events (type `checkpoint`, `payload.kind` tells them apart) with
idempotency keys, so a node re-run after a crash or resume reuses the stored record instead of
asking the LLM again. Read the result with `load_clarified_objective(sink, run_id)`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from langgraph.config import get_config

from dataworker.clarify.answer import build_clarified, parse_answer
from dataworker.clarify.detector import AmbiguityDetector
from dataworker.clarify.models import (
    ClarifiedObjective,
    ClarifyingQuestion,
    ResolvedAnswer,
)
from dataworker.db.models import EventType
from dataworker.events import EventSink, run_id_from_config
from dataworker.orchestrator import GraphState, NodeResult, OrchestratorNodes
from dataworker.orchestrator.nodes import Node, noop
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import MAX_TEXT
from dataworker.text2sql.semantic import SemanticLayer

KIND_ASKED = "clarification_asked"
KIND_RESOLVED = "clarification_resolved"
KIND_ASSUMED = "clarification_assumed"
KIND_SKIPPED = "clarification_skipped"
_RESOLVED_KINDS = (KIND_RESOLVED, KIND_ASSUMED)
# Questions the orchestrator agent asks during Execute (`request_clarification`). The question is
# recorded when the node returns (it pauses the graph), the answer when Execute resumes; both are
# events, so a resume in another process finds them. The answer event carries the cumulative
# `ClarifiedObjective` (Understand's clarification, if any, plus every Execute answer).
KIND_EXECUTE_ASKED = "clarification_execute_asked"
KIND_EXECUTE = "clarification_execute"


def render_questions(questions: list[ClarifyingQuestion]) -> str:
    """Plain text for `GraphState.clarification_question` (capped at MAX_TEXT)."""
    lines: list[str] = []
    for q in questions:
        lines.append(f"{q.id}: {q.text}")
        lines.extend(
            f"  {o.id}) {o.label}" + (" [default]" if o.id == q.default else "") for o in q.options
        )
    text = "\n".join(lines)
    if len(text) > MAX_TEXT:  # keep ids and options visible; shorten labels
        lines = []
        for q in questions:
            lines.append(f"{q.id}: {q.text[:80]}")
            lines.extend(f"  {o.id}) {o.label[:30]}" for o in q.options)
        text = "\n".join(lines)
    return text[: MAX_TEXT - 1] + "…" if len(text) > MAX_TEXT else text


class ClarificationFlow:
    def __init__(
        self,
        sink: EventSink,
        detector: AmbiguityDetector | None = None,
        *,
        interactive: bool = True,
        layer: SemanticLayer | None = None,
    ) -> None:
        self._sink = sink
        self._layer = layer
        self._detector = detector or AmbiguityDetector(layer)
        self.interactive = interactive

    # --- wiring ---
    def nodes(self, base: OrchestratorNodes | None = None) -> OrchestratorNodes:
        base = base or OrchestratorNodes()
        return dataclasses.replace(
            base, understand=self.understand(base.understand), clarify=self.clarify
        )

    def understand(self, inner: Node = noop) -> Node:
        def node(state: GraphState, /) -> NodeResult:
            return self._understand(inner, state)

        return node

    def clarify(self, state: GraphState, /) -> NodeResult:
        run_id = self._run_id()
        if self._find(run_id, KIND_ASKED) is None:
            return NodeResult(errors=["clarify ran without recorded questions"])
        return NodeResult()

    def pause_payload(self, state: GraphState, /) -> dict[str, Any]:
        """Interrupt payload for `build_graph(clarification_payload=...)`."""
        payload: dict[str, Any] = {"question": state.clarification_question}
        if state.phase is Phase.EXECUTE:  # the orchestrator's question, not Understand's
            payload["phase"] = Phase.EXECUTE.value
            return payload
        asked = self._find(self._run_id(), KIND_ASKED)
        if asked is not None:
            payload["questions"] = asked["questions"]
        return payload

    # --- logic ---
    def _understand(self, inner: Node, state: GraphState) -> NodeResult:
        raw = inner(state)
        result = raw if isinstance(raw, NodeResult) else NodeResult.model_validate(raw)
        if result.needs_clarification:
            return result  # the inner node already asks for something; do not stack questions
        run_id = self._run_id()
        if state.clarification_answer is not None:
            asked = self._find(run_id, KIND_ASKED)
            if asked is not None:
                questions = [ClarifyingQuestion.model_validate(q) for q in asked["questions"]]
                answers = parse_answer(state.clarification_answer, questions, self._layer)
                self._resolve(run_id, state, questions, answers, KIND_RESOLVED)
            return result
        detection = self._detector.detect(state.objective)
        tokens = result.tokens_used + detection.tokens_used
        questions = detection.questions
        if not questions:
            self._emit(run_id, KIND_SKIPPED, {})
            return result.model_copy(update={"tokens_used": tokens})
        if not self.interactive:
            answers = parse_answer("", questions, self._layer)  # empty reply = all defaults
            self._resolve(run_id, state, questions, answers, KIND_ASSUMED)
            return result.model_copy(update={"tokens_used": tokens})
        # Re-use the stored questions if this node is re-executed (LLM output is not stable).
        stored = self._emit(run_id, KIND_ASKED, {"questions": [q.model_dump() for q in questions]})
        questions = [ClarifyingQuestion.model_validate(q) for q in stored["questions"]]
        return result.model_copy(
            update={
                "needs_clarification": True,
                "clarification_question": render_questions(questions),
                "tokens_used": tokens,
            }
        )

    def _resolve(
        self,
        run_id: str,
        state: GraphState,
        questions: list[ClarifyingQuestion],
        answers: list[ResolvedAnswer],
        kind: str,
    ) -> ClarifiedObjective:
        clarified = build_clarified(state.objective, questions, answers, self._layer)
        self._emit(
            run_id, kind, {"clarified": clarified.model_dump(), "interactive": self.interactive}
        )
        return clarified

    # --- event store ---
    @staticmethod
    def _run_id() -> str:
        return run_id_from_config(get_config())

    def _emit(self, run_id: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        rec = self._sink.emit(
            run_id,
            EventType.CHECKPOINT,
            node="clarify",
            payload={"kind": kind, **body},
            idempotency_key=f"clarify:{kind}",
        )
        return rec.payload

    def _find(self, run_id: str, kind: str) -> dict[str, Any] | None:
        for e in self._sink.list_events(run_id):
            if e.payload.get("kind") == kind:
                return e.payload
        return None


def load_clarified_objective(sink: EventSink, run_id: str) -> ClarifiedObjective | None:
    """The run's resolved clarification (answered or assumed), or None if there was none.

    Questions answered (or assumed) during Execute are part of it: the latest Execute record
    holds Understand's clarification plus every Execute answer."""
    execute = load_execute_clarified(sink, run_id)
    if execute is not None:
        return execute
    for e in sink.list_events(run_id):
        if e.payload.get("kind") in _RESOLVED_KINDS:
            return ClarifiedObjective.model_validate(e.payload["clarified"])
    return None


def load_execute_clarified(
    sink: EventSink, run_id: str, *, answered_only: bool = False
) -> ClarifiedObjective | None:
    """The clarified objective as of the latest Execute question, None if none was asked.
    `answered_only` ignores questions nobody could answer (recorded as assumptions)."""
    found: ClarifiedObjective | None = None
    for e in sink.list_events(run_id):
        if e.payload.get("kind") == KIND_EXECUTE and not (
            answered_only and e.payload.get("assumed")
        ):
            found = ClarifiedObjective.model_validate(e.payload["clarified"])
    return found


def _emit_execute(sink: EventSink, run_id: str, kind: str, key: str, body: dict[str, Any]) -> None:
    sink.emit(
        run_id,
        EventType.CHECKPOINT,
        node="clarify",
        payload={"kind": kind, **body},
        idempotency_key=f"clarify:execute:{key}",
    )


def record_execute_question(sink: EventSink, run_id: str, round_: int, question: str) -> None:
    """The orchestrator asked `question` during Execute and the graph is about to pause."""
    _emit_execute(
        sink, run_id, KIND_EXECUTE_ASKED, f"asked:{round_}", {"round": round_, "question": question}
    )


def pending_execute_question(sink: EventSink, run_id: str) -> tuple[int, str] | None:
    """`(round, question)` of an Execute question that has no answer record yet."""
    asked: dict[int, str] = {}
    answered: set[int] = set()
    for e in sink.list_events(run_id):
        kind = e.payload.get("kind")
        if kind == KIND_EXECUTE_ASKED:
            asked[int(e.payload["round"])] = str(e.payload["question"])
        elif kind == KIND_EXECUTE:
            answered.add(int(e.payload["round"]))
    open_rounds = sorted(set(asked) - answered)
    return (open_rounds[-1], asked[open_rounds[-1]]) if open_rounds else None


def _with_clarifications(
    base: ClarifiedObjective,
    lines: list[str],
    assumptions: list[str],
    answers: list[ResolvedAnswer],
) -> ClarifiedObjective:
    text = base.objective
    if lines:
        text += ("\n" if "Clarifications:\n" in text else "\n\nClarifications:\n") + "\n".join(
            f"- {line}" for line in lines
        )
    return base.model_copy(
        update={
            "objective": text,
            "answers": [*base.answers, *answers],
            "assumptions": [*base.assumptions, *assumptions],
        }
    )


def record_execute_answer(
    sink: EventSink, run_id: str, round_: int, question: str, answer: str, objective: str
) -> ClarifiedObjective:
    """The user answered the Execute question of `round_`: add it to the `Clarifications`
    section of the objective. Idempotent per round (a resumed node records it once)."""
    base = load_clarified_objective(sink, run_id) or ClarifiedObjective(
        original_objective=objective, objective=objective
    )
    summary = f"{question.strip()} -> {answer.strip()}"[:MAX_TEXT]
    resolved = ResolvedAnswer(
        question_id=f"x{round_}", term="execute", free_text=answer.strip(), summary=summary
    )
    clarified = _with_clarifications(base, [summary], [], [resolved])
    _emit_execute(
        sink,
        run_id,
        KIND_EXECUTE,
        f"answer:{round_}",
        {"round": round_, "clarified": clarified.model_dump(), "assumed": False},
    )
    return clarified


def record_execute_assumption(
    sink: EventSink, run_id: str, round_: int, question: str, objective: str
) -> ClarifiedObjective:
    """No one could answer the Execute question (non-interactive run): the orchestrator went on
    with the assumption it stated, which the report lists next to the other assumptions."""
    base = load_clarified_objective(sink, run_id) or ClarifiedObjective(
        original_objective=objective, objective=objective
    )
    note = f"Not answered (no one to ask), continued on the stated assumption: {question.strip()}"
    clarified = _with_clarifications(base, [], [note[:MAX_TEXT]], [])
    _emit_execute(
        sink,
        run_id,
        KIND_EXECUTE,
        f"assumed:{round_}",
        {"round": round_, "clarified": clarified.model_dump(), "assumed": True},
    )
    return clarified
