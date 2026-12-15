"""Real node implementations for the orchestrator graph.

Every node is a closure over one `PipelineParts` (the run's injected dependencies) and speaks
the orchestrator's contract: `GraphState -> NodeResult`. The plan tree and the result artifacts
live in the repository and the artifact store; state only gets ids and one-line findings.

  understand  record the objective, note ambiguous metric terms as assumptions (no pause here:
              a `clarify` node, when injected, owns asking the user)
  explore     record which tables the connector exposes
  plan        `Planner` through `make_plan_node` (first plan and replans)
  execute     every ready step: schema link -> Text-to-SQL prompt -> repair loop -> SafeExecutor
  verify      evidence check: did any step produce a stored result? (else replan)
  report      markdown from the plan tree + stored artifacts (findings, SQL, caveats)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from dataworker.connectors import Connector
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution import ExecutionError, ExecutionResult, SafeExecutor
from dataworker.orchestrator import (
    FindingRef,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Verdict,
    build_partial_report,
)
from dataworker.pipeline.events import (
    EVENT_ASSUMPTION,
    EVENT_FINAL_REPORT,
    EVENT_RUN_STARTED,
    EVENT_SCHEMA_EXPLORED,
    EVENT_VERIFIED,
    MAX_REPORT_IN_EVENT,
    PIPELINE_NODE,
    TOOL_RUN_SQL,
    emit,
)
from dataworker.pipeline.report import (
    build_markdown_report,
    build_sql_section,
    safe_evidence,
    summarize_result,
)
from dataworker.pipeline.schema import render_connector_schema
from dataworker.planning import (
    Planner,
    PlanRepository,
    PlanTree,
    ReplanDecision,
    ReplanTrigger,
    StepStatus,
    make_plan_node,
    next_ready_steps,
)
from dataworker.planning.models import MAX_CAVEAT, PlanStep
from dataworker.repair import RepairLoop, TaskContext, extract_sql
from dataworker.text2sql import (
    FewShotStore,
    SchemaLinker,
    SemanticLayer,
    build_messages,
    parse_response,
)

EXECUTE_NODE = "execute"
ASSIGNEE = "pipeline"
HEAD_IN_EVENT = 5
FEWSHOT_N = 3


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content)


def _tokens(response: BaseMessage, prompt_chars: int) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    return (prompt_chars + len(_text(response))) // 4 + 1


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class PipelineParts:
    """The run's dependencies, already constructed. Nothing here touches the network."""

    run_id: str
    connector: Connector
    executor: SafeExecutor
    repo: PlanRepository
    sink: EventSink
    planner: Planner
    plan_model: BaseChatModel
    sql_model: BaseChatModel
    linker: SchemaLinker | None = None
    semantic: SemanticLayer | None = None
    fewshot: FewShotStore | None = None
    repair_attempts: int = 3
    _full_schema: str | None = field(default=None, repr=False)

    @property
    def store(self):
        return self.executor.store

    def full_schema(self) -> str:
        if self._full_schema is None:
            self._full_schema = render_connector_schema(self.connector)
        return self._full_schema

    def schema_for(self, text: str) -> str:
        if self.linker is not None:
            rendered = self.linker.link(text).render()
            if rendered.strip():
                return rendered
        return self.full_schema()


class TracedExecutor:
    """`SqlExecutor` for the repair loop that records every attempt as tool_call/tool_result."""

    def __init__(self, inner: SafeExecutor, parts: PipelineParts, step_id: str) -> None:
        self._inner = inner
        self._p = parts
        self._step_id = step_id
        self.attempt = 0

    def execute(self, sql: str) -> ExecutionResult:
        self.attempt += 1
        base: dict[str, Any] = {"tool": TOOL_RUN_SQL, "step_id": self._step_id}
        base["attempt"] = self.attempt
        emit(
            self._p.sink,
            self._p.run_id,
            EventType.TOOL_CALL,
            EXECUTE_NODE,
            {**base, "sql": sql},
        )
        t0 = time.perf_counter()
        try:
            result = self._inner.execute(sql)
        except ExecutionError as exc:
            emit(
                self._p.sink,
                self._p.run_id,
                EventType.TOOL_RESULT,
                EXECUTE_NODE,
                {
                    **base,
                    "status": "error",
                    "error_code": exc.info.code.value,
                    "message": _clip(exc.info.message, 300),
                },
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
            raise
        emit(
            self._p.sink,
            self._p.run_id,
            EventType.TOOL_RESULT,
            EXECUTE_NODE,
            {
                **base,
                "status": "ok",
                "rows": result.summary.row_count,
                "truncated": result.summary.truncated,
                "columns": result.columns,
                "head": result.head[:HEAD_IN_EVENT],
                "artifact_id": result.artifact_id,
            },
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
        return result


@dataclass
class StepOutcome:
    ok: bool
    tokens: int = 0
    finding: FindingRef | None = None
    error: str | None = None


class PipelineNodes:
    def __init__(self, parts: PipelineParts) -> None:
        self.p = parts

    # -- understand / explore ------------------------------------------------------------
    def assumptions(self, objective: str) -> list[str]:
        if self.p.semantic is None:
            return []
        return [
            f"'{a.term}' is ambiguous (candidates: {', '.join(c.name for c in a.candidates)}); "
            "no clarification was requested, so the definition used is the one in the SQL above."
            for a in self.p.semantic.ambiguity(objective)
        ]

    def understand(self, state: GraphState, /) -> NodeResult:
        p = self.p
        emit(
            p.sink,
            p.run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {"kind": EVENT_RUN_STARTED, "objective": state.objective},
            key=f"{PIPELINE_NODE}:{EVENT_RUN_STARTED}",
        )
        notes = self.assumptions(state.objective)
        if notes:
            emit(
                p.sink,
                p.run_id,
                EventType.TOOL_RESULT,
                "understand",
                {"kind": EVENT_ASSUMPTION, "notes": notes},
                key=f"understand:{EVENT_ASSUMPTION}",
            )
        return NodeResult()

    def explore(self, state: GraphState, /) -> NodeResult:
        p = self.p
        emit(
            p.sink,
            p.run_id,
            EventType.TOOL_RESULT,
            "explore",
            {"kind": EVENT_SCHEMA_EXPLORED, "tables": p.connector.list_tables()},
            key=f"explore:{EVENT_SCHEMA_EXPLORED}",
        )
        return NodeResult()

    # -- plan ----------------------------------------------------------------------------
    def metrics_text(self, state: GraphState) -> str:
        if self.p.semantic is None:
            return ""
        return "\n".join(m.render() for m in self.p.semantic.resolve_metrics(state.objective))

    def schema_text(self, state: GraphState) -> str:
        return self.p.schema_for(state.objective)

    def replan_decision(self, state: GraphState) -> ReplanDecision | None:
        tree = self.p.repo.get_current(self.p.run_id)
        failed = [s for s in tree.steps if s.status is StepStatus.FAILED] if tree else []
        if not failed:
            return None
        why = "; ".join(f"{s.id}: {s.caveat or 'failed'}" for s in failed[:3])
        return ReplanDecision(
            trigger=ReplanTrigger.STEP_FAILED,
            reason=_clip(f"steps failed after repair ({why})", 300),
            affected_step_ids=[s.id for s in failed][:30],
        )

    def plan_node(self):
        p = self.p
        return make_plan_node(
            p.planner,
            p.repo,
            run_id=p.run_id,
            metrics_text=self.metrics_text,
            schema_slice=self.schema_text,
            replan_provider=self.replan_decision,
            sink=p.sink,
        )

    # -- execute -------------------------------------------------------------------------
    def execute(self, state: GraphState, /) -> NodeResult:
        p = self.p
        tree = p.repo.get_current(p.run_id)
        if tree is None:
            return NodeResult(errors=["execute: there is no plan"])
        tree = self._recover_interrupted(tree)
        findings: list[FindingRef] = []
        done_ids: list[str] = []
        errors: list[str] = []
        tokens = 0
        attempted: set[str] = set()
        while True:
            ready = [s for s in next_ready_steps(tree) if s.id not in attempted]
            if not ready:
                break
            step = ready[0]
            attempted.add(step.id)
            out = self._run_step(step, state.objective)
            tokens += out.tokens
            if out.ok and out.finding is not None:
                findings.append(out.finding)
                done_ids.append(step.id)
            elif out.error:
                errors.append(f"step {step.id}: {out.error}")
            tree = p.repo.get_current(p.run_id) or tree
        return NodeResult(
            findings=findings, done_step_ids=done_ids, errors=errors[:10], tokens_used=tokens
        )

    def _recover_interrupted(self, tree: PlanTree) -> PlanTree:
        """A step left `running` by a crashed process would never be offered again."""
        p = self.p
        stuck = [s for s in tree.steps if s.status is StepStatus.RUNNING]
        for s in stuck:
            p.repo.update_step(
                p.run_id, s.id, StepStatus.FAILED, caveat="interrupted before it finished"
            )
            p.repo.update_step(p.run_id, s.id, StepStatus.PENDING)
        return p.repo.get_current(p.run_id) or tree if stuck else tree

    def _run_step(self, step: PlanStep, objective: str) -> StepOutcome:
        p = self.p
        p.repo.update_step(p.run_id, step.id, StepStatus.RUNNING, assigned_to=ASSIGNEE)
        gen_tokens = 0
        try:
            schema = p.schema_for(step.description)
            metrics = (
                p.semantic.resolve_metrics(f"{step.description} {objective}") if p.semantic else []
            )
            examples = p.fewshot.select(step.description, FEWSHOT_N) if p.fewshot else []
            question = f"{step.description}\n(Overall objective: {objective})"

            def generate() -> str:
                nonlocal gen_tokens
                messages = build_messages(question, schema, metrics=metrics, examples=examples)
                response = p.sql_model.invoke(messages)
                gen_tokens += _tokens(response, sum(len(m["content"]) for m in messages))
                text = _text(response)
                sql, _rationale = parse_response(text)
                return sql or extract_sql(text) or ""

            loop = RepairLoop(
                generate,
                TracedExecutor(p.executor, p, step.id),
                max_attempts=p.repair_attempts,
                model=p.sql_model,
                event_sink=p.sink,
            )
            outcome = loop.run(TaskContext(question=step.description), schema, run_id=p.run_id)
        except Exception as exc:  # a broken step must not take the whole run down
            reason = f"{type(exc).__name__}: {exc}"
            p.repo.update_step(
                p.run_id,
                step.id,
                StepStatus.FAILED,
                caveat=_clip(reason, MAX_CAVEAT),
            )
            return StepOutcome(False, gen_tokens, error=_clip(reason, 200))

        tokens = gen_tokens + outcome.tokens_used
        if outcome.status != "ok" or outcome.result is None:
            p.repo.update_step(
                p.run_id, step.id, StepStatus.FAILED, caveat=_clip(outcome.reason, MAX_CAVEAT)
            )
            return StepOutcome(False, tokens, error=_clip(outcome.reason, 200))

        result = outcome.result
        warning = _clip("; ".join(outcome.warnings), MAX_CAVEAT) if outcome.warnings else None
        p.repo.update_step(
            p.run_id,
            step.id,
            StepStatus.DONE,
            result_summary_id=result.artifact_id,
            artifact_ids=[result.artifact_id],
            caveat=warning,
        )
        summary = summarize_result(result.columns, result.head, result.summary.row_count)
        claim = _clip(f"{step.description}: {summary}", 300)
        return StepOutcome(True, tokens, FindingRef(id=result.artifact_id, claim=claim))

    # -- verify --------------------------------------------------------------------------
    def verify(self, state: GraphState, /) -> NodeResult:
        """Simple evidence check: at least one step must have a stored, readable result.

        Partial coverage passes (the report lists what is missing). With nothing to report the
        run goes back to Plan, bounded by the orchestrator's retry budget.
        """
        p = self.p
        tree = p.repo.get_current(p.run_id)
        evidence, missing = safe_evidence(tree, p.store)
        counts = {s: 0 for s in StepStatus}
        for step in tree.steps if tree else []:
            counts[step.status] += 1
        verdict = Verdict.PASS if evidence else Verdict.REPLAN
        emit(
            p.sink,
            p.run_id,
            EventType.TOOL_RESULT,
            "verify",
            {
                "kind": EVENT_VERIFIED,
                "verdict": verdict.value,
                "steps": {k.value: v for k, v in counts.items() if v},
                "empty_results": [e.step.id for e in evidence if e.empty],
                "unreadable": missing,
            },
        )
        if verdict is Verdict.REPLAN:
            return NodeResult(verdict=verdict, errors=["verify: no step produced a stored result"])
        return NodeResult(verdict=verdict)

    # -- report --------------------------------------------------------------------------
    def _publish(self, kind: str, markdown: str) -> None:
        p = self.p
        clipped = len(markdown) > MAX_REPORT_IN_EVENT
        emit(
            p.sink,
            p.run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {
                "kind": EVENT_FINAL_REPORT,
                "report_kind": kind,
                "markdown": markdown[:MAX_REPORT_IN_EVENT],
                "markdown_truncated": clipped,
            },
            key=f"{PIPELINE_NODE}:{EVENT_FINAL_REPORT}",
        )

    def report(self, state: GraphState, /) -> NodeResult:
        p = self.p
        tree = p.repo.get_current(p.run_id)
        evidence, missing = safe_evidence(tree, p.store)
        footer: Sequence[str] = [
            f"plan revision {tree.rev}" if tree else "no plan",
            f"tokens: {state.budget.tokens}, orchestrator steps: {state.budget.steps}",
        ]
        text = build_markdown_report(
            state.objective,
            tree,
            evidence,
            missing=missing,
            assumptions=self.assumptions(state.objective),
            footer=footer,
        )
        self._publish("full", text)
        return NodeResult(report=text)

    def partial(self, state: GraphState, /) -> NodeResult:
        p = self.p
        tree = p.repo.get_current(p.run_id)
        evidence, _ = safe_evidence(tree, p.store)
        text = "\n".join(
            [build_partial_report(state, state.budget_exhausted), "", *build_sql_section(evidence)]
        )
        self._publish("partial", text)
        return NodeResult(report=text)


def make_nodes(
    parts: PipelineParts,
    *,
    understand: Any = None,
    clarify: Any = None,
) -> OrchestratorNodes:
    n = PipelineNodes(parts)
    return OrchestratorNodes(
        understand=understand or n.understand,
        clarify=clarify or OrchestratorNodes().clarify,
        explore=n.explore,
        plan=n.plan_node(),
        execute=n.execute,
        verify=n.verify,
        report=n.report,
        partial=n.partial,
    )


__all__ = [
    "PipelineNodes",
    "PipelineParts",
    "TracedExecutor",
    "make_nodes",
]
