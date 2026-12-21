"""Real node implementations for the orchestrator graph.

Every node is a closure over one `PipelineParts` (the run's injected dependencies) and speaks
the orchestrator's contract: `GraphState -> NodeResult`. The plan tree and the result artifacts
live in the repository and the artifact store; state only gets ids and one-line findings.

  understand  record the objective, note ambiguous metric terms as assumptions (no pause here:
              a `clarify` node, when injected, owns asking the user)
  explore     record which tables the connector exposes
  plan        `Planner` through `make_plan_node` (first plan and replans)
  execute     every ready step: schema link -> Text-to-SQL prompt -> repair loop -> SafeExecutor
  verify      `make_verify_node` (L1 deterministic checks, optional L2 critic) over the findings
              each executed step recorded; a rejected step is re-run or the plan is revised
  report      markdown from the plan tree + stored artifacts (findings with key results, SQL,
              caveats), then an L3 audit of the figures it quotes
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from dataworker.agents import AgentRunRepository
from dataworker.clarify import ClarifiedObjective, load_clarified_objective
from dataworker.connectors import Connector
from dataworker.context import ContextBudgets, LedgerEntry, build_orchestrator_context
from dataworker.context.budgets import DEFAULT_BUDGETS
from dataworker.context.events import emit_context_built
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution import ExecutionError, ExecutionResult, SafeExecutor
from dataworker.investigator.ledger import (
    Finding,
    FindingsLedger,
    InMemoryFindingsLedger,
    superseded_findings,
)
from dataworker.memory import MemoryManager
from dataworker.orchestrator import (
    FindingRef,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Verdict,
    build_partial_report,
)
from dataworker.orchestrator.report import cost_line, stop_headline
from dataworker.orchestrator.state import MAX_CLAIM
from dataworker.pipeline.events import (
    EVENT_ASSUMPTION,
    EVENT_FINAL_REPORT,
    EVENT_FINDING_DEDUPLICATED,
    EVENT_RUN_STARTED,
    EVENT_SCHEMA_EXPLORED,
    EVENT_VERIFICATION_SKIPPED,
    EVENT_VERIFIED,
    MAX_REPORT_IN_EVENT,
    PIPELINE_NODE,
    TOOL_RUN_SQL,
    emit,
)
from dataworker.pipeline.memory import add_memory_to_messages, memory_block_for
from dataworker.pipeline.report import (
    SqlCall,
    audit_claims,
    build_markdown_report,
    build_sql_section,
    llm_latency_lines,
    load_sql_calls,
    refuted_lines,
    safe_evidence,
    summarize_result,
)
from dataworker.pipeline.retry_feedback import RetryFeedback
from dataworker.pipeline.schema import render_connector_schema, render_table_list
from dataworker.pipeline.synthesis import AnswerSection, build_answer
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
from dataworker.planning.critique import PlanCritiquer, is_cancellation
from dataworker.planning.models import MAX_CAVEAT, PlanStep, render_for_prompt
from dataworker.planning.prompts import MAX_PREVIOUS_PLAN_CHARS
from dataworker.planning.replan import check_finding_rejected, dependents_of
from dataworker.repair import RepairLoop, TaskContext, extract_sql
from dataworker.synthesis import Synthesizer
from dataworker.text2sql import (
    FewShotStore,
    SchemaLinker,
    SemanticLayer,
    build_messages,
    parse_response,
)
from dataworker.text2sql.semantic import MetricDef
from dataworker.tools import RunContext
from dataworker.verification import (
    CheckConfig,
    FindingEvidence,
    FindingVerification,
    LlmCritic,
    Severity,
    load_artifacts,
)
from dataworker.verification.agent import (
    VerificationBrief,
    VerifiedFinding,
    VerifierAgent,
    make_verifier_node,
)

EXECUTE_NODE = "execute"
ASSIGNEE = "pipeline"
ORCHESTRATOR_RULES = (
    "You are the orchestrator of a data-analysis run. You coordinate the plan and see only the "
    "objective, the plan tree and the findings ledger: never raw tool results, schema or "
    "another agent's brief."
)
HEAD_IN_EVENT = 5
FEWSHOT_N = 3
MAX_FINDING_DESCRIPTION = 90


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


FAILED_STEP_DESC = 50  # characters of a failed step's description in the partial headline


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
    ledger: FindingsLedger = field(default_factory=InMemoryFindingsLedger)
    critic: LlmCritic | None = None  # L2 verification; None = deterministic checks only
    check_config: CheckConfig | None = None
    clarification: bool = False  # a ClarificationFlow owns the questions and the assumptions
    memory: MemoryManager | None = None  # workspace memory in the prompts; None = off
    memory_workspace_id: str | None = None
    memory_budget_tokens: int = 500
    # verification levels: step = L1 checks, finding = L2 critic + verifier agent, report = L3
    verify_step: bool = True
    verify_finding: bool = True
    verify_report: bool = True
    verifier: VerifierAgent | None = None  # isolated verifier agent (PIPELINE_VERIFIER_AGENT)
    verifier_ctx: RunContext | None = None  # the verifier's tool budget (needed with `verifier`)
    verifier_brief: VerificationBrief | None = None
    agents: AgentRunRepository | None = None  # the verifier's agent_run rows
    # Where the replan reason comes from before the local checks: `FanOut.replan_decision`
    # (hypothesis_refuted, schema_assumption_invalid, step_failed after repair). Set by build.
    replan_source: Callable[[GraphState], ReplanDecision | None] | None = None
    plan_critiquer: PlanCritiquer | None = None  # PIPELINE_PLAN_CRITIQUE; None = off
    synthesizer: Synthesizer | None = None  # PIPELINE_SYNTHESIS: the `## Answer` section
    cancel_check: Callable[[str], bool] | None = None  # a cancelled run is not synthesized
    context_budgets: ContextBudgets = DEFAULT_BUDGETS
    # why verification rejected earlier results: read by the brief builder, written by verify
    retry_feedback: RetryFeedback = field(default_factory=RetryFeedback)
    _full_schema: str | None = field(default=None, repr=False)
    _table_list: str | None = field(default=None, repr=False)

    @property
    def store(self):
        return self.executor.store

    def full_schema(self) -> str:
        if self._full_schema is None:
            self._full_schema = render_connector_schema(self.connector)
        return self._full_schema

    def table_list(self) -> str:
        if self._table_list is None:
            self._table_list = render_table_list(self.connector)
        return self._table_list

    def schema_for(self, text: str, objective: str | None = None) -> str:
        """Schema text for a step (`text`) answering `objective`: linked on both, so a step
        worded narrowly by the planner still sees the tables the whole question needs."""
        if self.linker is not None:
            rendered = self.linker.link_for_prompt(text, objective or "").render()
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
        self._clarified: ClarifiedObjective | None = None
        # step id -> why verification rejected its last result (fed to the next attempt)
        self._feedback: dict[str, list[str]] = {}
        self._verifications: list[FindingVerification] = []
        self._verified: list[VerifiedFinding] = []  # verifier-agent results of this round
        self._verifier_outcomes: dict[str, str] = {}  # finding id -> confirmed | inconclusive | ...
        self._rejected_ids: set[str] = set()  # findings verification rejected, over all rounds
        self._rejected_now: dict[str, str] = {}  # step id -> reason, for this verify round
        # finding id -> why the critic alone rejected it (L1 passed): unverified, not wrong
        self._critic_only: dict[str, str] = {}
        finding_level = parts.verify_finding
        self._verify_node = make_verifier_node(
            run_id=parts.run_id,
            ledger=parts.ledger,
            store=parts.store,
            verifier=parts.verifier if finding_level and parts.verifier_ctx else None,
            run_ctx=parts.verifier_ctx,
            critic=parts.critic if finding_level else None,
            sink=parts.sink,
            config=parts.check_config,
            on_result=self._verifications.append,
            on_verified=self._verified.append,
            brief=parts.verifier_brief,
            agents=parts.agents,
            l1=parts.verify_step,
            memory=parts.memory,
            memory_workspace_id=parts.memory_workspace_id,
            scope=self._scope_of,
            schema_text=lambda: parts.table_list(),
        )

    def _scope_of(self, finding: Finding) -> str | None:
        """What the step behind a finding was meant to answer: its hypothesis and description.
        The critic judges the claim against this, not against the whole objective."""
        p = self.p
        tree = p.repo.get_current(p.run_id)
        if tree is None:
            return None
        step = next((s for s in tree.steps if s.id == finding.step_id), None)
        if step is None:
            by_artifact = {a: s for s in tree.steps for a in s.artifact_ids}
            step = self._step_of_finding(finding.id, by_artifact) or by_artifact.get(finding.id)
        if step is None:
            return None
        hyp = next((h for h in tree.hypotheses if h.id == step.hypothesis_id), None)
        parts = [f"step {step.id}: {step.description}"]
        if step.expected_evidence:
            parts.append(f"expected evidence: {step.expected_evidence}")
        if hyp is not None:
            parts.append(f"hypothesis under test: {hyp.statement}")
        return _clip("; ".join(parts), 600)

    # -- clarification result ------------------------------------------------------------
    def clarified(self) -> ClarifiedObjective | None:
        """The run's resolved clarification (answered or assumed); None if none was needed."""
        if self.p.clarification:  # re-read: an answer given during Execute adds to it
            self._clarified = load_clarified_objective(self.p.sink, self.p.run_id)
        return self._clarified

    def objective_text(self, state: GraphState) -> str:
        """What the planner and the SQL prompts get: the objective with its Clarifications."""
        c = self.clarified()
        return c.objective if c is not None else state.objective

    def metric_defs(self, text: str) -> list[MetricDef]:
        """Definitions named in `text`, plus those the clarification pinned."""
        layer = self.p.semantic
        if layer is None:
            return []
        found = {m.name: m for m in layer.resolve_metrics(text)}
        c = self.clarified()
        for name in c.metrics if c is not None else ():
            if name in layer.metrics:
                found.setdefault(name, layer.get(name))
        return list(found.values())

    # -- understand / explore ------------------------------------------------------------
    def assumptions(self, objective: str) -> list[str]:
        c = self.clarified()
        if c is not None:
            kept = [f"Clarified with the user: {a.summary}." for a in c.answers if not a.assumed]
            return [*c.assumptions, *kept]
        if self.p.semantic is None or self.p.clarification:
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
        return "\n".join(m.render() for m in self.metric_defs(state.objective))

    def schema_text(self, state: GraphState) -> str:
        return self.p.schema_for(state.objective)

    def replan_decision(self, state: GraphState) -> ReplanDecision | None:
        if self.p.replan_source is not None:
            decision = self.p.replan_source(state)  # the fan-out's trigger, reason and steps
            if decision is not None:
                return decision
        if self._rejected_now:
            why = "; ".join(f"{sid}: {r}" for sid, r in list(self._rejected_now.items())[:3])
            tree = self.p.repo.get_current(self.p.run_id)
            affected = list(self._rejected_now)
            if tree is not None:  # steps waiting for a rejected parent go back with it
                affected = dependents_of(tree, affected)
            return check_finding_rejected(
                Verdict.REPLAN, affected, f"verification rejected ({why})"
            )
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

    def _orchestrator_context(self, state: GraphState) -> None:
        """The orchestrator's own view when it routes to plan / replan: objective, plan tree and
        findings ledger only (`build_orchestrator_context`), under the context budgets. It makes
        no model call (routing is deterministic), so this is the budget accounting and the
        `context_built` event of that view."""
        p = self.p
        with contextlib.suppress(Exception):  # telemetry never breaks planning
            tree = p.repo.get_current(p.run_id)
            entries = []
            for ref in state.findings:
                found = p.ledger.get(p.run_id, ref.id)
                entries.append(
                    LedgerEntry.from_finding(found)
                    if found is not None
                    else LedgerEntry(claim=ref.claim, id=ref.id)
                )
            built = build_orchestrator_context(
                system_rules=ORCHESTRATOR_RULES,
                objective=state.objective,
                plan_outline=render_for_prompt(tree, MAX_PREVIOUS_PLAN_CHARS) if tree else "",
                findings=entries,
                metrics=self.metrics_text(state),
                budgets=p.context_budgets,
            )
            emit_context_built(p.sink, p.run_id, built, node="plan", agent="orchestrator")

    def plan_node(self):
        p = self.p
        inner = make_plan_node(
            p.planner,
            p.repo,
            run_id=p.run_id,
            metrics_text=self.metrics_text,
            schema_slice=self.schema_text,
            replan_provider=self.replan_decision,
            sink=p.sink,
        )

        def plan(state: GraphState, /) -> NodeResult:
            # The planner sees the clarified objective. (model_copy: the text may be longer than
            # the state's own cap; the planner clips it to its prompt budget.)
            planned = state.model_copy(update={"objective": self.objective_text(state)})
            self._orchestrator_context(planned)
            first = p.plan_critiquer is not None and p.repo.get_current(p.run_id) is None
            result = inner(planned)
            return self._critique_plan(planned, result) if first else result

        return plan

    def _critique_plan(self, state: GraphState, result: NodeResult) -> NodeResult:
        """Between Plan and Execute: critique the first plan, revise it at most `rounds` times.
        Never blocks the run; the extra model tokens are added to the node's."""
        p = self.p
        tree = p.repo.get_current(p.run_id)
        if p.plan_critiquer is None or tree is None:
            return result
        tokens = 0
        try:
            schema = self.schema_text(state)
            out = p.plan_critiquer.run(
                tree,
                state.objective,
                schema_summary=p.table_list(),  # every table; the full DDL is cut at the cap
                metrics_text=self.metrics_text(state),
                schema_slice=schema,
            )
            tokens = out.tokens
        except Exception as exc:
            if is_cancellation(exc):
                raise
        current = p.repo.get_current(p.run_id) or tree
        return result.model_copy(
            update={
                "plan_step_ids": current.step_ids,
                "tokens_used": result.tokens_used + tokens,
            }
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
            out = self._run_step(step, state.objective, self.objective_text(state))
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

    def _run_step(self, step: PlanStep, objective: str, full_objective: str) -> StepOutcome:
        p = self.p
        p.repo.update_step(p.run_id, step.id, StepStatus.RUNNING, assigned_to=ASSIGNEE)
        gen_tokens = 0
        try:
            schema = p.schema_for(step.description, full_objective)
            metrics = self.metric_defs(f"{step.description} {objective}")
            examples = p.fewshot.select(step.description, FEWSHOT_N) if p.fewshot else []
            question = f"{step.description}\n(Overall objective: {full_objective})"
            if self._feedback.get(step.id):
                question += (
                    "\nThe previous query for this step was rejected by verification: "
                    + "; ".join(self._feedback[step.id])
                    + ". Write the query so that this problem does not occur."
                )

            memory_block = memory_block_for(
                p.memory,
                p.memory_workspace_id,
                f"{step.description} {objective}",
                p.memory_budget_tokens,
                run_id=p.run_id,
            )

            def generate() -> str:
                nonlocal gen_tokens
                messages = add_memory_to_messages(
                    build_messages(question, schema, metrics=metrics, examples=examples),
                    memory_block,
                )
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
        claim = self._claim(step, result)
        p.ledger.add(
            Finding(
                id=result.artifact_id,
                run_id=p.run_id,
                claim=claim,
                evidence_artifact_ids=[result.artifact_id],
                caveat=_clip(warning, 300) if warning else None,
                confidence="medium",
                agent=ASSIGNEE,
                phase=EXECUTE_NODE,
            )
        )
        return StepOutcome(True, tokens, FindingRef(id=result.artifact_id, claim=claim))

    @staticmethod
    def _claim(step: PlanStep, result: ExecutionResult) -> str:
        """Step description plus a compact summary of the result that carries its key values
        (column names and up to 5 formatted rows), so findings quote real figures."""
        desc = _clip(step.description, MAX_FINDING_DESCRIPTION)
        summary = summarize_result(
            result.columns,
            result.head,
            result.summary.row_count,
            max_chars=MAX_CLAIM - len(desc) - 2,
        )
        return f"{desc}: {summary}"

    # -- verify --------------------------------------------------------------------------
    def verify(self, state: GraphState, /) -> NodeResult:
        """L1 deterministic checks (and the optional L2 critic) over each new finding.

        The verdict maps as in `make_verify_node`. On top of it the pipeline makes the retry real:
        a rejected step is put back to `pending` with the reason, so the next Execute re-runs it
        (RETRY_EXECUTE), or marked `rejected` for the planner to work around (REPLAN). With
        nothing to re-run (no findings at all, every step failed) the run replans instead.
        """
        p = self.p
        self._verifications.clear()
        self._verified.clear()
        self._rejected_now = {}
        self._note_skipped_levels(state.budget.steps)
        result = self._verify_node(state)
        verdict = result.verdict or Verdict.PASS
        tree = p.repo.get_current(p.run_id)
        by_artifact = {a: s for s in (tree.steps if tree else []) for a in s.artifact_ids}

        reasons: dict[str, str] = {}
        rejected_by: dict[str, list[str]] = {}  # step id -> the findings rejected for it
        self._rejected_ids.update(
            v.finding_id for v in self._verifications if v.severity is Severity.FAIL
        )
        self._rejected_ids.update(vf.finding_id for vf in self._verified if vf.contradicted)
        self._verifier_outcomes.update(
            {vf.finding_id: vf.verifier.verdict for vf in self._verified if vf.verifier}
        )
        for v in self._verifications:
            step = by_artifact.get(v.finding_id) or self._step_of_finding(v.finding_id, by_artifact)
            if step is None:
                continue
            msgs = [f"{r.name}: {r.message}" for r in v.l1.failures]
            if v.refuted and v.critic is not None:
                msgs.append("critic: " + "; ".join(v.critic.verdict.reasons))
            if v.severity is Severity.FAIL:
                reasons[step.id] = _clip("; ".join(msgs) or "rejected", 240)
                rejected_by.setdefault(step.id, []).append(v.finding_id)
                if v.critic is not None and v.refuted and not v.l1.failures:
                    self._critic_only[v.finding_id] = _clip(
                        "; ".join(v.critic.verdict.reasons), 240
                    )
            else:
                notes = [f"{r.name}: {r.message}" for r in v.l1.warnings]
                if v.critic is not None:  # the critic's caveats travel with the step (report)
                    notes += [f"critic: {c}" for c in v.critic.verdict.caveats]
                if notes:
                    self._note_warnings(step, notes)
        for vf in self._verified:  # the verifier agent contradicted the claim: reject the step
            step = by_artifact.get(vf.finding_id) or self._step_of_finding(
                vf.finding_id, by_artifact
            )
            if step is not None and vf.contradicted and vf.verifier is not None:
                reasons.setdefault(
                    step.id, _clip("verifier: " + "; ".join(vf.verifier.reasons[:2]), 240)
                )
                rejected_by.setdefault(step.id, []).append(vf.finding_id)
                self._critic_only.pop(vf.finding_id, None)  # a contradicted claim is no evidence
            elif (
                step is not None
                and vf.verifier is not None
                and vf.verifier.verdict == "inconclusive"
                and vf.severity is not Severity.FAIL
            ):  # unverified, not wrong: a caveat, never a retry of a step that has a finding
                why = "; ".join(vf.verifier.reasons[:1]) or vf.verifier.stop
                self._note_warnings(
                    step, [f"not independently re-derived ({vf.verifier.stop}): {why}"]
                )
            elif step is not None and vf.verifier is not None and vf.verifier.salvaged:
                self._note_warnings(step, [vf.verifier.reasons[0]])  # confirmed, with its caveat
        if reasons and any(vf.contradicted for vf in self._verified):
            verdict = Verdict.REPLAN  # a contradicted claim means the approach needs revising
        repeated = self._record_rejections(reasons, rejected_by, tree) if tree else set()
        if repeated and verdict is Verdict.RETRY_EXECUTE:
            verdict = Verdict.REPLAN  # re-running would only repeat the same failing query
            for sid in repeated:
                reasons[sid] = _clip(
                    f"the retry ran the identical rejected query ({reasons[sid]})", 240
                )

        if verdict is Verdict.RETRY_EXECUTE:
            for sid, why in reasons.items():
                self._feedback[sid] = [why]
                self._reject(sid, why, retry=True)
            tree = p.repo.get_current(p.run_id)
            if tree is None or not next_ready_steps(tree):
                verdict = Verdict.REPLAN  # nothing left to re-run: the approach needs revising
        elif verdict is Verdict.REPLAN:
            for sid, why in reasons.items():
                self._reject(sid, why, retry=False)
            self._rejected_now = dict(reasons)

        counts = {s: 0 for s in StepStatus}
        tree = p.repo.get_current(p.run_id)
        for step in tree.steps if tree else []:
            counts[step.status] += 1
        evidence, missing = safe_evidence(tree, p.store)
        emit(
            p.sink,
            p.run_id,
            EventType.TOOL_RESULT,
            "verify",
            {
                "kind": EVENT_VERIFIED,
                "verdict": verdict.value,
                "steps": {k.value: v for k, v in counts.items() if v},
                "rejected": reasons,
                "empty_results": [e.step.id for e in evidence if e.empty],
                "unreadable": missing,
                "critic": p.critic is not None and p.verify_finding,
                "verifier": p.verifier is not None and p.verify_finding,
                "skipped_levels": self._skipped_levels(),
                **({"repeated_sql": sorted(repeated)} if repeated else {}),
            },
        )
        if verdict is not result.verdict:
            return result.model_copy(update={"verdict": verdict})
        return result

    def _record_rejections(
        self, reasons: Mapping[str, str], findings: Mapping[str, Sequence[str]], tree: PlanTree
    ) -> set[str]:
        """Remember why each step was rejected and which queries produced the rejected results, for
        the next brief. Returns the steps whose rejected result came from a query that was already
        rejected for them: the retry changed nothing."""
        p = self.p
        repeated: set[str] = set()
        for sid, why in reasons.items():
            sql: list[str] = []
            for fid in findings.get(sid, ()):
                found = p.ledger.get(p.run_id, fid)
                for aid in found.evidence_artifact_ids if found is not None else ():
                    with contextlib.suppress(Exception):
                        sql.append(p.store.read_provenance(aid).normalized_sql)
            desc = ""
            with contextlib.suppress(Exception):
                desc = tree.step(sid).description
            if p.retry_feedback.record(sid, desc, why, sql):
                repeated.add(sid)
        return repeated

    def _skipped_levels(self) -> list[str]:
        p = self.p
        return [
            name
            for name, on in (
                ("step", p.verify_step),
                ("finding", p.verify_finding),
                ("report", p.verify_report),
            )
            if not on
        ]

    def _note_skipped_levels(self, round_: int, *, report: bool = False) -> None:
        """Ablation: say in the event stream which verification level did not run."""
        p = self.p
        levels = ["report"] if report else [n for n in self._skipped_levels() if n != "report"]
        for level in levels:
            emit(
                p.sink,
                p.run_id,
                EventType.TOOL_RESULT,
                "verify" if not report else "report",
                {
                    "kind": EVENT_VERIFICATION_SKIPPED,
                    "level": level,
                    "reason": "disabled by config",
                },
                key=f"verify:skipped:{level}:{round_}",
            )

    def _step_of_finding(
        self, finding_id: str, by_artifact: Mapping[str, PlanStep]
    ) -> PlanStep | None:
        """The step a finding belongs to when its id is not an artifact id (an investigator's
        `record_finding`): the step that holds one of the finding's evidence artifacts."""
        finding = self.p.ledger.get(self.p.run_id, finding_id)
        if finding is None:
            return None
        return next(
            (by_artifact[a] for a in finding.evidence_artifact_ids if a in by_artifact), None
        )

    def _reject(self, step_id: str, why: str, *, retry: bool) -> None:
        p = self.p
        note = _clip(
            f"the first result was rejected by verification ({why}); the step was re-run"
            if retry
            else f"verification rejected the result: {why}",
            MAX_CAVEAT,
        )
        with contextlib.suppress(Exception):  # bookkeeping must not break the verdict
            p.repo.update_step(p.run_id, step_id, StepStatus.REJECTED, caveat=note)
            if retry:
                p.repo.update_step(p.run_id, step_id, StepStatus.PENDING)

    def _note_warnings(self, step: PlanStep, warnings: Sequence[str]) -> None:
        """Verification warnings travel with the step as a caveat (shown in the report)."""
        text = _clip("; ".join(warnings), MAX_CAVEAT)
        merged = f"{step.caveat}; {text}" if step.caveat else text
        with contextlib.suppress(Exception):
            self.p.repo.update_step(
                self.p.run_id, step.id, StepStatus.DONE, caveat=_clip(merged, MAX_CAVEAT)
            )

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

    def _audit(self, markdown: str, evidence: Sequence[Any]) -> tuple[list[str], str | None]:
        """L3: every figure in the findings must trace to a stored result. Returns caveats for
        the unsupported ones and a one-line coverage summary (None when nothing is quantified)."""
        p = self.p
        if not p.verify_report:
            self._note_skipped_levels(0, report=True)
            return [], None
        items: list[FindingEvidence] = []
        shown = {e.artifact_id for e in evidence}
        for finding in p.ledger.list(p.run_id):
            # single-agent findings carry one artifact (their own id); an investigator's finding
            # may cite several, so any finding whose evidence is in the report is audited
            if not shown.intersection(finding.evidence_artifact_ids):
                continue
            arts, _missing = load_artifacts(p.store, finding.evidence_artifact_ids)
            items.append(FindingEvidence(finding, arts))
        try:
            return audit_claims(markdown, items)
        except Exception:  # an audit failure must not lose the report
            return ["The report could not be audited against its evidence."], None

    def _llm_calls(self) -> list[tuple[str, int]]:
        with contextlib.suppress(Exception):
            return [
                (e.node or "llm", e.duration_ms)
                for e in self.p.sink.list_events(self.p.run_id)
                if e.event_type is EventType.LLM_CALL and e.duration_ms is not None
            ]
        return []

    def _answer(self, state: GraphState, tree: PlanTree | None, **kw: Any) -> AnswerSection | None:
        """The synthesized `## Answer` (once per run, after the final verify); None with the flag
        off or for a cancelled run."""
        p = self.p
        if p.synthesizer is None:
            return None
        if p.cancel_check is not None and p.cancel_check(p.run_id):
            return None
        return build_answer(
            p.synthesizer,
            state,
            ledger=p.ledger,
            store=p.store,
            tree=tree,
            sink=p.sink,
            run_id=p.run_id,
            rejected=self._rejected_ids,
            verifier_outcomes=self._verifier_outcomes,
            unverified=self._critic_only,
            **kw,
        )

    def report(self, state: GraphState, /) -> NodeResult:
        p = self.p
        tree = p.repo.get_current(p.run_id)
        evidence, missing = safe_evidence(tree, p.store)
        synthesis = self._answer(state, tree, partial=False)
        answer = synthesis.lines if synthesis is not None else ()
        tokens = synthesis.tokens if synthesis is not None else 0
        assumptions = self.assumptions(state.objective)
        footer: list[str] = [
            f"plan revision {tree.rev}" if tree else "no plan",
            f"tokens: {state.budget.tokens}, orchestrator steps: {state.budget.steps}",
            *([c] if (c := cost_line(state.budget)) else []),
            *llm_latency_lines(self._llm_calls()),
        ]
        text = build_markdown_report(
            state.objective,
            tree,
            evidence,
            missing=missing,
            assumptions=assumptions,
            footer=footer,
            answer=answer,
        )
        claim_caveats, coverage = self._audit(text, evidence)
        if claim_caveats or coverage:
            text = build_markdown_report(
                state.objective,
                tree,
                evidence,
                missing=missing,
                assumptions=assumptions,
                extra_caveats=claim_caveats,
                footer=[*footer, *([coverage] if coverage else [])],
                answer=answer,
            )
        self._publish("full", text)
        return NodeResult(report=text, tokens_used=tokens)

    def _deduplicate(self, state: GraphState) -> set[str]:
        """Ids of findings the report leaves out: one that restates a newer one (same claim, same
        evidence), or an older/rejected one of a plan step that a later non-rejected finding
        answers (a retry round). Each is logged as `finding_deduplicated` with its reason."""
        p = self.p
        with contextlib.suppress(Exception):
            ledger = [f for ref in state.findings if (f := p.ledger.get(p.run_id, ref.id))]
            dupes = superseded_findings(ledger, self._rejected_ids)
            for old, (kept, reason) in dupes.items():
                emit(
                    p.sink,
                    p.run_id,
                    EventType.TOOL_RESULT,
                    PIPELINE_NODE,
                    {
                        "kind": EVENT_FINDING_DEDUPLICATED,
                        "dropped": old,
                        "kept": kept,
                        "reason": reason,
                    },
                    key=f"{PIPELINE_NODE}:{EVENT_FINDING_DEDUPLICATED}:{old}",
                )
            return set(dupes)
        return set()

    def partial(self, state: GraphState, /) -> NodeResult:
        p = self.p
        tree = p.repo.get_current(p.run_id)
        evidence, _ = safe_evidence(tree, p.store)
        hide = self._deduplicate(state)
        failed = [
            f"{s.id} ({_clip(s.description, FAILED_STEP_DESC)})"
            for s in (tree.steps if tree else [])
            if s.status in (StepStatus.FAILED, StepStatus.REJECTED)
        ]
        calls: list[SqlCall] = []
        with contextlib.suppress(Exception):
            calls = load_sql_calls(
                p.sink.list_events(p.run_id), p.store, skip={e.artifact_id for e in evidence}
            )
        synthesis = self._answer(
            state,
            tree,
            partial=True,
            stop_reason=stop_headline(state.budget_exhausted, state.errors),
        )
        text = "\n".join(
            [
                build_partial_report(
                    state,
                    state.budget_exhausted,
                    hide,
                    failed_steps=failed,
                    answer=synthesis.lines if synthesis is not None else (),
                    refuted=refuted_lines(tree),
                ),
                "",
                *build_sql_section(evidence, calls),
            ]
        )
        self._publish("partial", text)
        return NodeResult(report=text, tokens_used=synthesis.tokens if synthesis else 0)


def make_nodes(
    parts: PipelineParts,
    *,
    understand: Any = None,
    clarify: Any = None,
    reflect: Any = None,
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
        **({"reflect": reflect} if reflect is not None else {}),
    )


__all__ = [
    "PipelineNodes",
    "PipelineParts",
    "TracedExecutor",
    "make_nodes",
]
