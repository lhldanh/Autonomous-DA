"""The brief: everything an investigator is told, and nothing else (ADA-179).

An investigator starts with an empty context. The orchestrator hands it an `InvestigatorBrief`
(question, schema slice ids, metric definitions, constraints, expected output, sub-budget, what
not to do, plan step ids); `build_investigator_context` renders it from a versioned template and
assembles it with the schema slice, the findings so far and recent tool results through the
Context Builder, each section under its own token budget. The brief section is mandatory and
never shrunk: a brief that does not fit raises `ContextOverflow`, so a bloated brief is a loud
failure, not a silently truncated one.

This is opt-in. The investigator subgraph is unchanged; `run_with_brief` passes the built
messages through `Investigator.run(initial_messages=...)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from dataworker.agents.models import AgentBudget
from dataworker.context.adapters import schema_items
from dataworker.context.builder import BuiltContext, ContextBuilder
from dataworker.context.compaction import LedgerEntry, Observation, compact_tool_result
from dataworker.context.events import emit_context_built
from dataworker.context.isolation import AgentType, build_isolated
from dataworker.context.layout import BRIEF, FINDINGS, SCHEMA, TOOL_RESULTS
from dataworker.context.sections import Section, Strategy
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.investigator.ledger import FindingsLedger
from dataworker.investigator.state import InvestigatorConfig, InvestigatorResult
from dataworker.text2sql.linking import SchemaSlice

if TYPE_CHECKING:
    from dataworker.investigator.graph import Investigator

BRIEF_PROMPT_VERSION = "investigator-brief-v1"

Str40 = Annotated[str, Field(min_length=1, max_length=40)]
Str128 = Annotated[str, Field(min_length=1, max_length=128)]
Str200 = Annotated[str, Field(min_length=1, max_length=200)]

_DEFAULT_OUTPUT = (
    "Record each conclusion with record_finding (claim, evidence artifact ids, caveat, "
    "confidence), then reply with a short final answer."
)
# Standing rules of every brief; the brief's own `do_not` items come on top.
_STANDING_DONT = (
    "Do not invent numbers or artifact ids.",
    "Do not repeat a finding already listed under 'Findings so far'.",
    "Do not go beyond the question: other hypotheses belong to other investigators.",
)


class MetricDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    definition: str = Field(min_length=1, max_length=300)


class InvestigatorBrief(BaseModel):
    """Bounded on purpose: every field has a cap, so a brief always fits an agent_run row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=600)
    hypothesis: str | None = Field(default=None, max_length=600)
    hypothesis_id: str | None = Field(default=None, max_length=40)
    schema_slice_ids: list[Str128] = Field(default_factory=list, max_length=30)
    metric_definitions: list[MetricDefinition] = Field(default_factory=list, max_length=10)
    constraints: list[Str200] = Field(default_factory=list, max_length=10)
    expected_output: str = Field(default=_DEFAULT_OUTPUT, min_length=1, max_length=400)
    budget: AgentBudget = Field(default_factory=AgentBudget)
    do_not: list[Str200] = Field(default_factory=list, max_length=10)
    plan_step_ids: list[Str40] = Field(default_factory=list, max_length=20)

    def to_record(self) -> dict[str, Any]:
        """JSON form stored in `agent_run.brief`."""
        return self.model_dump(mode="json")

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> InvestigatorBrief:
        return cls.model_validate(dict(record))

    def render(self) -> str:
        return render_brief(self)

    def investigator_config(self, base: InvestigatorConfig | None = None) -> InvestigatorConfig:
        """`base` with its step, token and SQL-call caps lowered to this brief's sub-budget
        (never raised). The investigator enforces the SQL-call cap at its gateway."""
        base = base or InvestigatorConfig()
        upd: dict[str, int] = {}
        if self.budget.max_steps is not None:
            upd["max_steps"] = min(base.max_steps, self.budget.max_steps)
        if self.budget.max_tokens is not None:
            upd["max_tokens"] = min(base.max_tokens, self.budget.max_tokens)
        if self.budget.max_sql_calls is not None:
            upd["max_sql_calls"] = (
                self.budget.max_sql_calls
                if base.max_sql_calls is None
                else min(base.max_sql_calls, self.budget.max_sql_calls)
            )
        return base.model_copy(update=upd)


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _budget_line(b: AgentBudget) -> str:
    parts = [
        f"{n}: {v}"
        for n, v in (
            ("steps", b.max_steps),
            ("tokens", b.max_tokens),
            ("sql calls", b.max_sql_calls),
        )
        if v is not None
    ]
    return ", ".join(parts)


def render_brief(brief: InvestigatorBrief) -> str:
    """Compact, deterministic text; empty fields leave no heading behind."""
    lines = [f"[brief {BRIEF_PROMPT_VERSION}]", f"Question: {brief.question.strip()}"]
    if brief.hypothesis:
        tag = f" ({brief.hypothesis_id})" if brief.hypothesis_id else ""
        lines.append(f"Hypothesis to test{tag}: {brief.hypothesis.strip()}")
    if brief.plan_step_ids:
        lines.append("Plan steps: " + ", ".join(brief.plan_step_ids))
    if brief.metric_definitions:
        lines.append("Metric definitions (use exactly):")
        lines.append(_bullets([f"{m.name}: {m.definition}" for m in brief.metric_definitions]))
    if brief.schema_slice_ids:
        lines.append("Relevant tables: " + ", ".join(brief.schema_slice_ids))
    if brief.constraints:
        lines.append("Constraints:")
        lines.append(_bullets(brief.constraints))
    lines.append(f"Expected output: {brief.expected_output.strip()}")
    if budget := _budget_line(brief.budget):
        lines.append(f"Budget (stop and answer when reached): {budget}")
    lines.append("Do not:")
    lines.append(_bullets([*_STANDING_DONT, *brief.do_not]))
    return "\n".join(lines)


@dataclass(frozen=True)
class BriefContextBudget:
    """Token budgets per section and in total (estimated by the builder's counter)."""

    total: int = 6_000
    brief: int = 1_200
    schema: int = 2_000
    findings: int = 1_000
    tool_results: int = 1_500


def _schema_for(brief: InvestigatorBrief, schema: SchemaSlice | None) -> SchemaSlice | None:
    if schema is None:
        return None
    if not brief.schema_slice_ids:
        return schema
    wanted = {i.lower() for i in brief.schema_slice_ids}
    tables = [t for t in schema.tables if t.name.lower() in wanted]
    kept = {t.name.lower() for t in tables}
    joins = [
        j
        for j in schema.joins
        if j.left.split(".")[0].lower() in kept and j.right.split(".")[0].lower() in kept
    ]
    return schema.model_copy(update={"tables": tables, "joins": joins})


def build_investigator_context(
    brief: InvestigatorBrief,
    ledger: FindingsLedger | None = None,
    tools: Sequence[Observation | str | Mapping[str, Any]] = (),
    *,
    run_id: str | None = None,
    schema: SchemaSlice | None = None,
    budget: BriefContextBudget | None = None,
    counter: TokenCounter = DEFAULT_COUNTER,
    sink: Any = None,
) -> BuiltContext:
    """Messages (one user message) for an investigator started from `brief`.

    Sections, in order: the brief (mandatory), the schema slice restricted to the brief's table
    ids, findings so far from `ledger` for `run_id` (older ones shrink first), and `tools`, recent
    tool results already compacted to observations (strings and mappings are compacted here).
    Raises `ContextOverflow` when the brief itself does not fit its budget. Only the sections the
    investigator whitelist allows are built, and with a `sink` and `run_id` a `context_built`
    event is emitted."""
    b = budget or BriefContextBudget()
    findings: list[LedgerEntry] = []
    if ledger is not None and run_id is not None:
        findings = [LedgerEntry.from_finding(f) for f in ledger.list(run_id)]
    observations = [compact_tool_result(t) for t in tools]
    sliced = _schema_for(brief, schema)
    sections = [
        Section(
            BRIEF,
            text=render_brief(brief),
            priority=100,
            max_tokens=b.brief,
            mandatory=True,
            strategy=Strategy.NONE,
        ),
        Section(
            SCHEMA,
            items=tuple(schema_items(sliced)) if sliced else (),
            title="Schema slice (use only these tables and columns)",
            priority=85,
            max_tokens=b.schema,
            strategy=Strategy.SHRINK_LOWEST_SCORE_FIRST,
            omitted_noun="lower-ranked tables",
        ),
        Section(
            FINDINGS,
            items=tuple(e.as_item(score=float(i)) for i, e in enumerate(findings)),
            title="Findings so far",
            priority=70,
            max_tokens=b.findings,
            strategy=Strategy.SHRINK_OLDEST_FIRST,
            omitted_noun="older findings",
        ),
        Section(
            TOOL_RESULTS,
            items=tuple(o.as_item(score=float(i)) for i, o in enumerate(observations)),
            title="Recent tool results",
            priority=60,
            max_tokens=b.tool_results,
            strategy=Strategy.SHRINK_OLDEST_FIRST,
            omitted_noun="older results",
        ),
    ]
    built = build_isolated(
        ContextBuilder(b.total, counter=counter), AgentType.INVESTIGATOR, sections
    )
    emit_context_built(sink, run_id, built, node="investigator.context", agent="investigator")
    return built


def run_with_brief(
    investigator: Investigator,
    brief: InvestigatorBrief,
    *,
    run_id: str,
    ledger: FindingsLedger | None = None,
    tools: Sequence[Observation | str | Mapping[str, Any]] = (),
    schema: SchemaSlice | None = None,
    budget: BriefContextBudget | None = None,
    invocation: int = 0,
    agent_run_id: str | None = None,
) -> InvestigatorResult:
    """Run an investigator whose first message is the built brief context. Caps in the brief's
    budget are NOT applied here: build the investigator with `brief.investigator_config()`."""
    built = build_investigator_context(
        brief, ledger, tools, run_id=run_id, schema=schema, budget=budget
    )
    return investigator.run(
        "",
        run_id=run_id,
        invocation=invocation,
        agent_run_id=agent_run_id,
        initial_messages=built.as_langchain_messages(),
    )


__all__ = [
    "BRIEF_PROMPT_VERSION",
    "BriefContextBudget",
    "InvestigatorBrief",
    "MetricDefinition",
    "build_investigator_context",
    "render_brief",
    "run_with_brief",
]
