"""Per-section budgets, truncation, agent isolation and the context_built event (fakes only)."""

from __future__ import annotations

import pytest

from dataworker.context import (
    ALLOWED_SECTIONS,
    AgentType,
    ContextBudgets,
    ContextBuilder,
    LedgerEntry,
    Observation,
    Section,
    Strategy,
    build_isolated,
    build_orchestrator_context,
    build_report_context,
    build_verifier_context,
    emit_context_built,
)
from dataworker.context.events import context_built_payload
from dataworker.context.layout import (
    BRIEF,
    CLAIM,
    ERROR_CONTEXT,
    EVIDENCE,
    FEW_SHOT,
    FINDINGS,
    OBJECTIVE,
    PLAN_OUTLINE,
    SCHEMA,
    SYSTEM_RULES,
    TOOL_RESULTS,
)
from dataworker.context.tokens import CharTokenCounter
from dataworker.db.models import EventType
from dataworker.events.sink import InMemoryEventSink

COUNTER = CharTokenCounter(1.0)  # one token per character: exact arithmetic in the tests
ALL_NAMES = [
    SYSTEM_RULES,
    OBJECTIVE,
    PLAN_OUTLINE,
    FINDINGS,
    SCHEMA,
    FEW_SHOT,
    TOOL_RESULTS,
    ERROR_CONTEXT,
    BRIEF,
    CLAIM,
    EVIDENCE,
    "secret_extra",
]


def _everything() -> list[Section]:
    """One non-empty section per known name, each carrying a marker of its own name."""
    out = []
    for name in ALL_NAMES:
        role = "system" if name == SYSTEM_RULES else "user"
        out.append(Section(name, text=f"MARK[{name}]", role=role, strategy=Strategy.ELIDE_MIDDLE))
    return out


@pytest.mark.parametrize("agent", list(AgentType))
def test_forbidden_sections_are_never_emitted(agent: AgentType) -> None:
    built = build_isolated(ContextBuilder(10_000, counter=COUNTER), agent, _everything())
    prompt = "\n".join(m.content for m in built.messages)
    allowed = ALLOWED_SECTIONS[agent]
    emitted = {s.name for s in built.report.sections}
    assert emitted <= allowed
    for name in ALL_NAMES:
        assert (f"MARK[{name}]" in prompt) == (name in allowed)
    assert set(built.excluded) == set(ALL_NAMES) - allowed
    assert built.agent == agent.value


def test_unknown_section_names_are_denied_by_default() -> None:
    built = build_isolated(
        ContextBuilder(1_000, counter=COUNTER),
        AgentType.VERIFIER,
        [Section("brand_new", text="leak"), Section(CLAIM, text="c", mandatory=True)],
    )
    assert "leak" not in built.messages[0].content and built.excluded == ("brand_new",)


def test_whitelists_match_the_isolation_contract() -> None:
    assert ALLOWED_SECTIONS[AgentType.VERIFIER] == {SYSTEM_RULES, CLAIM, SCHEMA, EVIDENCE}
    inv = ALLOWED_SECTIONS[AgentType.INVESTIGATOR]
    assert BRIEF in inv and TOOL_RESULTS in inv and OBJECTIVE not in inv and PLAN_OUTLINE not in inv
    orch = ALLOWED_SECTIONS[AgentType.ORCHESTRATOR]
    assert {OBJECTIVE, PLAN_OUTLINE, FINDINGS} <= orch
    assert not {TOOL_RESULTS, SCHEMA, BRIEF, EVIDENCE} & orch


def test_verifier_context_has_claim_and_evidence_only() -> None:
    built = build_verifier_context(
        system_rules="rules",
        claim="revenue fell 12%",
        evidence=[
            Observation(tool="sql", kind="text", text="evidence row", artifact_ids=("art-abcdef1",))
        ],
        counter=COUNTER,
    )
    text = "\n".join(m.content for m in built.messages)
    assert "revenue fell 12%" in text and "art-abcdef1" in text
    assert [s.name for s in built.report.sections] == [SYSTEM_RULES, CLAIM, EVIDENCE]


def test_orchestrator_context_never_carries_tool_results_or_schema() -> None:
    built = build_orchestrator_context(
        system_rules="r",
        objective="why",
        plan_outline="h1: s1",
        findings=[LedgerEntry(claim="f", id="f1")],
        counter=COUNTER,
    )
    names = {s.name for s in built.report.sections}
    assert {OBJECTIVE, PLAN_OUTLINE, FINDINGS} <= names
    assert TOOL_RESULTS not in names and SCHEMA not in names


def test_each_section_is_truncated_to_its_own_budget() -> None:
    budgets = ContextBudgets(total=10_000, objective=100, plan=60, findings=200)
    findings = [LedgerEntry(claim=f"claim number {i} " + "x" * 40, id=f"f{i}") for i in range(10)]
    built = build_report_context(
        system_rules="rules",
        objective="o" * 500,
        instruction="write",
        plan_outline="p" * 500,
        findings=findings,
        budgets=budgets,
        counter=COUNTER,
    )
    by = {s.name: s for s in built.report.sections}
    assert by[OBJECTIVE].tokens <= 100 and by[OBJECTIVE].status == "compacted"
    assert by[PLAN_OUTLINE].tokens <= 60 and by[PLAN_OUTLINE].status == "compacted"
    assert by[FINDINGS].tokens <= 200 and by[FINDINGS].status == "compacted"
    assert "chars elided" in built.messages[-1].content  # truncation is visible to the model


def test_small_inputs_are_not_shrunk_by_default_budgets() -> None:
    built = build_report_context(
        system_rules="rules",
        objective="why did revenue fall?",
        instruction="write the report",
        plan_outline="h1: a\nh2: b",
        findings=[LedgerEntry(claim="Q2 fell", id="f1")],
    )
    assert built.report.compacted == () and built.report.dropped == ()


def test_report_context_offers_only_the_last_k_tool_results() -> None:
    obs = [Observation(tool="sql", kind="text", text=f"result {i}") for i in range(8)]
    built = build_report_context(
        system_rules="r",
        objective="o",
        instruction="i",
        tool_results=obs,
        budgets=ContextBudgets(last_k_tool_results=3),
        counter=COUNTER,
    )
    text = "\n".join(m.content for m in built.messages)
    assert "result 7" in text and "result 5" in text and "result 4" not in text


def test_budgets_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ContextBudgets(objective=0)


def test_context_built_event_reports_tokens_truncation_and_exclusions() -> None:
    sink = InMemoryEventSink()
    sections = [*_everything()]
    sections[1] = Section(OBJECTIVE, text="o" * 400, max_tokens=50, strategy=Strategy.ELIDE_MIDDLE)
    built = build_isolated(
        ContextBuilder(10_000, counter=COUNTER), AgentType.ORCHESTRATOR, sections
    )
    emit_context_built(sink, "r1", built, node="orchestrator")
    [ev] = sink.list_events("r1")
    p = ev.payload
    assert ev.event_type is EventType.TOOL_RESULT and p["kind"] == "context_built"
    assert p["agent"] == "orchestrator" and p["budget"] == 10_000
    assert p["truncated"] == [OBJECTIVE] and OBJECTIVE in p["compacted"]
    assert "secret_extra" in p["excluded"] and BRIEF in p["excluded"]
    obj = next(s for s in p["sections"] if s["name"] == OBJECTIVE)
    assert obj["tokens"] <= 50 < obj["original_tokens"] and obj["actions"]


def test_emit_is_a_noop_without_sink_and_never_raises() -> None:
    built = build_verifier_context(system_rules="r", claim="c", counter=COUNTER)
    emit_context_built(None, "r1", built)

    class Broken:
        def emit(self, *a: object, **k: object) -> None:
            raise RuntimeError("down")

    emit_context_built(Broken(), "r1", built)
    assert context_built_payload(built)["kind"] == "context_built"


def test_investigator_brief_context_emits_context_built() -> None:
    from dataworker.agents.brief import InvestigatorBrief, build_investigator_context

    sink = InMemoryEventSink()
    built = build_investigator_context(
        InvestigatorBrief(question="why?"),
        tools=["plain text result"],
        run_id="r9",
        sink=sink,
    )
    assert built.agent == "investigator" and built.excluded == ()
    [ev] = sink.list_events("r9")
    assert ev.payload["kind"] == "context_built" and ev.payload["agent"] == "investigator"
    assert {s["name"] for s in ev.payload["sections"]} >= {"brief", "tool_results"}
