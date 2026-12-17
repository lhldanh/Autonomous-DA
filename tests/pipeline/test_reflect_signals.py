"""The collector behind the Reflect signal extractors: facts from events, ledger, plan."""

from __future__ import annotations

from types import SimpleNamespace as NS

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.events.tagging import agent_scope
from dataworker.orchestrator.budget import BudgetReason
from dataworker.pipeline.memory import collect_signal_facts

RUN = "run_1"


def finding(fid: str, step: str, status: str = "supported", caveat=None, followups=()):
    return NS(
        id=fid,
        step_id=step,
        status=status,
        caveat=caveat,
        suggested_followups=list(followups),
        evidence_artifact_ids=[f"a-{fid}"],
    )


def world():
    sink = InMemoryEventSink()

    def emit(node: str, payload: dict, agent: str | None = None):
        if agent is None:
            sink.emit(RUN, EventType.TOOL_RESULT, node=node, payload=payload)
        else:
            with agent_scope(agent):
                sink.emit(RUN, EventType.TOOL_RESULT, node=node, payload=payload)

    emit("execute", {"kind": "investigator_started", "step_id": "s1", "agent_run_id": "ag1"})
    emit("execute", {"kind": "investigator_started", "step_id": "s2", "agent_run_id": "ag2"})
    return sink, emit


def state(reason=None, cost=0.0):
    return NS(budget_exhausted=reason, budget=NS(cost_usd=cost))


def tree():
    return NS(
        hypotheses=[NS(id="h1", statement="Late deliveries drive low review scores")],
        steps=[
            NS(id="s1", intent="aggregate", tool_hint=None),
            NS(id="s2", intent=None, tool_hint="run_sql"),
        ],
    )


def collect(sink, findings, verified, st=None):
    return collect_signal_facts(st or state(), sink.list_events(RUN), findings, tree(), verified)


def test_python_repair_success_is_tied_to_the_verified_findings_of_its_agent_step() -> None:
    sink, emit = world()
    emit(
        "python_repair",
        {
            "kind": "repair_attempt",
            "tool": "execute_python",
            "class": "dtype_shape",
            "outcome": "failed",
        },
        "ag1",
    )
    emit(
        "python_repair",
        {
            "kind": "repair_attempt",
            "tool": "execute_python",
            "class": "dtype_shape",
            "outcome": "success",
        },
        "ag1",
    )
    emit(
        "repair", {"kind": "repair_attempt", "class": "syntax", "outcome": "success"}
    )  # the SQL loop
    facts = collect(sink, [finding("f1", "s1")], {"f1": True})
    (r,) = facts.python_repairs
    assert (r.failure_class, r.agent_run_id, r.step_id, r.verified_finding_ids) == (
        "dtype_shape",
        "ag1",
        "s1",
        ("f1",),
    )
    unverified = collect(sink, [finding("f1", "s1")], {})
    assert unverified.python_repairs[0].verified_finding_ids == ()
    rejected = collect(sink, [finding("f1", "s1")], {"f1": False})
    assert rejected.python_repairs[0].verified_finding_ids == ()


def test_stuck_keeps_the_first_detector_and_the_highest_rung() -> None:
    sink, emit = world()
    emit(
        "tools",
        {
            "kind": "investigator_stuck",
            "detector": "repeat",
            "rung": 1,
            "tool": "run_sql",
            "pattern": "free text",
        },
        "ag1",
    )
    emit(
        "tools",
        {"kind": "investigator_stuck", "detector": "no_progress", "rung": 2, "tool": "x"},
        "ag1",
    )
    (s,) = collect(sink, [finding("f1", "s1")], {"f1": True}).stuck
    assert (s.detector, s.rung, s.tool, s.verified_finding_ids) == ("repeat", 2, "run_sql", ("f1",))


def test_veto_events_become_veto_facts_with_the_verifier_flag() -> None:
    sink, emit = world()
    emit(
        "verifier.memory",
        {"kind": "memory_deprecation_proposed", "memory_id": "m1", "finding_id": "f1"},
    )
    emit(
        "verifier.memory",
        {
            "kind": "memory_deprecation_proposed",
            "memory_id": "m2",
            "finding_id": "f1",
            "feedback_recorded": True,
        },
    )
    v = collect(sink, [], {}).vetoes
    assert [(x.memory_id, x.feedback_recorded) for x in v] == [("m1", False), ("m2", True)]


def test_refuted_hypothesis_needs_verified_refuting_findings() -> None:
    sink, emit = world()
    emit("execute", {"kind": "hypothesis_refuted", "hypothesis_id": "h1", "steps": ["s2"]})
    fs = [finding("f2", "s2", status="refuted")]
    (r,) = collect(sink, fs, {"f2": True}).refuted
    assert (
        r.refuting_finding_ids == ("f2",)
        and r.evidence_artifact_ids == ("a-f2",)
        and r.validated_at
    )
    assert collect(sink, fs, {"f2": False}).refuted == ()
    assert collect(sink, fs, {}).refuted == ()
    assert (
        collect(sink, [finding("f2", "s2")], {"f2": True}).refuted == ()
    )  # not a refuting finding


def test_schema_tag_in_a_caveat_or_followup_gives_identifiers_only() -> None:
    sink, _ = world()
    fs = [
        finding("f1", "s1", caveat="schema_assumption_invalid: orders.order_date is a string"),
        finding("f2", "s2", followups=["schema_assumption_invalid but no names here"]),
        finding("f3", "s2", caveat="orders.order_date looks odd"),  # no tag
    ]
    (a,) = collect(sink, fs, {"f1": True, "f2": True}).schema_assumptions
    assert (a.finding_id, a.refs) == ("f1", ("orders.order_date",))


def test_cost_exhausted_run_summarises_phases_and_costly_steps() -> None:
    sink, emit = world()
    emit("pipeline", {"kind": "cost_budget", "phase": "plan", "spent_usd": 0.2, "max_usd": 1.0})
    emit("pipeline", {"kind": "cost_budget", "phase": "execute", "spent_usd": 1.1, "max_usd": 1.0})
    emit(
        "execute",
        {"kind": "investigator_finished", "step_id": "s1", "agent_run_id": "ag1", "tokens": 100},
    )
    emit(
        "execute",
        {"kind": "investigator_finished", "step_id": "s2", "agent_run_id": "ag2", "tokens": 900},
    )
    cost = collect(sink, [], {}, state(BudgetReason.COST)).cost
    assert cost is not None and cost.max_usd == 1.0 and round(cost.spent_usd, 2) == 1.1
    assert cost.phases[0][0] == "execute"
    assert cost.steps == (("s2", "run_sql", 900), ("s1", "aggregate", 100))
    assert collect(sink, [], {}, state(BudgetReason.STEPS)).cost is None


def test_a_run_without_these_signals_has_empty_facts() -> None:
    sink, _ = world()
    assert collect(sink, [finding("f1", "s1")], {"f1": True}).is_empty()
