"""The planner learns WHY it is replanning (fan-out trigger, reason, affected hypotheses), and
the orchestrator's own context is built and reported when the pipeline routes to plan."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.orchestrator import FindingRef, GraphState
from dataworker.pipeline.nodes import PipelineNodes, PipelineParts
from dataworker.planning import (
    HypothesisStatus,
    InMemoryPlanRepository,
    Planner,
    ReplanDecision,
    ReplanTrigger,
)
from dataworker.planning.models import PlanTree
from dataworker.planning.replan import describe_reason, to_planner_input
from tests.planning.helpers import draft_json, small_tree
from tests.planning.test_planner import model

RUN = "run_replan"


def refuted_tree() -> PlanTree:
    tree = small_tree()
    h1, h2 = tree.hypotheses
    return tree.model_copy(
        update={"hypotheses": [h1.model_copy(update={"status": HypothesisStatus.REFUTED}), h2]}
    )


def decisions() -> dict[str, ReplanDecision]:
    return {
        "hypothesis_refuted": ReplanDecision(
            trigger=ReplanTrigger.HYPOTHESIS_REFUTED,
            reason="refuted and no open hypothesis left to test: h1: statement of h1",
            affected_step_ids=["s1", "s2"],
        ),
        "schema_assumption_invalid": ReplanDecision(
            trigger=ReplanTrigger.SCHEMA_ASSUMPTION_INVALID,
            reason="schema assumption invalid (finding f-s3): orders.state is orders.status",
            affected_step_ids=["s3"],
        ),
    }


def make_nodes(
    source: Any, planner: Planner, repo: InMemoryPlanRepository, sink: InMemoryEventSink
) -> PipelineNodes:
    parts = SimpleNamespace(
        run_id=RUN,
        repo=repo,
        sink=sink,
        planner=planner,
        ledger=InMemoryFindingsLedger(),
        replan_source=source,
        plan_critiquer=None,
        context_budgets=PipelineParts.__dataclass_fields__["context_budgets"].default,
        semantic=None,
        clarification=False,
        verify_finding=False,
        verify_step=False,
        memory=None,
        memory_workspace_id=None,
        verifier=None,
        verifier_ctx=None,
        critic=None,
        check_config=None,
        verifier_brief=None,
        agents=None,
        store=None,
        schema_for=lambda text, objective=None: "orders(a)",
    )
    return PipelineNodes(cast(PipelineParts, parts))


@pytest.mark.parametrize("name", ["hypothesis_refuted", "schema_assumption_invalid"])
def test_the_planner_prompt_carries_the_fanout_trigger_reason_and_affected_hypothesis(
    name: str,
) -> None:
    decision = decisions()[name]
    repo, sink = InMemoryPlanRepository(), InMemoryEventSink()
    repo.save_revision(RUN, refuted_tree(), reason=None, prompt_version="t")
    m = model(draft_json(2))
    # fan-out hands the decision over once, like `FanOut.replan_decision`
    box: list[ReplanDecision | None] = [decision]
    nodes = make_nodes(lambda _s: box.pop() if box else None, Planner(m), repo, sink)
    nodes.plan_node()(GraphState(objective="why did revenue fall?"))
    user = str(m.prompts[0][1].content)
    reason = user.split("<replan_reason>")[1].split("</replan_reason>")[0]
    assert f"Trigger: {name}." in reason
    assert decision.reason in reason
    assert f"Affected steps: {', '.join(decision.affected_step_ids)}." in reason
    assert "Affected hypotheses: " in reason
    saved = [e for e in sink.list_events(RUN) if e.payload.get("kind") == "plan_saved"]
    assert saved[-1].payload["replan"]["trigger"] == name


def test_without_a_fanout_decision_the_local_reason_is_used() -> None:
    repo, sink = InMemoryPlanRepository(), InMemoryEventSink()
    repo.save_revision(RUN, small_tree(), reason=None, prompt_version="t")
    nodes = make_nodes(lambda _s: None, Planner(model(draft_json(1))), repo, sink)
    assert nodes.replan_decision(GraphState(objective="o")) is None  # nothing failed or rejected


def test_hypothesis_refuted_names_the_refuted_hypotheses_and_says_not_to_retest_them() -> None:
    text = describe_reason(decisions()["hypothesis_refuted"], refuted_tree())
    assert "Affected hypotheses: h1 (statement of h1)." in text
    assert "Do not test the refuted hypotheses again" in text


def test_schema_invalid_names_the_hypothesis_of_the_affected_step() -> None:
    text = describe_reason(decisions()["schema_assumption_invalid"], small_tree())
    assert "Affected hypotheses: h2 (statement of h2)." in text
    assert "Re-plan against the real schema" in text


def test_step_and_finding_reasons_are_unchanged() -> None:
    d = ReplanDecision(trigger=ReplanTrigger.STEP_FAILED, reason="boom", affected_step_ids=["s1"])
    legacy = "Trigger: step_failed. boom Affected steps: s1."
    assert describe_reason(d) == legacy
    assert (
        describe_reason(d, small_tree()) == legacy + " Affected hypotheses: h1 (statement of h1)."
    )


def test_to_planner_input_uses_the_previous_plan_for_hypotheses() -> None:
    inp = to_planner_input(decisions()["hypothesis_refuted"], refuted_tree(), objective="o")
    assert inp.replan_reason is not None and "Affected hypotheses: h1" in inp.replan_reason


def test_the_plan_node_emits_the_orchestrator_context() -> None:
    repo, sink = InMemoryPlanRepository(), InMemoryEventSink()
    nodes = make_nodes(None, Planner(model(draft_json(2), draft_json(2))), repo, sink)
    plan = nodes.plan_node()
    plan(GraphState(objective="why?"))
    plan(GraphState(objective="why?", findings=[FindingRef(id="f1", claim="Q2 fell")]))
    built = [e for e in sink.list_events(RUN) if e.payload.get("kind") == "context_built"]
    orchestrator = [e for e in built if e.payload["agent"] == "orchestrator"]
    assert len(orchestrator) == 2 and len(built) == 4  # one planner event per plan too
    names = {s["name"] for s in orchestrator[1].payload["sections"]}
    assert {"system_rules", "objective", "plan_outline", "findings"} <= names
    assert orchestrator[1].payload["excluded"] == []
