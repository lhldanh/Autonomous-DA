from __future__ import annotations

import json
import re
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda

from dataworker.events import InMemoryEventSink
from dataworker.orchestrator import FindingRef, GraphState, Verdict
from dataworker.planning import (
    PROMPT_VERSION,
    InMemoryPlanRepository,
    Planner,
    PlannerInput,
    PlanningError,
    StepStatus,
    make_plan_node,
    mark_step,
)
from dataworker.planning.planner import PlanDraft, extract_json
from dataworker.planning.prompts import build_messages
from tests.llm.conftest import ScriptedChatModel
from tests.planning.helpers import draft_json, small_tree


class Recording(ScriptedChatModel):
    prompts: list[list[BaseMessage]] = []  # noqa: RUF012

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kw)


def model(*script: Any) -> Recording:
    return Recording(script=list(script), calls=[], prompts=[])


INP = PlannerInput(
    objective="Why did revenue fall in Q2?",
    metrics_text="revenue = sum(amount) of delivered orders",
    schema_slice="orders(order_id, amount, status, created_at)",
)


def test_valid_plan_parses_and_namespaces_ids():
    m = model(draft_json(3))
    res = Planner(m).plan(INP)
    assert res.attempts == 1 and res.prompt_version == PROMPT_VERSION
    assert res.tree.rev == 1
    assert res.tree.step_ids == ["r1.s1", "r1.s2", "r1.s3"]
    assert res.tree.hypotheses[0].id == "r1.h1"
    assert res.tree.steps[1].depends_on == ["r1.s1"]
    assert res.tokens_used == 15
    assert all(s.status is StepStatus.PENDING for s in res.tree.steps)


def test_bare_json_without_fence_and_chatter_is_accepted():
    body = draft_json(1).removeprefix("```json\n").removesuffix("\n```")
    res = Planner(model(f"Sure! Here is the plan: {body} Hope it helps.")).plan(INP)
    assert len(res.tree.steps) == 1


def test_replan_revision_is_next_and_ids_do_not_collide():
    first = Planner(model(draft_json(2))).plan(INP).tree
    res = Planner(model(draft_json(2))).plan(
        PlannerInput(objective="o", previous=first, replan_reason="refuted")
    )
    assert res.tree.rev == 2
    assert not set(res.tree.step_ids) & set(first.step_ids)


@pytest.mark.parametrize(
    "bad",
    [
        "I cannot do that.",
        draft_json(2, bad_hypothesis=True),
        draft_json(2, cyclic=True),
        '{"hypotheses": [], "steps": []}',
        '{"hypotheses": [{"id": "h1", "statement": "x", "status": "supported"}], "steps": []}',
    ],
)
def test_invalid_plan_gets_one_repair_attempt_then_succeeds(bad):
    m = model(bad, draft_json(2))
    res = Planner(m).plan(INP)
    assert res.attempts == 2 and res.errors
    assert len(res.tree.steps) == 2
    repair_prompt = m.prompts[1]
    assert len(m.prompts) == 2
    assert "not a valid plan" in str(repair_prompt[-1].content)
    assert repair_prompt[-2].content  # the bad reply is shown back to the model
    assert res.tokens_used == 30  # both calls are counted


def test_repair_failure_raises_typed_error_and_does_not_loop():
    m = model("nope", draft_json(2, cyclic=True), draft_json(2))
    with pytest.raises(PlanningError) as ei:
        Planner(m).plan(INP)
    assert ei.value.attempts == 2 and ei.value.errors
    assert len(m.prompts) == 2  # the third scripted reply was never requested


def test_step_cap_enforced_by_planner_and_hard_cap_by_schema():
    with pytest.raises(PlanningError):
        Planner(model(draft_json(6), draft_json(6)), max_steps=5).plan(INP)
    # within the cap after repair
    res = Planner(model(draft_json(6), draft_json(5)), max_steps=5).plan(INP)
    assert len(res.tree.steps) == 5 and res.attempts == 2
    # the hard limit (30) holds even for a planner configured above it
    with pytest.raises(ValueError):
        Planner(model(), max_steps=31)
    with pytest.raises(PlanningError):
        Planner(model(draft_json(31), draft_json(31)), max_steps=30).plan(INP)


def test_overlong_text_is_clipped_not_rejected():
    long = draft_json(1).replace("aggregate orders for part 1", "x" * 400)
    result = Planner(model(long)).plan(INP)
    assert all(len(s.description) <= 300 for s in result.tree.steps)
    assert result.attempts == 1


def test_overlong_ids_are_rejected_not_truncated():
    long_id = draft_json(1).replace('"s1"', '"' + "s" * 35 + '"')
    with pytest.raises(PlanningError):
        Planner(model(long_id, long_id)).plan(INP)


def test_extract_json_edge_cases():
    assert extract_json('text {"a": {"b": 1}} more') == {"a": {"b": 1}}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no braces")
    with pytest.raises(ValueError):
        extract_json("{broken")


# -- prompt ---------------------------------------------------------------------------------
def test_rendered_prompt_has_no_unresolved_placeholders_and_key_rules():
    prev = mark_step(small_tree(), "s3", StepStatus.RUNNING)
    msgs = build_messages(
        objective="obj",
        metrics_text="m",
        schema_slice="orders(a, b)",
        findings=[FindingRef(id="f1", claim="Q2 revenue fell 12%")],
        previous=prev,
        replan_reason="Trigger: hypothesis_refuted.",
        max_steps=12,
        max_hypotheses=8,
    )
    text = "\n".join(str(m.content) for m in msgs)
    assert not re.search(r"\$\w|\$\{|\{\{|\}\}", text)
    assert "at most 12" in text and "Never invent" in text and "read-only SQL" in text
    assert "f1: Q2 revenue fell 12%" in text and "plan rev 1" in text
    assert "(none)" in "\n".join(
        str(m.content)
        for m in build_messages(
            objective="o",
            metrics_text="",
            schema_slice="",
            findings=[],
            previous=None,
            replan_reason=None,
            max_steps=3,
            max_hypotheses=2,
        )
    )


def test_prompt_inputs_are_capped():
    msgs = build_messages(
        objective="o" * 50_000,
        metrics_text="m" * 50_000,
        schema_slice="s" * 50_000,
        findings=[FindingRef(id=f"f{i}", claim="c") for i in range(100)],
        previous=None,
        replan_reason="r" * 50_000,
        max_steps=5,
        max_hypotheses=2,
    )
    assert len(str(msgs[1].content)) < 19_000
    assert "80 earlier findings omitted" in str(msgs[1].content)


def test_prompt_version_is_set():
    assert PROMPT_VERSION.startswith("plan-v")


# -- structured output path -----------------------------------------------------------------
class StructuredFake(Recording):
    """with_structured_output returns canned {'raw','parsed','parsing_error'} dicts."""

    outputs: list[dict[str, Any]] = []  # noqa: RUF012

    def with_structured_output(self, schema: Any, **kw: Any):  # type: ignore[override]
        assert schema is PlanDraft and kw.get("include_raw") is True
        return RunnableLambda(lambda _msgs: self.outputs.pop(0))


def _raw(text: str) -> AIMessage:
    return AIMessage(
        content=text, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    )


def test_structured_output_path_and_repair_fallback():
    good = PlanDraft.model_validate(
        {
            "hypotheses": [{"id": "h1", "statement": "x"}],
            "steps": [{"id": "s1", "hypothesis_id": "h1", "description": "d"}],
        }
    )
    m = StructuredFake(
        script=[draft_json(1)],
        calls=[],
        prompts=[],
        outputs=[{"raw": _raw(""), "parsed": good, "parsing_error": None}],
    )
    res = Planner(m, structured_output=True).plan(INP)
    assert res.attempts == 1 and res.tree.step_ids == ["r1.s1"]

    m2 = StructuredFake(
        script=[draft_json(2)],
        calls=[],
        prompts=[],
        outputs=[{"raw": _raw("garbage"), "parsed": None, "parsing_error": ValueError("bad")}],
    )
    res2 = Planner(m2, structured_output=True).plan(INP)
    assert res2.attempts == 2 and len(res2.tree.steps) == 2


# -- node adapter ---------------------------------------------------------------------------
def test_plan_node_returns_step_ids_and_persists_first_revision():
    repo = InMemoryPlanRepository()
    sink = InMemoryEventSink()
    node = make_plan_node(
        Planner(model(draft_json(3))), repo, run_id="r1", schema_slice="orders(a)", sink=sink
    )
    out = node(GraphState(objective="why?"))
    assert out.plan_step_ids == ["r1.s1", "r1.s2", "r1.s3"]
    assert out.tokens_used == 15
    cur = repo.get_current("r1")
    assert cur is not None and cur.step_ids == out.plan_step_ids
    assert repo.list_revisions("r1")[0].prompt_version == PROMPT_VERSION
    [ev] = [e for e in sink.list_events("r1") if e.payload["kind"] == "plan_saved"]
    assert ev.payload["rev"] == 1


def test_plan_node_replans_when_a_plan_exists_and_keeps_history():
    repo = InMemoryPlanRepository()
    m = model(draft_json(2), draft_json(1))
    node = make_plan_node(Planner(m), repo, run_id="r1")
    node(GraphState(objective="why?"))
    out = node(GraphState(objective="why?", verdict=Verdict.REPLAN))
    assert out.plan_step_ids == ["r2.s1"]
    assert [i.rev for i in repo.list_revisions("r1")] == [1, 2]
    assert "finding_rejected" in (repo.list_revisions("r1")[1].reason or "")
    assert "plan rev 1" in str(m.prompts[1][1].content)  # previous plan is shown to the model
    # accepted by the orchestrator contract
    assert isinstance(out.plan_step_ids, list)


def test_plan_node_propagates_planning_error_and_saves_nothing():
    repo = InMemoryPlanRepository()
    node = make_plan_node(Planner(model("x", "y")), repo, run_id="r1")
    with pytest.raises(PlanningError):
        node(GraphState(objective="q"))
    assert repo.get_current("r1") is None


def test_plan_node_plugs_into_the_orchestrator_graph():
    from dataworker.orchestrator import OrchestratorNodes, build_graph, get_graph_state

    repo = InMemoryPlanRepository()
    node = make_plan_node(Planner(model(draft_json(2))), repo, run_id="r1")
    graph = build_graph(OrchestratorNodes(plan=node))
    graph.invoke({"objective": "why?"}, {"configurable": {"thread_id": "r1"}})
    st = get_graph_state(graph, "r1")
    assert st.plan_step_ids == ["r1.s1", "r1.s2"]
    assert st.budget.tokens == 15


def test_prompts_state_the_text_length_limit_the_validator_enforces():
    # t24: a long description (> 300 chars) failed validation twice because the model was never
    # told the limit; the pipeline run ended in `pipeline_error`.
    from dataworker.planning.models import MAX_DESCRIPTION

    assert MAX_DESCRIPTION == 300
    system = str(
        build_messages(
            objective="x",
            metrics_text="",
            schema_slice="",
            findings=[],
            previous=None,
            replan_reason=None,
            max_steps=5,
            max_hypotheses=3,
        )[0].content
    )
    assert "at most 300 characters" in system

    m = model("this is not a plan", draft_json(1))
    res = Planner(m).plan(INP)
    assert res.attempts == 2
    repair = str(m.prompts[1][-1].content)
    assert "at most 300 characters" in repair


def test_replan_context_names_the_done_steps_with_their_claims_so_they_are_not_repeated():
    tree = small_tree()
    tree = mark_step(tree, "s1", StepStatus.RUNNING)
    tree = mark_step(
        tree, "s1", StepStatus.DONE, result_summary_id="f-1", caveat="investigator stopped early"
    )
    findings = [FindingRef(id="f-1", claim="late deliveries lower the average score by 1.7")]
    m = model(draft_json(1))
    Planner(m).plan(
        PlannerInput(
            objective="o",
            findings=findings,
            previous=tree,
            replan_reason="step s3 failed",
        )
    )
    user = str(m.prompts[0][-1].content)
    assert "Already answered by a finished step" in user
    assert "- s1 (h1): late deliveries lower the average score by 1.7" in user
    assert "Do not plan again a step that is done with a finding." in user
    msgs = build_messages(
        objective="o",
        metrics_text="",
        schema_slice="",
        findings=findings,
        previous=tree,
        replan_reason="step s3 failed",
        max_steps=6,
        max_hypotheses=3,
    )
    assert msgs[-1].content == m.prompts[0][-1].content  # legacy and Context Builder agree


def test_replan_that_repeats_a_recorded_finding_gets_one_revision() -> None:
    from dataworker.orchestrator.state import FindingRef

    repo = InMemoryPlanRepository()
    first = json.loads(draft_json(1).removeprefix("```json\n").removesuffix("\n```"))
    first["hypotheses"][0]["statement"] = "Cancellation rates differ by product category"
    again = json.loads(json.dumps(first))
    again["hypotheses"][0]["statement"] = "Seller state explains late deliveries"
    m = model(draft_json(2), json.dumps(first), json.dumps(again))
    node = make_plan_node(Planner(m), repo, run_id="r1")
    node(GraphState(objective="why?"))
    found = [FindingRef(id="f-1", claim="Supported: cancellation rates vary across categories")]
    node(GraphState(objective="why?", verdict=Verdict.REPLAN, findings=found))
    cur = repo.get_current("r1")
    assert cur is not None and "Seller state" in cur.hypotheses[0].statement
    assert len(m.prompts) == 3 and "repeats what finding f-1" in str(m.prompts[2][1].content)


def test_planner_prompt_lists_statistics_tools_and_allows_models() -> None:
    from dataworker.planning.prompts import STATS_TOOLS, system_prompt

    text = system_prompt(6, 3)
    assert "no modelling" not in text.lower() and "logistic_regression" in text
    assert all(t in text for t in STATS_TOOLS)


def test_prompt_stats_tools_exist_in_the_registry() -> None:
    from dataworker.orchestrator.phases import Phase
    from dataworker.planning.prompts import STATS_TOOLS
    from dataworker.tools import Agent
    from tests.tools.toolset_env import Toolset

    names = {s.name for s in Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)}
    assert set(STATS_TOOLS) <= names


def test_planner_prompt_prefers_the_simplest_query_and_forbids_hand_built_statistics() -> None:
    """plan-v4: b11_1 asked for 'linear_regression with controls' and an interaction model for a
    'does it differ by category' question and the investigator could not run them."""
    from dataworker.planning.prompts import PROMPT_VERSION, system_prompt

    text = " ".join(system_prompt(6, 3).split())
    assert PROMPT_VERSION == "plan-v4"
    assert "simplest query" in text and "quantify the effect" in text
    assert "control or adjust" in text and "ONE predictor and no controls" in text
    assert "one SQL aggregate per group" in text and "compare_means_summary" in text
    assert "never ask the investigator to build sufficient statistics" in text
