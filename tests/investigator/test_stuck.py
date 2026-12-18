"""Stuck detection (`InvestigatorConfig.stuck_detection`): the detectors, the escalation ladder,
the inconclusive outcome and equivalence with the flag off. Scripted fake models only."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from dataworker.agents.lifecycle import status_for
from dataworker.db.models import AgentStatus, EventType
from dataworker.investigator import InvestigatorConfig, StopReason
from dataworker.investigator import stuck as st
from dataworker.investigator.execute_node import to_node_result
from dataworker.investigator.ledger import Finding
from dataworker.investigator.state import InvestigatorResult
from dataworker.orchestrator import GraphState
from dataworker.orchestrator.agent import OrchestratorAgent
from dataworker.orchestrator.fanout import SYNTHETIC_AGENT, AgentContext
from dataworker.pipeline.config import PipelineConfig
from dataworker.tools import Phase
from tests.investigator.conftest import RUN, SQL_ARGS, Env, ai, call, script_model
from tests.orchestrator.test_fanout import RUN as FAN_RUN
from tests.orchestrator.test_fanout import Harness
from tests.tools.helpers import EchoArgs, EchoResult, make_spec

KW: dict[str, Any] = {
    "repeat_n": 3,
    "error_n": 2,
    "no_progress_k": 4,
    "oscillation_len": 4,
}


# -- helpers ------------------------------------------------------------------------------------
def ok_body(rows: int = 3, tag: str = "x", artifact: str = "art-" + "a" * 20) -> str:
    return json.dumps(
        {
            "ok": True,
            "data": {"summary": {"row_count": rows}, "head": [[tag]], "artifact_id": artifact},
            "artifact_ids": [artifact],
        }
    )


def err_body(code: str = "bad_sql") -> str:
    return json.dumps({"ok": False, "code": code, "message": "nope"})


class Feed:
    """Builds the log the way the graph does, one call at a time."""

    def __init__(self) -> None:
        self.log: list[dict[str, Any]] = []
        self.n = 0

    def add(self, tool: str, args: dict[str, Any], body: str, *, ok: bool = True) -> Feed:
        self.n += 1
        cid = f"c{self.n}"
        msg = AIMessage(content="", tool_calls=[call(tool, args, cid)])
        res = ToolMessage(
            content=body, tool_call_id=cid, name=tool, status="success" if ok else "error"
        )
        self.log += st.records_from_round(msg, [res], self.log)
        return self

    def detect(self) -> st.Detection | None:
        return st.detect(self.log, **KW)


def sql(text: str) -> dict[str, Any]:
    return {"sql": text, "purpose": "look at the orders"}


# -- normalization ------------------------------------------------------------------------------
def test_sql_that_differs_only_in_whitespace_case_and_comments_normalizes_equal() -> None:
    a = "SELECT  status,count(*)\nFROM Orders   GROUP BY status;"
    b = "select status , count( * ) from orders /* again */ group by status"
    assert st.normalize_sql(a) == st.normalize_sql(b)
    assert st.call_signature("execute_sql", sql(a)) == st.call_signature("execute_sql", sql(b))


def test_json_key_order_and_the_purpose_text_do_not_make_a_different_call() -> None:
    one = {"table": "Orders", "limit": 5, "purpose": "peek"}
    two = {"purpose": "take another look", "limit": 5, "table": "orders"}
    assert st.call_signature("sample_table", one) == st.call_signature("sample_table", two)


def test_a_different_filter_is_a_different_call() -> None:
    a = st.call_signature("execute_sql", sql("SELECT * FROM orders WHERE status = 'a'"))
    b = st.call_signature("execute_sql", sql("SELECT * FROM orders WHERE status = 'b'"))
    assert a != b


# -- detectors: repeat --------------------------------------------------------------------------
def test_repeat_fires_on_three_normalized_identical_calls_with_the_same_result() -> None:
    f = Feed()
    for text in ("SELECT * FROM orders", "select *  from ORDERS;", "SELECT *\nFROM orders"):
        f.add("execute_sql", sql(text), ok_body(artifact=f"art-{f.n:020d}"))
    det = f.detect()
    assert det is not None and det.detector == st.DETECTOR_REPEAT
    assert det.tool == "execute_sql" and det.evidence == ("c1", "c2", "c3")


def test_repeat_does_not_fire_when_the_result_changed_between_the_calls() -> None:
    f = Feed()
    for i in range(4):  # the same call, but the data moved under it each time
        f.add("execute_sql", sql("SELECT count(*) FROM orders"), ok_body(rows=i + 1))
    assert f.detect() is None


def test_repeat_needs_the_full_count() -> None:
    f = Feed().add("execute_sql", sql("SELECT 1"), ok_body())
    f.add("execute_sql", sql("SELECT 1"), ok_body())
    assert f.detect() is None


# -- detectors: errors --------------------------------------------------------------------------
def test_error_loop_fires_on_the_same_error_class_without_a_success_between() -> None:
    f = Feed()
    f.add("execute_sql", sql("SELECT a FROM orders"), err_body(), ok=False)
    f.add("execute_sql", sql("SELECT b FROM orders"), err_body(), ok=False)
    det = f.detect()
    assert det is not None and det.detector == st.DETECTOR_ERRORS
    assert det.evidence == ("c1", "c2")


def test_error_loop_ignores_different_classes_and_resets_on_success() -> None:
    f = Feed()
    f.add("execute_sql", sql("SELECT a FROM orders"), err_body("bad_sql"), ok=False)
    f.add("execute_sql", sql("SELECT b FROM orders"), err_body("timeout"), ok=False)
    assert f.detect() is None
    g = Feed()
    g.add("execute_sql", sql("SELECT a FROM orders"), err_body(), ok=False)
    g.add("list_tables", {}, ok_body(tag="t"))
    g.add("execute_sql", sql("SELECT b FROM orders"), err_body(), ok=False)
    assert g.detect() is None


# -- detectors: oscillation ---------------------------------------------------------------------
def test_oscillation_fires_on_a_b_a_b_with_unchanged_results() -> None:
    f = Feed()
    for i in range(4):
        a = i % 2 == 0
        f.add(
            "execute_sql",
            sql("SELECT 1" if a else "SELECT 2"),
            ok_body(tag="a" if a else "b"),
        )
    det = f.detect()
    assert det is not None and det.detector == st.DETECTOR_OSCILLATION
    assert det.evidence == ("c1", "c2", "c3", "c4")


def test_oscillation_needs_a_strict_alternation_of_unchanged_states() -> None:
    f = Feed()
    for q, tag in (("SELECT 1", "a"), ("SELECT 2", "b"), ("SELECT 1", "a"), ("SELECT 3", "c")):
        f.add("execute_sql", sql(q), ok_body(tag=tag))
    assert f.detect() is None
    g = Feed()  # A, B, A, B but the data behind A moved: legitimate
    for q, tag in (("SELECT 1", "a"), ("SELECT 2", "b"), ("SELECT 1", "a2"), ("SELECT 2", "b")):
        g.add("execute_sql", sql(q), ok_body(tag=tag))
    assert g.detect() is None


# -- detectors: no progress ---------------------------------------------------------------------
def test_no_progress_fires_when_four_different_calls_add_nothing_new() -> None:
    f = Feed().add("list_tables", {}, ok_body(tag="first"))
    for i in range(5):  # different queries, same content: the first is news, the rest is not
        f.add("execute_sql", sql(f"SELECT {i} FROM orders"), ok_body(tag="same"))
    det = f.detect()
    assert det is not None and det.detector == st.DETECTOR_NO_PROGRESS


def test_no_progress_is_quiet_while_results_are_new_or_a_finding_is_recorded() -> None:
    f = Feed()
    for i in range(6):
        f.add("execute_sql", sql(f"SELECT {i} FROM orders"), ok_body(tag=f"t{i}"))
    assert f.detect() is None
    g = Feed().add("list_tables", {}, ok_body(tag="first"))
    g.add("execute_sql", sql("SELECT 1"), ok_body(tag="same"))
    g.add("execute_sql", sql("SELECT 2"), ok_body(tag="same"))
    g.add("record_finding", {"claim": "c"}, json.dumps({"ok": True, "data": {"finding_id": "f"}}))
    g.add("execute_sql", sql("SELECT 3"), ok_body(tag="same"))
    assert g.detect() is None


# -- the graph: ladder, hint, narrowing, stop ---------------------------------------------------
def loop_model(n: int) -> Any:
    return script_model(*[ai(call("execute_sql", SQL_ARGS, f"c{i}")) for i in range(n)])


def stuck_events(env: Env) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in env.sink.list_events(RUN)
        if e.event_type is EventType.TOOL_RESULT
        and isinstance(e.payload, dict)
        and e.payload.get("kind") == st.EVENT_STUCK
    ]


def test_ladder_escalates_in_order_and_rung_three_stops_as_stuck(env: Env) -> None:
    model = loop_model(8)
    result = env.investigator(model, stuck_detection=True, max_steps=12).run("t", run_id=RUN)

    events = stuck_events(env)
    assert [e["rung"] for e in events] == [1, 2, 3]
    assert {e["detector"] for e in events} == {st.DETECTOR_REPEAT}
    assert events[0]["evidence"] == ["c0", "c1", "c2"]
    assert events[1]["narrowed_tools"] == ["execute_sql"] and events[2]["narrowed_tools"] == []

    assert result.stop_reason is StopReason.STUCK and not result.stop_reason.completed
    assert result.steps == 5  # three calls to fire rung 1, one more per rung
    assert result.final_answer is None and result.findings == []
    assert "repeat" in (result.stuck_caveat or "") and "execute_sql" in (result.stuck_caveat or "")
    assert len(result.stuck_caveat or "") <= 300
    assert st.STUCK.get(RUN, "") is None  # cleared when the investigation ended

    # rung 1: the corrective hint reaches the model (merged into the system prompt, once)
    assert "stuck" not in str(model.seen[3][0].content).lower().split("tool use")[0]
    first_hint = next(
        i for i, seen in enumerate(model.seen) if "appear to be stuck" in str(seen[0])
    )
    assert first_hint == 3
    sys_msgs = [m for m in model.seen[4] if isinstance(m, SystemMessage)]
    assert len(sys_msgs) == 1 and str(sys_msgs[0].content).count("appear to be stuck") == 1
    assert "execute_sql" in str(sys_msgs[0].content) and "Already tried" in str(sys_msgs[0].content)
    # rung 2: the next turn is bound without the repeating tool, never without record_finding
    assert "execute_sql" in model.bound_history[0]
    narrowed = model.bound_history[1]
    assert "execute_sql" not in narrowed and "record_finding" in narrowed
    assert len(model.bound_history) == 2  # and the tools come back after that one turn


def test_rung_three_maps_to_budget_exhausted_and_an_inconclusive_caveat(env: Env) -> None:
    result = env.investigator(loop_model(8), stuck_detection=True).run("t", run_id=RUN)
    assert status_for(result) is AgentStatus.BUDGET_EXHAUSTED
    node = to_node_result(GraphState(plan_step_ids=["s1"]), result)
    assert node.done_step_ids == [] and node.findings == []
    assert "stopped early: stuck" in node.errors[0] and "Tried:" in node.errors[0]


def test_an_investigator_that_changes_course_after_the_hint_finishes_normally(env: Env) -> None:
    model = script_model(
        *[ai(call("execute_sql", SQL_ARGS, f"c{i}")) for i in range(3)],
        ai(call("list_tables", {}, "c3")),
        ai(text="Answered differently."),
    )
    result = env.investigator(model, stuck_detection=True).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and result.stuck_caveat is None
    assert [e["rung"] for e in stuck_events(env)] == [1]


def test_a_repeated_call_after_the_data_changed_is_not_stuck(env: Env) -> None:
    counter = {"n": 0}

    def handler(args: EchoArgs, ctx: Any) -> EchoResult:
        counter["n"] += 1  # a source that moves under the investigator
        return EchoResult(text=f"v{counter['n']}", rows=counter["n"])

    env.registry.register(make_spec("probe", phases=frozenset({Phase.EXECUTE}), handler=handler))
    model = script_model(*[ai(call("probe", {"text": "x"}, f"c{i}")) for i in range(5)])
    result = env.investigator(model, stuck_detection=True, max_steps=5).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.STEP_CAP and stuck_events(env) == []


def test_a_repeated_error_loop_hints_before_the_error_cap(env: Env) -> None:
    bad = {"sql": "SELECT * FROM nope", "purpose": "look at a table"}
    model = script_model(
        ai(call("execute_sql", bad, "c0")),
        ai(call("execute_sql", {**bad, "sql": "select * from nope2"}, "c1")),
        ai(text="Cannot proceed."),
    )
    result = env.investigator(model, stuck_detection=True, max_consecutive_tool_errors=3).run(
        "t", run_id=RUN
    )
    [event] = stuck_events(env)
    assert event["detector"] == st.DETECTOR_ERRORS and event["rung"] == 1
    assert result.stop_reason is StopReason.NO_FINDING  # it stopped for good, with no finding


def test_hard_caps_win_over_the_ladder(env: Env) -> None:
    result = env.investigator(loop_model(8), stuck_detection=True, max_steps=3).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.STEP_CAP and result.stuck_caveat is None


def test_thresholds_are_configurable(env: Env) -> None:
    model = loop_model(8)
    result = env.investigator(model, stuck_detection=True, stuck_repeat_n=2).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.STUCK and result.steps == 4


# -- flag off -----------------------------------------------------------------------------------
def run_off(env: Env, **cfg: Any) -> tuple[InvestigatorResult, list[Any], list[Any]]:
    model = loop_model(5)
    result = env.investigator(model, max_steps=5, **cfg).run("t", run_id=RUN)
    kinds = [(e.event_type, e.node, e.payload) for e in env.sink.list_events(RUN)]
    return (
        result,
        [[(m.type, str(m.content)) for m in s if m.type != "tool"] for s in model.seen],
        kinds,
    )


def test_flag_off_is_the_old_loop_exactly(tmp_path: Any) -> None:
    default = run_off(Env(tmp_path / "a"))
    explicit = run_off(Env(tmp_path / "b"), stuck_detection=False)
    result, seen, kinds = default
    assert result.stop_reason is StopReason.STEP_CAP and result.stuck_caveat is None
    assert (result.model_dump(), seen) == (explicit[0].model_dump(), explicit[1])
    assert len(kinds) == len(explicit[2])
    assert not any(isinstance(p, dict) and p.get("kind") == st.EVENT_STUCK for _, _, p in kinds)
    assert st.STUCK.get(RUN, "") is None


def test_config_defaults_are_off() -> None:
    assert InvestigatorConfig().stuck_detection is False
    assert PipelineConfig().stuck_detection is False


def test_pipeline_flag_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_STUCK_DETECTION", "1")
    assert PipelineConfig().stuck_detection is True


# -- orchestrator status line -------------------------------------------------------------------
def fake_session(*agents: tuple[str, str]) -> Any:
    handles = [
        SimpleNamespace(name=name, ticket=SimpleNamespace(agent_id=agent)) for name, agent in agents
    ]
    return SimpleNamespace(active=lambda: handles, fan=SimpleNamespace(run_id=RUN))


def test_status_block_counts_running_investigators_flagged_stuck() -> None:
    session = fake_session(("inv1", "ar1"), ("inv2", "ar2"))
    assert OrchestratorAgent._stuck_status(session) is None  # nothing flagged: no line at all
    st.STUCK.mark(RUN, "ar2", st.DETECTOR_REPEAT, 1)
    try:
        line = OrchestratorAgent._stuck_status(session)
        assert line is not None and line.startswith("Stuck: 1 investigator(s)")
        assert "inv2" in line and "inv1" not in line and "\n" not in line
    finally:
        st.STUCK.clear(RUN, "ar2")
    assert OrchestratorAgent._stuck_status(session) is None


# -- fan-out: an inconclusive finding with the stuck caveat -------------------------------------
def test_fanout_records_an_inconclusive_finding_that_states_the_stuck_pattern() -> None:
    caveat = "Stopped as stuck (repeat): the same execute_sql call was made 5 times. Tried: x"

    def runner(brief: Any, ctx: AgentContext) -> InvestigatorResult:
        return InvestigatorResult(
            stop_reason=StopReason.STUCK,
            steps=5,
            tokens_used=50,
            stuck_caveat=caveat,
            prompt_version="test",
        )

    h = Harness(("s1",), runner)
    result = h.fan.execute(h.state())
    assert result.done_step_ids == [] and result.findings == []
    [synthetic] = [f for f in h.ledger.list(FAN_RUN) if f.agent == SYNTHETIC_AGENT]
    assert isinstance(synthetic, Finding) and synthetic.status == "inconclusive"
    assert synthetic.evidence_artifact_ids == [] and "stuck (repeat)" in (synthetic.caveat or "")
    [agent] = h.investigators()
    assert agent.status is AgentStatus.BUDGET_EXHAUSTED
