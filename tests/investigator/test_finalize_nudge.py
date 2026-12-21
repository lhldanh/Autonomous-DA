"""An investigator that stops calling tools without recording a finding gets one more turn to
record it; if it still has none, the investigation is `no_finding`, never a success."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from dataworker.investigator import StopReason, make_execute_node
from dataworker.investigator.state import (
    EVENT_FINALIZE_NUDGE,
    FINALIZE_NUDGE,
    NO_FINDING_CAVEAT,
)
from dataworker.orchestrator import GraphState
from tests.investigator.conftest import (
    RUN,
    SQL_ARGS,
    Env,
    ai,
    call,
    cite_last_artifact,
    script_model,
    tool_json,
)


def nudge_events(env: Env) -> list[dict]:
    return [
        e.payload
        for e in env.sink.list_events(RUN)
        if isinstance(e.payload, dict) and e.payload.get("kind") == EVENT_FINALIZE_NUDGE
    ]


def test_a_stop_without_a_finding_gets_one_nudge_and_can_then_record_one(env: Env) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        ai(text="The rollup looks fine."),  # stops with nothing recorded
        cite_last_artifact(),  # the nudge works: it records
        ai(text="Done."),
    )
    result = env.investigator(model, finalize_nudge=True).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.FINAL_ANSWER and len(result.findings) == 1
    # the nudge is a user-role message, not a system one, and it is the last thing the model saw
    nudged = model.seen[2]
    assert isinstance(nudged[-1], HumanMessage) and nudged[-1].content == FINALIZE_NUDGE
    assert [m.type for m in nudged].count("system") == 1
    [event] = nudge_events(env)
    assert event["agent"] == "investigator" and event["step"] == 2


def test_still_no_finding_after_the_nudge_is_no_finding_not_a_success(env: Env) -> None:
    model = script_model(
        ai(call("list_tables", {}, "c1")),
        ai(text="Nothing to record."),
        ai(text="Really nothing."),
    )
    result = env.investigator(model, finalize_nudge=True).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and not result.stop_reason.completed
    assert result.steps == 3 and result.final_answer == "Really nothing."
    assert len(nudge_events(env)) == 1  # bounded: one extra turn only


def test_an_explicit_inconclusive_finding_needs_no_nudge(env: Env) -> None:
    def record_inconclusive(messages: list[BaseMessage]) -> AIMessage:
        artifact = tool_json(messages)["data"]["artifact_id"]
        return ai(
            call(
                "record_finding",
                {
                    "claim": "The data cannot answer this.",
                    "evidence_artifact_ids": [artifact],
                    "status": "inconclusive",
                    "caveat": "Four sample rows only.",
                    "confidence": "low",
                },
                "c2",
            )
        )

    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")), record_inconclusive, ai(text="Inconclusive.")
    )
    result = env.investigator(model, finalize_nudge=True).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.FINAL_ANSWER and nudge_events(env) == []


def test_no_nudge_when_there_is_no_step_left_to_spend(env: Env) -> None:
    model = script_model(ai(text="nothing"))
    result = env.investigator(model, finalize_nudge=True, max_steps=1).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and nudge_events(env) == []


def test_nudge_off_still_does_not_count_a_stop_without_finding_as_success(env: Env) -> None:
    model = script_model(ai(text="nothing"))
    result = env.investigator(model, finalize_nudge=False).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and nudge_events(env) == []
    assert len(model.seen) == 1


def test_execute_node_reports_one_clear_reason(env: Env) -> None:
    model = script_model(ai(text="a"), ai(text="b"))
    node = make_execute_node(env.investigator(model, finalize_nudge=True), run_id=RUN)
    result = node(GraphState(objective="why?", plan_step_ids=["s1"]))
    assert result.errors == [NO_FINDING_CAVEAT] and result.done_step_ids == []
