from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from dataworker.db.models import EventType
from dataworker.events import RunCancelled
from dataworker.investigator import PROMPT_VERSION, StopReason, estimate_tokens
from dataworker.tools import Phase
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


def test_happy_path_explore_query_record_finding_final(env: Env) -> None:
    model = script_model(
        ai(call("list_tables", {}, "c0")),
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(text="Done: orders are present."),
    )
    result = env.investigator(model).run("Why?", run_id=RUN)

    assert result.stop_reason is StopReason.FINAL_ANSWER and result.stop_reason.completed
    assert result.final_answer == "Done: orders are present."
    assert (
        result.steps == 4
        and result.tokens_used == 4 * 15
        and result.prompt_version == PROMPT_VERSION
    )
    [ref] = result.findings
    [stored] = env.ledger.list(RUN)
    assert ref.id == stored.id and ref.claim == stored.claim
    assert stored.caveat == "Four sample rows only." and stored.confidence == "medium"
    assert len(stored.evidence_artifact_ids) == 1
    assert env.store.read_provenance(stored.evidence_artifact_ids[0]).query_id.startswith(RUN)

    events = env.sink.list_events(RUN)
    types = [e.event_type for e in events]
    assert types.count(EventType.LLM_CALL) == 4
    assert types.count(EventType.TOOL_CALL) == 3 and types.count(EventType.TOOL_RESULT) == 3
    nodes = [e.node for e in events if e.event_type is EventType.NODE_START]
    assert nodes == ["investigator.model", "investigator.tools"] * 3 + ["investigator.model"]
    # the model got a system prompt first and the user task next
    first = model.seen[0]
    assert first[0].type == "system" and first[1].content == "Why?"


def test_model_is_only_bound_to_visible_tools(env: Env) -> None:
    model = script_model(ai(text="nothing to do"))
    env.investigator(model, phase=Phase.EXECUTE).run("t", run_id=RUN)
    [bound] = model.bound_history
    assert bound == [
        "describe_schema",
        "execute_sql",
        "list_tables",
        "record_finding",
        "sample_table",
    ]
    assert "plan_only_tool" not in bound


def test_stops_when_model_makes_no_tool_call(env: Env) -> None:
    model = script_model(ai(text="I can answer without data."))
    result = env.investigator(model).run("t", run_id=RUN)
    # a stop with nothing recorded is no success (it used to count as `final_answer`)
    assert result.stop_reason is StopReason.NO_FINDING and not result.stop_reason.completed
    assert result.steps == 1 and result.findings == []


def test_stops_at_step_cap(env: Env) -> None:
    model = script_model(*[ai(call("list_tables", {}, f"c{i}")) for i in range(3)])
    result = env.investigator(model, max_steps=3).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.STEP_CAP and not result.stop_reason.completed
    assert result.steps == 3 and model.script == []  # no 4th call


def test_stops_at_token_budget(env: Env) -> None:
    model = script_model(*[ai(call("list_tables", {}, f"c{i}")) for i in range(5)])
    result = env.investigator(model, max_tokens=30).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.TOKEN_BUDGET and result.steps == 2


def test_stops_after_n_consecutive_tool_errors(env: Env) -> None:
    model = script_model(*[ai(call("nope", {}, f"c{i}")) for i in range(5)])
    result = env.investigator(model, max_consecutive_tool_errors=3).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.TOOL_ERRORS
    assert result.steps == 3 and result.tool_errors == 3


def test_a_success_resets_the_consecutive_error_count(env: Env) -> None:
    bad = lambda i: ai(call("nope", {}, f"b{i}"))  # noqa: E731
    model = script_model(
        bad(1), bad(2), ai(call("list_tables", {}, "ok")), bad(3), bad(4), ai(text="end")
    )
    result = env.investigator(model, max_consecutive_tool_errors=3).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and result.tool_errors == 4


def test_illegal_tool_call_is_rejected_and_the_model_recovers(env: Env) -> None:
    model = script_model(
        ai(call("plan_only_tool", {"text": "x"}, "c1")),  # exists, not allowed for this agent/phase
        ai(call("drop_all_tables", {}, "c2")),  # does not exist
        ai(call("list_tables", {}, "c3")),
        ai(text="recovered"),
    )
    result = env.investigator(model).run("t", run_id=RUN)
    assert result.stop_reason is StopReason.NO_FINDING and result.tool_errors == 2

    third_call = model.seen[2]
    errs = [json.loads(str(m.content)) for m in third_call if isinstance(m, ToolMessage)]
    assert [e["code"] for e in errs] == ["not_allowed", "unknown_tool"]
    assert all("Tools you can use now" in e["hint"] for e in errs)
    assert "plan_only_tool" not in errs[0]["hint"]
    assert env.runs.get(RUN).calls_by_tool["plan_only_tool"] == 0  # the handler never ran


def test_malformed_tool_call_gets_an_error_message_not_a_protocol_violation(env: Env) -> None:
    bad = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "execute_sql",
                "args": "{not json",
                "id": "bad1",
                "error": "x",
                "type": "invalid_tool_call",
            }
        ],
    )
    model = script_model(bad, ai(text="ok"))
    result = env.investigator(model).run("t", run_id=RUN)
    assert result.tool_errors == 1 and result.stop_reason is StopReason.NO_FINDING
    [msg] = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert msg.tool_call_id == "bad1" and msg.status == "error"
    assert json.loads(str(msg.content))["code"] == "invalid_arguments"


def test_tool_messages_hold_summary_head_and_artifact_never_raw_rows(env: Env) -> None:
    model = script_model(ai(call("execute_sql", SQL_ARGS, "c1")), ai(text="end"))
    env.investigator(model).run("t", run_id=RUN)
    body = tool_json(model.seen[1])
    data = body["data"]
    assert data["artifact_id"].startswith("art-") and data["summary"]["row_count"] == 4
    assert len(data["head"]) == 2  # head_rows=2 of 4 rows; the artifact has the rest
    content = str(model.seen[1][-1].content)
    assert data["head"] == [[1, "a"], [2, "b"]]
    assert '[3,"c"]' not in content and '[4,"d"]' not in content  # rows beyond the head
    assert len(content.encode()) <= env.gateway.max_result_bytes
    assert env.store.read_table(data["artifact_id"]).height == 4


def test_tool_message_content_never_exceeds_the_cap(tmp_path) -> None:
    small = Env(tmp_path, max_result_bytes=700)
    model = script_model(ai(call("execute_sql", SQL_ARGS, "c1")), ai(text="end"))
    small.investigator(model).run("t", run_id=RUN)
    msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert msgs and all(len(str(m.content).encode()) <= 700 for m in msgs)
    assert tool_json(model.seen[1])["truncated"] is True  # cut, and says so


def test_made_up_evidence_id_is_rejected_with_an_actionable_error(env: Env) -> None:
    fake = {
        "claim": "Revenue fell 12 percent in March.",
        "evidence_artifact_ids": ["art-0123456789abcdef0123"],
        "confidence": "high",
    }
    model = script_model(ai(call("record_finding", fake, "c1")), ai(text="end"))
    result = env.investigator(model).run("t", run_id=RUN)
    err = tool_json(model.seen[1])
    assert err["ok"] is False and err["code"] == "unknown_evidence" and err["repairable"]
    assert "does not exist" in err["message"] and "execute_sql" in err["hint"]
    assert result.findings == [] and env.ledger.list(RUN) == []


def test_evidence_from_another_run_or_with_a_bad_format_is_rejected(env: Env) -> None:
    other = env.gateway.call(
        "investigator", Phase.EXECUTE, "execute_sql", SQL_ARGS, env.runs.get("run-other")
    )
    foreign = other.artifact_ids[0]  # type: ignore[union-attr]
    model = script_model(
        ai(call("record_finding", _args([foreign]), "c1")),
        ai(call("record_finding", _args(["../../etc/passwd"]), "c2")),
        ai(text="end"),
    )
    result = env.investigator(model).run("t", run_id=RUN)
    first, second = (
        json.loads(str(m.content)) for m in model.seen[2] if isinstance(m, ToolMessage)
    )
    assert "belongs to another run" in first["message"]
    assert second["code"] == "unknown_evidence"
    assert result.findings == []


def _args(ids: list[str]) -> dict[str, object]:
    return {"claim": "Something is true here.", "evidence_artifact_ids": ids, "confidence": "low"}


def test_overlong_claim_is_rejected_by_the_gateway(env: Env) -> None:
    long_claim = {**_args(["art-x"]), "claim": "x" * 301}
    model = script_model(ai(call("record_finding", long_claim, "c1")), ai(text="end"))
    env.investigator(model).run("t", run_id=RUN)
    assert tool_json(model.seen[1])["code"] == "invalid_arguments"


def test_replayed_record_finding_call_is_stored_once(env: Env) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")), cite_last_artifact(), ai(text="end")
    )
    env.investigator(model).run("t", run_id=RUN)
    [first] = env.ledger.list(RUN)
    # same run + same tool call id + same arguments (a replay after a crash) is the same finding
    again = env.gateway.call(
        "investigator",
        Phase.EXECUTE,
        "record_finding",
        {
            "claim": "Orders are all present in the table.",
            "evidence_artifact_ids": first.evidence_artifact_ids,
            "caveat": "Four sample rows only.",
            "confidence": "medium",
        },
        env.runs.get(RUN),
        call_id="c2",
    )
    assert again.data["finding_id"] == first.id and again.data["recorded"] is False  # type: ignore[union-attr]
    assert len(env.ledger.list(RUN)) == 1


def test_old_tool_results_are_compacted_in_the_loop(env: Env) -> None:
    model = script_model(*[ai(call("list_tables", {}, f"c{i}")) for i in range(4)], ai(text="end"))
    inv = env.investigator(
        model,
        compaction_budget_tokens=60,
        keep_last_messages=2,
        max_steps=10,
        compaction_enforce_budget=False,  # the verbatim tail may exceed the budget
    )
    out = inv.graph.invoke(
        {"messages": ["task"]},
        {"configurable": {"thread_id": RUN}},
    )
    last_call = model.seen[-1]
    tool_msgs = [m for m in last_call if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 4
    assert all(str(m.content).startswith("[digest] ") for m in tool_msgs[:-1])
    assert not str(tool_msgs[-1].content).startswith("[digest]")  # inside the last K messages
    # and the stored state shrank too, not only the view sent to the model
    stored = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert sum(str(m.content).startswith("[digest] ") for m in stored) >= 3


def test_cancel_stops_at_the_next_node_boundary(env: Env) -> None:
    cancelled = {"on": False}

    def cancel_check(run_id: str) -> bool:
        return cancelled["on"] and run_id == RUN

    model = script_model(
        ai(call("list_tables", {}, "c1")),
        ai(call("list_tables", {}, "c2")),
        ai(call("list_tables", {}, "c3")),
        on_call=lambda n: cancelled.update(on=n == 2),
    )
    with pytest.raises(RunCancelled):
        env.investigator(model, cancel_check=cancel_check).run("t", run_id=RUN)
    assert len(model.seen) == 2  # the second reply was produced, its tools never ran
    assert env.runs.get(RUN).calls_by_tool["list_tables"] == 1


def test_context_built_event_is_emitted_when_history_is_compacted(env: Env) -> None:
    model = script_model(*[ai(call("list_tables", {}, f"c{i}")) for i in range(4)], ai(text="end"))
    inv = env.investigator(model, compaction_budget_tokens=60, keep_last_messages=2, max_steps=10)
    inv.graph.invoke({"messages": ["task"]}, {"configurable": {"thread_id": RUN}})
    built = [
        e.payload
        for e in env.sink.list_events(RUN)
        if isinstance(e.payload, dict) and e.payload.get("kind") == "context_built"
    ]
    assert built and all(p["source"] == "history" and p["agent"] for p in built)
    assert built[-1]["budget"] == 60 and built[-1]["original_tokens"] > 0
    assert "tool_messages" in built[-1]["compacted"] and built[-1]["digested_tool_calls"]


def test_the_history_budget_holds_even_when_the_verbatim_tail_is_large(env: Env) -> None:
    """Regression: an event read `8284/6000 tokens, 0 truncated`: the last messages were kept
    verbatim whatever their size, so the history never fit the budget it was reported against."""
    model = script_model(*[ai(call("list_tables", {}, f"c{i}")) for i in range(6)], ai(text="end"))
    # a verbatim tail of 6 messages is far over this budget
    inv = env.investigator(model, compaction_budget_tokens=100, keep_last_messages=6, max_steps=10)
    inv.graph.invoke({"messages": ["task"]}, {"configurable": {"thread_id": RUN}})
    built = [
        e.payload
        for e in env.sink.list_events(RUN)
        if isinstance(e.payload, dict) and e.payload.get("kind") == "context_built"
    ]
    assert built
    for p in built:
        assert p["total_tokens"] <= p["budget"] == 100 and p["over_budget"] is False
        assert p["truncated"]  # something was cut, and the event says so
    assert any(p["forced_digests"] for p in built)
    for sent in model.seen:  # what the model got was bounded too
        assert estimate_tokens([m for m in sent if not isinstance(m, SystemMessage)]) <= 100
