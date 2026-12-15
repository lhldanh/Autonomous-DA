from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from dataworker.cli import render_trace
from dataworker.cli.trace import run_outcome
from dataworker.db.models import EventType
from dataworker.events import EventRecord, InMemoryEventSink

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def ev(seq: int, t: EventType, node: str | None, ms: int = 0, **kw: Any) -> EventRecord:
    payload = kw.pop("payload", {})
    return EventRecord(
        run_id="r1",
        seq=seq,
        ts=T0 + timedelta(milliseconds=ms),
        event_type=t,
        node=node,
        payload=payload,
        **kw,
    )


def sample() -> list[EventRecord]:
    return [
        ev(1, EventType.NODE_START, "execute", 0),
        ev(
            2,
            EventType.LLM_CALL,
            "text2sql",
            100,
            payload={"model": "m1"},
            input_tokens=120,
            output_tokens=30,
            duration_ms=800,
        ),
        ev(
            3,
            EventType.TOOL_CALL,
            "execute",
            900,
            payload={"tool": "run_sql", "step_id": "r1.s1", "attempt": 1, "sql": "SELECT\n  1"},
        ),
        ev(
            4,
            EventType.TOOL_RESULT,
            "execute",
            950,
            duration_ms=50,
            payload={
                "tool": "run_sql",
                "step_id": "r1.s1",
                "attempt": 1,
                "status": "error",
                "error_code": "validation_failed",
                "message": "unknown column x",
            },
        ),
        ev(5, EventType.ERROR, "execute", 1500, payload={"error_type": "Boom", "message": "bad"}),
        ev(6, EventType.NODE_END, "execute", 2600, duration_ms=2600),
    ]


def test_timeline_columns_and_details():
    text = render_trace(sample())
    lines = text.splitlines()

    assert lines[0].startswith("Run r1: failed, 6 events, 2.6s, 1 llm calls (150 tokens), 1 errors")
    assert lines[2].split() == ["SEQ", "T+", "PHASE", "NODE", "EVENT", "DUR", "STATUS", "DETAIL"]
    body = "\n".join(lines[3:])
    assert "m1 120 in / 30 out tokens" in body and "800ms" in body
    assert "run_sql r1.s1 try 1: SELECT 1" in body  # SQL collapsed to one line
    assert "run_sql validation_failed: unknown column x" in body
    assert "Boom: bad" in body and "2.6s" in body
    llm_row = next(row for row in lines[3:] if " llm " in row)
    assert llm_row.split()[2] == "execute"  # phase column carries the enclosing phase


def test_empty_and_outcomes():
    assert render_trace([]) == "(no events)"
    assert run_outcome([ev(1, EventType.NODE_START, "plan")]) == "incomplete"
    done = ev(
        2,
        EventType.TOOL_RESULT,
        "pipeline",
        payload={"kind": "final_report", "report_kind": "partial"},
    )
    assert run_outcome([done]) == "partial"
    assert run_outcome([ev(1, EventType.CANCELLED, None)]) == "cancelled"


def test_payloads_are_redacted_again_and_only_shown_when_verbose():
    sink = InMemoryEventSink(redactor=lambda v: v)
    secret = "sk-abcdefghijklmnop1234"
    sink.emit(
        "r1",
        EventType.TOOL_CALL,
        node="execute",
        payload={"tool": "x", "api_key": secret, "input": f"use {secret}"},
    )
    events = sink.list_events("r1")

    plain = render_trace(events)
    verbose = render_trace(events, verbose=True)

    assert secret not in plain and secret not in verbose
    assert "payload:" not in plain and "payload:" in verbose and "[REDACTED]" in verbose


def test_truncated_payload_is_flagged():
    e = ev(
        1, EventType.TOOL_RESULT, "execute", payload={"_truncated": True}, payload_truncated=True
    )
    assert "[payload truncated]" in render_trace([e])


def test_kind_events_and_unknown_kinds():
    events = [
        ev(
            1,
            EventType.TOOL_RESULT,
            "plan",
            payload={
                "kind": "plan_saved",
                "rev": 2,
                "steps": 3,
                "replan": {"trigger": "step_failed"},
            },
        ),
        ev(
            2,
            EventType.TOOL_RESULT,
            "repair",
            payload={"kind": "repair_escalated", "reason": "gave up"},
        ),
        ev(3, EventType.TOOL_RESULT, "x", payload={"kind": "brand_new", "a": 1}),
    ]
    text = render_trace(events)
    assert "plan rev 2: 3 steps (replan: step_failed)" in text
    assert "repair gave up: gave up" in text
    assert 'brand_new {"a": 1}' in text
