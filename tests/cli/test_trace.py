from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from dataworker.cli import render_trace
from dataworker.cli.trace import describe, run_outcome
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


def _kind(kind: str, **payload: Any) -> EventRecord:
    return ev(1, EventType.TOOL_RESULT, "x", payload={"kind": kind, **payload})


# (payload kind, payload, golden (detail, status)); the payloads follow what the emitters send
GOLDEN: list[tuple[str, dict[str, Any], tuple[str, str]]] = [
    (
        "orchestrator_started",
        {"max_turns": 12, "tools": ["spawn_investigation"]},
        ("orchestrator started: up to 12 turns", ""),
    ),
    (
        "orchestrator_decision",
        {
            "turn": 2,
            "tool": "spawn_investigation",
            "args": {"step_id": "s1"},
            "reason": "s1 has no dependencies",
            "ok": True,
        },
        (
            'orchestrator turn 2: spawn_investigation {"step_id": "s1"} - s1 has no dependencies',
            "ok",
        ),
    ),
    (
        "orchestrator_decision",
        {"turn": 3, "tool": "cancel_investigation", "ok": False, "code": "not_found"},
        ("orchestrator turn 3: cancel_investigation (refused: not_found)", "retry"),
    ),
    (
        "orchestrator_stopped",
        {"reason": "no_progress", "turns": 4, "spawned": 0, "fallback": True, "error": None},
        (
            "orchestrator stopped: no_progress after 4 turns, 0 spawned, "
            "deterministic scheduler takes over",
            "ok",
        ),
    ),
    (
        "investigator_cancelled",
        {
            "step_id": "s2",
            "reason": "replan",
            "started": True,
            "interrupted": [{"kind": "query", "target": "q1", "ok": True}],
            "abandoned": False,
        },
        ("investigator s2 cancelled: replan, interrupted 1 operation(s)", "cancel"),
    ),
    (
        "investigator_stuck",
        {
            "detector": "repeated_call",
            "rung": 2,
            "pattern": "same query 3 times",
            "narrowed_tools": ["execute_sql"],
        },
        (
            "investigator stuck (repeated_call, rung 2): same query 3 times; "
            "narrowed tools: execute_sql",
            "retry",
        ),
    ),
    (
        "repair_attempt",
        {"tool": "execute_python", "index": 1, "class": "runtime", "outcome": "failed"},
        ("repair attempt 1 [execute_python]: failed (runtime)", "retry"),
    ),
    (
        "context_built",
        {
            "agent": "planner",
            "total_tokens": 5200,
            "budget": 40000,
            "truncated": ["schema", "findings"],
        },
        ("context planner: 5200/40000 tokens, 2 truncated", ""),
    ),
    (
        "cost_budget",
        {"phase": "plan", "spent_usd": 0.0123, "max_usd": 0.5, "status": "ok"},
        ("cost after plan: $0.0123 of $0.5", ""),
    ),
    (
        "plan_critique",
        {"round": 1, "rev": 1, "verdict": "revise", "n_issues": 3},
        ("plan critique round 1 rev 1: revise, 3 issues", "replan"),
    ),
    (
        "replan_triggered",
        {"trigger": "step_failed", "reason": "s2 failed twice"},
        ("replan triggered: step_failed (s2 failed twice)", "replan"),
    ),
    (
        "verification_skipped",
        {"level": "report", "reason": "disabled by config"},
        ("verification skipped: report (disabled by config)", ""),
    ),
    (
        "memory_used",
        {"memories": [{"id": "m1", "key": "orders.status"}, {"id": "m2", "key": "fx.rate"}]},
        ("used 2 memories: orders.status, fx.rate", "ok"),
    ),
    (
        "synthesis_built",
        {"key_points": 3, "dropped_sentences": 1, "confidence": "medium", "tokens": 900},
        ("answer synthesized: 3 key points, 1 dropped, confidence medium, 900 tokens", "ok"),
    ),
    (
        "synthesis_fallback",
        {"reason": "invalid_reply: no JSON object found in the reply"},
        (
            "answer fell back to the findings: invalid_reply: no JSON object found in the reply",
            "retry",
        ),
    ),
    (
        "scratchpad_note",
        {"note": "orders.total is net"},
        ("scratchpad note: orders.total is net", ""),
    ),
    (
        "sql_cache_hit",
        {"coalesced": True, "artifact_id": "art_1"},
        ("sql cache hit (coalesced with an in-flight query), artifact art_1", "ok"),
    ),
    (
        "sql_cache_hit",
        {"coalesced": False, "artifact_id": "art_2"},
        ("sql cache hit (served from cache), artifact art_2", "ok"),
    ),
    (
        "tool_narrowing",
        {"k": 8, "allowed": 27, "selected": ["execute_sql", "record_finding"]},
        ("tools narrowed to 2 of 27 (k=8): execute_sql, record_finding", ""),
    ),
]


@pytest.mark.parametrize(("kind", "payload", "golden"), GOLDEN, ids=[g[0] for g in GOLDEN])
def test_new_event_kinds_render_one_readable_line(kind, payload, golden):
    event = _kind(kind, **payload)
    assert describe(event) == golden
    assert render_trace([event]).splitlines()[-1].endswith(golden[0])


def test_new_kinds_tolerate_missing_keys_and_unknown_kinds_stay_generic():
    for kind in {g[0] for g in GOLDEN} - {"repair_attempt"}:  # that one predates the table
        detail, _ = describe(_kind(kind))
        assert detail and "None" not in detail
    assert describe(_kind("brand_new", a=1)) == ('brand_new {"a": 1}', "")


def test_new_kind_payloads_are_redacted_before_rendering():
    secret = "sk-abcdefghijklmnop1234"
    event = _kind("orchestrator_decision", turn=1, tool="t", reason=f"use {secret}", ok=True)
    assert secret not in render_trace([event])


def test_error_event_without_a_message_is_never_blank() -> None:
    redacted = ev(
        1,
        EventType.ERROR,
        "investigator",
        payload={
            "code": "python_error",
            "tool": "execute_python",
            "message_chars": 1211,
        },
    )
    detail, status = describe(redacted)
    assert status == "ERROR"
    assert detail.startswith("python_error: ") and "withheld" in detail
    bare, _ = describe(ev(2, EventType.ERROR, "investigator", payload={"code": "x"}))
    assert bare == "x: no message recorded"
    plain, _ = describe(ev(3, EventType.ERROR, "n", payload={"error_type": "E", "message": "boom"}))
    assert plain == "E: boom"
