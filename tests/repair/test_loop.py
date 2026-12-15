from __future__ import annotations

from typing import Any

import pytest

from dataworker.connectors import ErrorKind
from dataworker.db.models import EventType
from dataworker.events.sink import InMemoryEventSink
from dataworker.orchestrator.state import Verdict
from dataworker.repair import (
    AttemptOutcome,
    DefaultRepairPromptBuilder,
    FailureClass,
    RepairBudget,
    RepairLoop,
    TaskContext,
    extract_sql,
    normalize_sql,
    to_node_errors,
)
from tests.repair.conftest import (
    NoUsageModel,
    connector_error,
    rows_result,
    sql_reply,
)

GOOD = "SELECT order_id, status FROM orders"
TASK = TaskContext(question="list orders")
SCHEMA = "orders(order_id int, status string)"


def make_loop(
    make_executor: Any, handler: Any, model: Any, first: str, **kw: Any
) -> tuple[RepairLoop, Any]:
    ex, conn = make_executor(handler)
    return RepairLoop(lambda: first, ex, model=model, **kw), conn


def ok_handler(_sql: str):
    return rows_result([[1, "a"], [2, "b"]])


def test_first_attempt_success_makes_no_model_call(make_executor: Any, make_model: Any):
    model = make_model([])
    loop, _ = make_loop(make_executor, ok_handler, model, GOOD)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "ok" and out.result is not None and out.sql == GOOD
    assert [a.outcome for a in out.attempts] == [AttemptOutcome.SUCCESS]
    assert model.prompts == []


def test_success_on_second_attempt(make_executor: Any, make_model: Any):
    model = make_model(["SELECT order_id, status FROM orders"])
    loop, conn = make_loop(make_executor, ok_handler, model, "SELECT order_id, statu FROM orders")
    out = loop.run(TASK, SCHEMA)
    assert out.status == "ok" and out.sql == GOOD
    assert [a.failure_class for a in out.attempts] == [
        FailureClass.UNKNOWN_REFERENCE,
        FailureClass.OK,
    ]
    assert out.tokens_used == 15
    assert len(conn.sqls) == 1  # the invalid first attempt never reached the connector
    # the prompt carries error, SQL, schema slice, suggestion and the change instruction
    text = model.prompts[0][1].content
    assert "statu" in text and "orders(order_id int" in text and "status" in text
    assert "MUST change" in text and "list orders" in text
    n = to_node_errors(out)
    assert n.verdict is None and n.tokens_used == 15 and n.findings


def test_runtime_error_then_repair(make_executor: Any, make_model: Any):
    calls: list[str] = []

    def handler(sql: str):
        calls.append(sql)
        if len(calls) == 1:
            return connector_error(ErrorKind.INVALID_QUERY, "Cannot cast 'abc' to INT")
        return rows_result([[1, "a"]])

    model = make_model(["SELECT order_id, status FROM orders WHERE order_id > 0"])
    loop, _ = make_loop(make_executor, handler, model, GOOD)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "ok" and out.attempts[0].failure_class is FailureClass.SEMANTIC
    assert "Cannot cast" in model.prompts[0][1].content


def test_stops_on_repeated_sql_even_if_formatted_differently(make_executor: Any, make_model: Any):
    model = make_model(["select   order_id,\n status FROM  orders  where nope = 1"])
    first = "SELECT order_id, status FROM orders WHERE nope = 1"
    loop, _ = make_loop(make_executor, ok_handler, model, first, max_attempts=5)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and "repeated" in out.reason
    assert [a.outcome for a in out.attempts] == [AttemptOutcome.FAILED, AttemptOutcome.REPEATED]
    assert len(model.prompts) == 1  # stopped immediately, no further model calls


def test_multi_statement_is_repairable_syntax(make_executor: Any, make_model: Any):
    model = make_model([GOOD])
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT 1; DROP TABLE orders")
    out = loop.run(TASK, SCHEMA)
    assert out.attempts[0].failure_class is FailureClass.SYNTAX and out.status == "ok"
    assert len(model.prompts) == 1


@pytest.mark.parametrize("bad", ["DELETE FROM orders", "SELECT reflect('a','b')"])
def test_policy_error_stops_without_model_call(make_executor: Any, make_model: Any, bad: str):
    model = make_model([GOOD])
    loop, _ = make_loop(make_executor, ok_handler, model, bad)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and out.failure_class is FailureClass.POLICY
    assert model.prompts == [] and len(out.attempts) == 1
    assert to_node_errors(out).verdict is Verdict.REPLAN


def test_source_unavailable_escalates_without_model(make_executor: Any, make_model: Any):
    model = make_model([GOOD])
    h = lambda _s: connector_error(ErrorKind.SOURCE_UNAVAILABLE, "db down")  # noqa: E731
    loop, _ = make_loop(make_executor, h, model, GOOD)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and model.prompts == []
    assert to_node_errors(out).verdict is Verdict.RETRY_EXECUTE


def test_max_attempts_escalation(make_executor: Any, make_model: Any):
    model = make_model(["SELECT nope2 FROM orders", "SELECT nope3 FROM orders", GOOD])
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT nope1 FROM orders")
    out = loop.run(TASK, SCHEMA, run_id="r")
    assert out.status == "escalate" and "after 3 attempts" in out.reason
    assert len(model.prompts) == 2 and len(out.attempts) == 3
    assert out.suggestions_for_replan and out.failure_class is FailureClass.UNKNOWN_REFERENCE
    # earlier failures are summarized one line each in the next prompt
    second = model.prompts[1][1].content
    assert second.count("sql#") == 1 and "do not repeat" in second
    node = to_node_errors(out)
    assert node.verdict is Verdict.REPLAN and node.errors[0].startswith("repair escalated")
    assert node.findings and len(node.errors) <= 50


def test_max_attempts_one_never_calls_model(make_executor: Any, make_model: Any):
    model = make_model([GOOD])
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT x FROM orders", max_attempts=1)
    assert loop.run(TASK, SCHEMA).status == "escalate" and model.prompts == []


def test_invalid_max_attempts(make_executor: Any, make_model: Any):
    with pytest.raises(ValueError, match="max_attempts"):
        make_loop(make_executor, ok_handler, make_model([]), GOOD, max_attempts=0)


def test_token_budget_guard(make_executor: Any, make_model: Any):
    model = make_model(["SELECT bad2 FROM orders", GOOD])
    loop, _ = make_loop(
        make_executor,
        ok_handler,
        model,
        "SELECT bad1 FROM orders",
        budget=RepairBudget(max_tokens=15, max_seconds=None),
        max_attempts=5,
    )
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and "budget" in out.reason and "tokens" in out.reason
    assert len(model.prompts) == 1


def test_time_budget_guard(make_executor: Any, make_model: Any):
    now = [0.0]

    def clock() -> float:
        now[0] += 100.0  # every reading advances the fake clock
        return now[0]

    model = make_model([GOOD])
    loop, _ = make_loop(
        make_executor,
        ok_handler,
        model,
        "SELECT bad FROM orders",
        budget=RepairBudget(max_tokens=None, max_seconds=60),
        clock=clock,
    )
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and "time limit" in out.reason and model.prompts == []


def test_token_estimate_when_model_reports_no_usage(make_executor: Any, make_model: Any):
    model = make_model([GOOD], NoUsageModel)
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT bad FROM orders")
    out = loop.run(TASK, SCHEMA)
    assert out.status == "ok" and out.tokens_used > 0


def test_model_without_sql_escalates(make_executor: Any, make_model: Any):
    model = make_model(["```sql\n\n```"])
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT bad FROM orders")
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and out.attempts[-1].outcome is AttemptOutcome.NO_SQL


def test_model_exception_never_propagates(make_executor: Any, make_model: Any):
    model = make_model([RuntimeError("provider down")])  # type: ignore[list-item]
    loop, _ = make_loop(make_executor, ok_handler, model, "SELECT bad FROM orders")
    out = loop.run(TASK, SCHEMA)
    assert out.status == "escalate" and "RuntimeError" in out.reason


def test_generate_fn_failure_escalates(make_executor: Any, make_model: Any):
    ex, _ = make_executor(ok_handler)

    def boom() -> str:
        raise RuntimeError("x")

    out = RepairLoop(boom, ex, model=make_model([])).run(TASK, SCHEMA)
    assert out.status == "escalate" and out.attempts == []


def test_initial_sql_skips_generate_fn(make_executor: Any, make_model: Any):
    ex, _ = make_executor(ok_handler)

    def boom() -> str:
        raise AssertionError("must not be called")

    out = RepairLoop(boom, ex, model=make_model([])).run(TASK, SCHEMA, initial_sql=GOOD)
    assert out.status == "ok"


def test_empty_result_repaired_via_heuristic(make_executor: Any, make_model: Any):
    def handler(sql: str):
        return rows_result([]) if "'Delivered'" in sql else rows_result([[1, "delivered"]])

    task = TaskContext(question="q", enum_values={"status": ["delivered"]})
    model = make_model(["SELECT order_id, status FROM orders WHERE status = 'delivered'"])
    first = "SELECT order_id, status FROM orders WHERE status = 'Delivered'"
    loop, _ = make_loop(make_executor, handler, model, first)
    out = loop.run(task, SCHEMA)
    assert out.status == "ok" and out.attempts[0].failure_class is FailureClass.EMPTY_RESULT
    assert "wrong casing" in model.prompts[0][1].content


def test_legitimately_empty_result_is_accepted_with_warning(make_executor: Any, make_model: Any):
    model = make_model([GOOD])
    loop, _ = make_loop(make_executor, lambda _s: rows_result([]), model, GOOD)
    out = loop.run(TASK, SCHEMA)
    assert out.status == "ok" and out.warnings and out.failure_class is FailureClass.EMPTY_RESULT
    assert model.prompts == []
    assert to_node_errors(out).errors == out.warnings


def test_still_empty_after_repairs_escalates_with_result(make_executor: Any, make_model: Any):
    task = TaskContext(enum_values={"status": ["delivered"]})
    model = make_model(["SELECT order_id FROM orders WHERE status = 'DELIVERED'"])
    first = "SELECT order_id FROM orders WHERE status = 'Delivered'"
    loop, _ = make_loop(make_executor, lambda _s: rows_result([]), model, first, max_attempts=2)
    out = loop.run(task, SCHEMA)
    assert out.status == "escalate" and out.result is not None


def test_events_are_small_and_use_existing_event_types(make_executor: Any, make_model: Any):
    sink = InMemoryEventSink()
    model = make_model(["SELECT nope2 FROM orders"])
    loop, _ = make_loop(
        make_executor,
        ok_handler,
        model,
        "SELECT nope1 FROM orders",
        event_sink=sink,
        max_attempts=2,
    )
    loop.run(TASK, SCHEMA, run_id="run-1")
    events = sink.list_events("run-1")
    assert {e.event_type for e in events} == {EventType.TOOL_RESULT}
    assert {e.node for e in events} == {"repair"}
    kinds = [e.payload["kind"] for e in events]
    assert kinds == ["repair_attempt", "repair_attempt", "repair_escalated"]
    first = events[0].payload
    assert first["class"] == "unknown_reference" and first["outcome"] == "failed"
    assert "sql" not in first and all(len(str(e.payload)) < 400 for e in events)


def test_sink_failure_does_not_break_the_loop(make_executor: Any, make_model: Any):
    class Broken:
        def emit(self, *a: Any, **k: Any):
            raise RuntimeError("db down")

        def list_events(self, run_id: str):
            return []

    loop, _ = make_loop(make_executor, ok_handler, make_model([]), GOOD, event_sink=Broken())
    assert loop.run(TASK, SCHEMA, run_id="r").status == "ok"


def test_no_events_without_run_id(make_executor: Any, make_model: Any):
    sink = InMemoryEventSink()
    loop, _ = make_loop(make_executor, ok_handler, make_model([]), GOOD, event_sink=sink)
    loop.run(TASK, SCHEMA)
    assert sink.list_events("") == []


# -- helpers & prompt safety --------------------------------------------------------------
def test_extract_sql_variants():
    assert extract_sql(sql_reply("SELECT 1")) == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"
    assert extract_sql("```\nSELECT 3\n```") == "SELECT 3"
    assert extract_sql("   ") is None and extract_sql("```sql\n```") is None


def test_normalize_sql_ignores_formatting():
    assert normalize_sql("select  a\nfrom t") == normalize_sql("SELECT a FROM t")
    assert normalize_sql("not sql ((") == "not sql (("  # falls back to whitespace folding


def _prompt(error: str, **kw: Any) -> str:
    from dataworker.repair import Classification, RepairPromptInput

    cls = Classification(FailureClass.SEMANTIC, True, "short evidence", "invalid_query")
    msgs = DefaultRepairPromptBuilder().build(
        RepairPromptInput(
            question="q",
            previous_sql=kw.get("sql", GOOD),
            classification=cls,
            schema_slice=kw.get("schema", SCHEMA),
            attempt=1,
            max_attempts=3,
            history=kw.get("history", ()),
            error_message=error,
        )
    )
    return str(msgs[1].content)


def test_prompt_truncates_data_like_payloads():
    payload = "row: " + ", ".join(f"('customer_{i}', 'secret@mail.com', {i})" for i in range(2000))
    text = _prompt("Cannot cast value. " + payload)
    assert len(text) < 2_500
    assert "customer_1999" not in text and "…[truncated]" in text


def test_prompt_redacts_secrets():
    key = "sk-" + "a" * 30
    text = _prompt(f"auth failed with {key} at jdbc://user:hunter2pass@host/db")
    assert key not in text and "hunter2pass" not in text and "[REDACTED]" in text


def test_prompt_caps_sql_schema_and_history():
    text = _prompt(
        "err",
        sql="SELECT " + "a, " * 5000 + "b FROM orders",
        schema="x" * 50_000,
        history=[f"attempt {i}: " + "z" * 500 for i in range(20)],
    )
    assert len(text) < 18_000
    assert text.count("\n- attempt") == 5  # only the most recent history lines
    assert "attempt 14" not in text and "attempt 19" in text
