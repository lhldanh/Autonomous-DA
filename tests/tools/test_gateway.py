from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.tools import (
    Agent,
    Phase,
    PolicyGateway,
    RunContext,
    ToolBudget,
    ToolCallContext,
    ToolError,
    ToolErrorCode,
    ToolHandlerError,
    ToolResult,
)
from tests.tools.helpers import EchoArgs, EchoResult, make_registry, make_spec

INV = Agent.INVESTIGATOR


def setup(*specs: Any, **kw: Any) -> tuple[PolicyGateway, InMemoryEventSink, RunContext]:
    sink = InMemoryEventSink()
    gw = PolicyGateway(make_registry(*specs), sink, **kw)
    return gw, sink, RunContext("run-1")


def err(outcome: Any) -> ToolError:
    assert isinstance(outcome, ToolError), outcome
    return outcome


def test_success_path_and_events() -> None:
    gw, sink, ctx = setup()
    out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "ab", "times": 2}, ctx, call_id="c1")
    assert isinstance(out, ToolResult)
    assert out.data["text"] == "abab" and not out.truncated
    events = sink.list_events("run-1")
    assert [e.event_type for e in events] == [EventType.TOOL_CALL, EventType.TOOL_RESULT]
    assert [e.idempotency_key for e in events] == ["run-1:c1:tool_call", "run-1:c1:tool_result"]
    assert events[0].payload["args"] == {"text": "ab", "times": 2}
    assert events[0].node == INV


def test_replayed_call_id_does_not_duplicate_events() -> None:
    gw, sink, ctx = setup()
    for _ in range(2):
        gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx, call_id="same")
    assert len(sink.list_events("run-1")) == 2


def test_json_string_args_accepted() -> None:
    gw, _, ctx = setup()
    out = gw.call(INV, "explore", "echo", '{"text": "x"}', ctx)
    assert isinstance(out, ToolResult)


def test_tool_not_registered() -> None:
    gw, sink, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, "drop_database", {}, ctx))
    assert e.code == ToolErrorCode.UNKNOWN_TOOL and e.repairable
    assert e.hint and "echo" in e.hint
    assert sink.list_events("run-1")[-1].event_type == EventType.ERROR


def test_non_string_tool_name_is_rejected_not_crashed() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, {"x": 1}, {}, ctx))  # type: ignore[arg-type]
    assert e.code == ToolErrorCode.UNKNOWN_TOOL


def test_tool_allowed_in_another_phase_is_refused_and_hidden() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.REPORT, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.NOT_ALLOWED and "report" in e.message
    assert gw.visible_tools(INV, Phase.REPORT) == []
    assert gw.visible_schemas(INV, Phase.REPORT) == []


def test_tool_allowed_for_another_agent_is_refused() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(Agent.PLANNER, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.NOT_ALLOWED


def test_unknown_phase_string() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, "bogus", "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.NOT_ALLOWED
    assert gw.visible_tools(INV, "bogus") == []


def test_visible_schemas_only_contain_allowed_tools() -> None:
    gw, _, _ = setup(
        make_spec("alpha"),
        make_spec("beta", phases=frozenset({Phase.PLAN})),
        make_spec("gamma", toolbox="extra"),
    )
    names = lambda ss: sorted(s["function"]["name"] for s in ss)  # noqa: E731
    assert names(gw.visible_schemas(INV, Phase.EXPLORE)) == ["alpha", "gamma"]
    assert names(gw.visible_schemas(INV, Phase.PLAN)) == ["beta"]
    assert names(gw.visible_schemas(INV, Phase.EXPLORE, {"core"})) == ["alpha"]


def test_unloaded_toolbox_is_refused() -> None:
    gw, _, ctx = setup(make_spec(toolbox="extra"))
    ctx.loaded_toolboxes = {"core"}
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.NOT_ALLOWED
    ctx.loaded_toolboxes = {"core", "extra"}
    assert isinstance(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx), ToolResult)


def test_extra_fields_rejected_without_echoing_values() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a", "sudo": "SECRETVALUE"}, ctx))
    assert e.code == ToolErrorCode.INVALID_ARGUMENTS and e.repairable
    assert "'sudo': unknown argument" in e.message
    assert "SECRETVALUE" not in e.model_dump_json()
    assert e.hint and "text (required)" in e.hint and "times (optional)" in e.hint


@pytest.mark.parametrize(
    "args, fragment",
    [
        ({}, "'text': required argument is missing"),
        ({"text": 5}, "'text'"),
        ({"text": "a", "times": 99}, "'times'"),
        ({"text": "x" * 101}, "'text'"),
    ],
)
def test_invalid_arguments(args: dict[str, Any], fragment: str) -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, "echo", args, ctx))
    assert e.code == ToolErrorCode.INVALID_ARGUMENTS and fragment in e.message


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", "42", 7, ["a"]])
def test_non_object_arguments(raw: Any) -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, "echo", raw, ctx))
    assert e.code == ToolErrorCode.INVALID_ARGUMENTS and e.repairable


def test_oversize_args_rejected_before_validation_and_event_is_small() -> None:
    gw, sink, ctx = setup(max_args_bytes=1000)
    for raw in ({"text": "x" * 5000}, json.dumps({"text": "x" * 5000})):
        e = err(gw.call(INV, Phase.EXPLORE, "echo", raw, ctx))
        assert e.code == ToolErrorCode.ARGS_TOO_LARGE
    for ev in sink.list_events("run-1"):
        assert len(json.dumps(ev.payload)) < 3000


def test_unserializable_args_do_not_crash() -> None:
    gw, _, ctx = setup()
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": object()}, ctx))
    assert e.code in (ToolErrorCode.INVALID_ARGUMENTS, ToolErrorCode.ARGS_TOO_LARGE)


def test_rejections_do_not_consume_call_budget() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(default_max_calls_per_tool=1)
    err(gw.call(INV, Phase.EXPLORE, "echo", {"bad": 1}, ctx))
    assert isinstance(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx), ToolResult)


def test_per_tool_budget() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(max_calls_per_tool={"echo": 2})
    for _ in range(2):
        assert isinstance(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx), ToolResult)
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.BUDGET_EXCEEDED and "'echo'" in e.message and e.hint


def test_per_phase_and_total_budget() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(max_calls_per_phase={"explore": 1})
    gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert "'explore' phase" in e.message

    gw, _, ctx = setup()
    ctx.budget = ToolBudget(max_total_calls=1)
    gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
    assert err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)).code == "budget_exceeded"


def test_row_budget_is_charged_after_results() -> None:
    gw, _, ctx = setup(make_spec(rows_of=lambda r: r.rows))
    ctx.budget = ToolBudget(max_rows_returned=5)
    assert isinstance(
        gw.call(INV, Phase.EXPLORE, "echo", {"text": "a", "times": 5}, ctx), ToolResult
    )
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.BUDGET_EXCEEDED and "row budget" in e.message


def test_time_budget_uses_injected_clock() -> None:
    now = [0.0]
    sink = InMemoryEventSink()
    gw = PolicyGateway(make_registry(), sink)
    ctx = RunContext("run-1", ToolBudget(max_wall_s=10), clock=lambda: now[0])
    assert isinstance(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx), ToolResult)
    now[0] = 11.0
    assert "time budget" in err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)).message


def test_custom_hook_can_refuse() -> None:
    def hook(spec: Any, args: BaseModel, ctx: RunContext) -> str | None:
        assert isinstance(args, EchoArgs)
        return "no shouting" if args.text.isupper() else None

    gw, _, ctx = setup(hooks=[hook])
    assert isinstance(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx), ToolResult)
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "A"}, ctx))
    assert e.code == ToolErrorCode.BUDGET_EXCEEDED and "no shouting" in e.message


def test_result_size_cap_has_explicit_marker_and_bound() -> None:
    def handler(args: EchoArgs, ctx: ToolCallContext) -> EchoResult:
        return EchoResult(text="é" * 50_000, artifact_id="art-1")

    gw, sink, ctx = setup(make_spec(handler=handler), max_result_bytes=2000)
    out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
    assert isinstance(out, ToolResult) and out.truncated
    assert out.data["truncated"] is True and "cut" in out.data["note"]
    assert len(out.render(2000).encode()) <= 2000
    assert len(json.dumps(out.data, ensure_ascii=False).encode()) <= 2000
    assert sink.list_events("run-1")[-1].payload["truncated"] is True


def test_render_hard_cap_adds_marker() -> None:
    e = ToolError(tool="t", call_id="c", code="x", message="m" * 5000)
    text = e.render(500)
    assert len(text.encode()) <= 500 and text.endswith("[TRUNCATED]")


def test_handler_error_passes_code_and_hint() -> None:
    def handler(args: EchoArgs, ctx: ToolCallContext) -> EchoResult:
        raise ToolHandlerError("bad_sql", "nope", repairable=True, hint="try X")

    gw, sink, ctx = setup(make_spec(handler=handler))
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert (e.code, e.message, e.repairable, e.hint) == ("bad_sql", "nope", True, "try X")
    assert sink.list_events("run-1")[-1].event_type == EventType.ERROR


def test_unexpected_exception_is_hidden_from_the_agent() -> None:
    def handler(args: EchoArgs, ctx: ToolCallContext) -> EchoResult:
        raise RuntimeError("password=hunter2 at /srv/secret")

    gw, _, ctx = setup(make_spec(handler=handler))
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.INTERNAL and e.retryable
    assert "hunter2" not in e.model_dump_json()


def test_handler_returning_wrong_type_is_internal_error() -> None:
    def handler(args: EchoArgs, ctx: ToolCallContext) -> Any:
        return {"text": "raw dict"}

    gw, _, ctx = setup(make_spec(handler=handler))
    assert err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)).code == "internal"


def test_event_payloads_are_redacted_by_the_sink() -> None:
    gw, sink, ctx = setup()
    gw.call(INV, Phase.EXPLORE, "echo", {"text": "key sk-abcdefghijklmnopqrstuvwx"}, ctx)
    payload = sink.list_events("run-1")[0].payload
    assert "sk-abcdefghijklmnopqrstuvwx" not in json.dumps(payload)


def test_call_id_is_bounded_for_idempotency_key() -> None:
    gw, sink, ctx = setup()
    out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx, call_id="z" * 500)
    assert len(out.call_id) < 64
    assert all(len(e.idempotency_key or "") < 200 for e in sink.list_events("run-1"))


def test_audit_failure_blocks_execution() -> None:
    ran: list[int] = []

    def handler(args: EchoArgs, ctx: ToolCallContext) -> EchoResult:
        ran.append(1)
        return EchoResult(text="x")

    class BrokenSink(InMemoryEventSink):
        def emit(self, *a: Any, **k: Any) -> Any:
            raise LookupError("unknown run")

    gw = PolicyGateway(make_registry(make_spec(handler=handler)), BrokenSink())
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, RunContext("r")))
    assert e.code == ToolErrorCode.INTERNAL and not ran


def test_refusal_tells_the_model_to_finish_with_what_it_has() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(max_calls_per_tool={"echo": 1})
    gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
    e = err(gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx))
    assert e.code == ToolErrorCode.BUDGET_EXCEEDED
    assert e.hint is not None
    assert "Do not call 'echo' again" in e.hint and "evidence" in e.hint


def test_result_warns_when_two_or_fewer_calls_are_left() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(max_calls_per_tool={"echo": 4})
    notes = []
    out: object = None
    for _ in range(4):
        out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
        assert isinstance(out, ToolResult)
        notes.append(out.budget_note)
    assert notes[0] is None and notes[1] is not None
    assert "Only 2 calls to 'echo' left" in notes[1]
    assert "Only 1 call to 'echo' left" in str(notes[2])
    assert "last allowed call" in str(notes[3])
    assert isinstance(out, ToolResult) and "budget_note" in out.render()  # the model sees it


def test_no_warning_without_a_call_limit() -> None:
    gw, _, ctx = setup()
    ctx.budget = ToolBudget(
        default_max_calls_per_tool=None, default_max_calls_per_phase=None, max_total_calls=None
    )
    out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "a"}, ctx)
    assert isinstance(out, ToolResult) and out.budget_note is None
    assert "budget_note" not in out.render()


def test_the_warning_cannot_be_cut_off_by_a_large_result() -> None:
    gw, _, ctx = setup(make_spec())
    ctx.budget = ToolBudget(max_calls_per_tool={"echo": 1})
    out = gw.call(INV, Phase.EXPLORE, "echo", {"text": "x" * 100, "times": 5}, ctx)
    assert isinstance(out, ToolResult)
    assert out.budget_note and "budget_note" in out.render(300)


def test_a_tool_error_never_has_an_empty_message() -> None:
    from dataworker.tools.results import ToolError

    for blank in ("", "   ", "\n"):
        e = ToolError(tool="execute_python", call_id="c", code="python_error", message=blank)
        assert e.message.strip() and "execute_python" in e.message and "python_error" in e.message
        assert '"message":""' not in e.render()
