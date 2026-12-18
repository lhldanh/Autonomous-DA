"""The investigator exposes allowlist ∩ top-k tools when retrieval is on (ADA-274)."""

from __future__ import annotations

from dataworker.db.models import EventType
from dataworker.investigator import InvestigatorConfig, build_investigator
from dataworker.tools import Phase
from tests.investigator.conftest import RUN, Env, ai, call, script_model

TASK = "How many rows does the orders table have? Run a SQL query."


def _build(env: Env, model, k: int | None):
    return build_investigator(
        model,
        env.gateway,
        env.ctx_for,
        sink=env.sink,
        phase=Phase.EXECUTE,
        config=InvestigatorConfig(finalize_nudge=False),
        tool_retrieval_k=k,
    )


def test_off_by_default_binds_the_whole_allowlist(env: Env) -> None:
    model = script_model(ai(text="done"))
    _build(env, model, None).run(TASK, run_id=RUN)
    assert "plan_only_tool" not in model.bound_history[-1]
    assert {"execute_sql", "list_tables", "record_finding"} <= set(model.bound_history[-1])
    narrowing = [
        e for e in env.sink.list_events(RUN) if (e.payload or {}).get("kind") == "tool_narrowing"
    ]
    assert narrowing == []


def test_on_binds_only_top_k_plus_core_and_logs_an_event(env: Env) -> None:
    model = script_model(ai(text="done"))
    _build(env, model, 1).run(TASK, run_id=RUN)
    full = set(model.bound_history[0])
    narrowed = set(model.bound_history[-1])
    assert narrowed < full and "record_finding" in narrowed and "execute_sql" in narrowed
    assert "plan_only_tool" not in narrowed
    [ev] = [
        e for e in env.sink.list_events(RUN) if (e.payload or {}).get("kind") == "tool_narrowing"
    ]
    assert ev.event_type is EventType.TOOL_RESULT
    assert set(ev.payload["selected"]) == narrowed
    assert ev.payload["spec_tokens_after"] < ev.payload["spec_tokens_before"]


def test_narrowing_is_logged_once_per_investigation(env: Env) -> None:
    model = script_model(
        ai(call("list_tables", {}, "c0")),
        ai(text="done"),
    )
    _build(env, model, 3).run(TASK, run_id=RUN)
    events = [
        e for e in env.sink.list_events(RUN) if (e.payload or {}).get("kind") == "tool_narrowing"
    ]
    assert len(events) == 1


def test_retrieval_cannot_widen_what_the_gateway_allows(env: Env) -> None:
    # A task that names the forbidden tool verbatim must not surface it.
    model = script_model(ai(text="done"))
    _build(env, model, 50).run("use plan_only_tool plan_only_tool", run_id=RUN)
    assert "plan_only_tool" not in set(model.bound_history[-1])
