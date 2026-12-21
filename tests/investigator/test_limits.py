"""max_sql_calls and the run-wide call budget are enforced at the gateway (ADA-191)."""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.messages import ToolMessage

from dataworker.agents import AgentBudget, InvestigatorBrief
from dataworker.investigator import InvestigatorConfig, RunCallBudgetHook, SqlCallLimit, StopReason
from dataworker.investigator.limits import SQL_CALL_LIMIT_CODE
from dataworker.pipeline.fanout_wiring import AgentScopedGateway
from dataworker.tools import Phase, RunContext, ToolBudget, ToolError, ToolResult
from tests.investigator.conftest import RUN, SQL_ARGS, Env, ai, call, script_model


def sql_calls(n: int) -> list[Any]:
    return [ai(call("execute_sql", SQL_ARGS, f"c{i}")) for i in range(n)]


def test_third_query_is_refused_when_max_sql_calls_is_two(env: Env) -> None:
    model = script_model(
        ai(call("list_tables", {}, "l1")),  # not a data query: not counted
        *sql_calls(3),
        ai(text="done"),
    )
    result = env.investigator(model, max_sql_calls=2).run("t", run_id=RUN)
    assert result.sql_calls == 2 and result.stop_reason is not StopReason.TOOL_ERRORS
    tools = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert [m.status for m in tools] == ["success", "success", "success", "error"]
    assert SQL_CALL_LIMIT_CODE in str(tools[-1].content)
    assert "final answer" in str(tools[-1].content)


def test_no_cap_means_no_refusal_but_the_calls_are_still_counted(env: Env) -> None:
    model = script_model(*sql_calls(3), ai(text="done"))
    result = env.investigator(model).run("t", run_id=RUN)
    assert result.sql_calls == 3 and result.tool_errors == 0


def test_the_counter_restarts_for_each_investigation(env: Env) -> None:
    model = script_model(*sql_calls(2), ai(text="a"), *sql_calls(2), ai(text="b"))
    inv = env.investigator(model, max_sql_calls=2)
    assert inv.run("t", run_id=RUN).sql_calls == 2
    assert inv.run("t", run_id=RUN, invocation=1).sql_calls == 2  # not refused: a new start


def test_brief_budget_lowers_but_never_raises_the_sql_cap() -> None:
    brief = InvestigatorBrief(question="q", budget=AgentBudget(max_sql_calls=4, max_steps=5))
    cfg = brief.investigator_config()
    assert (cfg.max_sql_calls, cfg.max_steps) == (4, 5)
    assert brief.investigator_config(InvestigatorConfig(max_sql_calls=2)).max_sql_calls == 2
    assert InvestigatorBrief(question="q").investigator_config().max_sql_calls is None


def test_sql_call_limit_hook_is_thread_safe() -> None:
    limit = SqlCallLimit(5)
    spec: Any = type("S", (), {"name": "execute_sql"})()
    ctx = RunContext("r")
    allowed: list[bool] = []

    def work() -> None:
        allowed.append(limit(spec, None, ctx) is None)  # type: ignore[arg-type]

    pool = [threading.Thread(target=work) for _ in range(40)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    assert sum(allowed) == 5 and limit.used == 5
    limit.reset()
    assert limit.used == 0


def test_run_call_budget_is_shared_by_all_investigators_of_the_run(env: Env) -> None:
    shared = RunContext("run-inv", budget=ToolBudget(max_calls_per_tool={"execute_sql": 3}))
    hook = RunCallBudgetHook(shared, Phase.EXECUTE)
    # two investigators, each with its own context and gateway, one shared run budget
    outcomes: list[Any] = []
    for agent in range(2):
        gateway = env.gateway.with_hooks(hook, first=False)
        own = RunContext(RUN)
        for i in range(2):
            outcomes.append(
                gateway.call(
                    "investigator",
                    Phase.EXECUTE,
                    "execute_sql",
                    SQL_ARGS,
                    own,
                    call_id=f"a{agent}c{i}",
                )
            )
    assert [type(o) for o in outcomes] == [ToolResult, ToolResult, ToolResult, ToolError]
    assert "3 calls to 'execute_sql'" in outcomes[3].message
    assert shared.calls_by_tool["execute_sql"] == 3


def test_scoped_gateway_keeps_identical_model_call_ids_apart(env: Env) -> None:
    g1 = AgentScopedGateway(env.registry, env.sink)
    g1.scope = "agentA"
    g2 = AgentScopedGateway(env.registry, env.sink)
    g2.scope = "agentB"
    ctx = RunContext(RUN)
    a = g1.call("investigator", Phase.EXECUTE, "list_tables", {}, ctx, call_id="call_0")
    b = g2.call("investigator", Phase.EXECUTE, "list_tables", {}, ctx, call_id="call_0")
    assert a.call_id == "agentA.call_0" and b.call_id == "agentB.call_0"
    mine = [
        e for e in env.sink.list_events(RUN) if str(e.payload.get("call_id", "")).endswith("call_0")
    ]
    assert len(mine) == 4  # a tool_call and a tool_result per agent: none deduplicated away
