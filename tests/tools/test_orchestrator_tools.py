"""The orchestrator role and its four dispatch tools: allowlist, gateway policy, docs table."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.orchestrator.phases import Phase
from dataworker.tools import Agent, PolicyGateway, RunContext, ToolError, ToolResult
from dataworker.tools.orchestrator_tools import (
    CancelInvestigationResult,
    CollectFindingsResult,
    RequestClarificationResult,
    SpawnInvestigationResult,
)
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.toolset import (
    ALLOWLIST,
    ORCHESTRATOR_ALLOWLIST,
    ORCHESTRATOR_CALL_LIMITS,
    ToolsetError,
    apply_allowlist,
    build_orchestrator_registry,
    menu,
    orchestrator_budget,
    render_allowlist_markdown,
    render_menu_sizes_markdown,
)
from tests.tools.toolset_env import Toolset

DOCS = Path(__file__).resolve().parents[2] / "docs" / "tools.md"
NAMES = {"spawn_investigation", "collect_findings", "cancel_investigation", "request_clarification"}


class StubBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def spawn(self, args: Any, ctx: Any) -> SpawnInvestigationResult:
        self.calls.append("spawn")
        return SpawnInvestigationResult(
            handle="inv-1",
            step_id=args.step_id or "s1",
            hypothesis_id="h1",
            budget_tokens=1,
            budget_steps=1,
            timeout_s=1.0,
            running=1,
            max_parallel=3,
            spawns_left=9,
            pool_tokens_left=0,
        )

    def collect(self, args: Any, ctx: Any) -> CollectFindingsResult:
        self.calls.append("collect")
        return CollectFindingsResult(
            investigations=[], still_running=0, pool_tokens_left=0, waited_s=0.0
        )

    def cancel(self, args: Any, ctx: Any) -> CancelInvestigationResult:
        self.calls.append("cancel")
        raise ToolHandlerError("not_running", "already finished", hint="read it with collect")

    def clarify(self, args: Any, ctx: Any) -> RequestClarificationResult:
        self.calls.append("clarify")
        return RequestClarificationResult(status="deferred", note="n")


@pytest.fixture
def backend() -> StubBackend:
    return StubBackend()


@pytest.fixture
def gateway(backend: StubBackend) -> PolicyGateway:
    return PolicyGateway(build_orchestrator_registry(backend), InMemoryEventSink())


def run(gateway: PolicyGateway, agent: str, phase: Phase, tool: str, args: Any) -> Any:
    ctx = RunContext("run-o", budget=orchestrator_budget())
    return gateway.call(agent, phase, tool, args, ctx)


def test_registry_has_exactly_the_four_tools_and_no_data_tool(backend: StubBackend) -> None:
    reg = build_orchestrator_registry(backend)
    assert {s.name for s in reg.list()} == NAMES == set(ORCHESTRATOR_ALLOWLIST)
    assert set(ORCHESTRATOR_CALL_LIMITS) == NAMES
    for s in reg.list():
        assert s.agents == {Agent.ORCHESTRATOR}
        assert s.toolbox == "orchestration" and s.examples
    # the dispatch tools never reach the investigators' registry, and no data tool names the role
    ts = Toolset()
    assert not ({s.name for s in ts.registry.list()} & NAMES)
    assert all(Agent.ORCHESTRATOR not in s.agents for s in ts.registry.list())
    assert not (set(ALLOWLIST) & NAMES)


def test_phase_allowlist_is_execute_only_clarification_also_at_understand(
    backend: StubBackend,
) -> None:
    reg = build_orchestrator_registry(backend)
    for phase in Phase:
        offered = set(menu(reg, Agent.ORCHESTRATOR, phase))
        if phase is Phase.EXECUTE:
            assert offered == NAMES
        elif phase is Phase.UNDERSTAND:
            assert offered == {"request_clarification"}
        else:
            assert offered == set()
    for role in (Agent.PLANNER, Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER):
        assert all(menu(reg, role, p) == [] for p in Phase)


def test_gateway_enforces_role_phase_and_arguments(
    gateway: PolicyGateway, backend: StubBackend
) -> None:
    ok = run(gateway, Agent.ORCHESTRATOR, Phase.EXECUTE, "spawn_investigation", {"step_id": "s1"})
    assert isinstance(ok, ToolResult) and ok.data["handle"] == "inv-1"
    # wrong role, wrong phase, unknown (data) tool
    other = run(
        gateway, Agent.INVESTIGATOR, Phase.EXECUTE, "spawn_investigation", {"step_id": "s1"}
    )
    assert isinstance(other, ToolError) and other.code == "not_allowed"
    late = run(gateway, Agent.ORCHESTRATOR, Phase.VERIFY, "collect_findings", {"all": True})
    assert isinstance(late, ToolError) and late.code == "not_allowed"
    data = run(gateway, Agent.ORCHESTRATOR, Phase.EXECUTE, "execute_sql", {"sql": "SELECT 1"})
    assert isinstance(data, ToolError) and data.code == "unknown_tool"
    q = "Gross or net revenue? I assume net."
    at_understand = run(
        gateway, Agent.ORCHESTRATOR, Phase.UNDERSTAND, "request_clarification", {"question": q}
    )
    assert isinstance(at_understand, ToolResult)
    # invalid arguments never reach the backend
    before = list(backend.calls)
    for tool, args in (
        ("spawn_investigation", {}),
        ("spawn_investigation", {"step_id": "s1", "hypothesis_id": "h1"}),
        ("spawn_investigation", {"step_id": "s1", "sub_budget_tokens": 0}),
        ("spawn_investigation", {"step_id": "s1", "extra": 1}),
        ("collect_findings", {}),
        ("collect_findings", {"handles": ["inv-1"], "all": True}),
        ("collect_findings", {"all": True, "wait": "forever"}),
        ("cancel_investigation", {"handle": "inv-1"}),
        ("request_clarification", {"question": "short"}),
    ):
        out = run(gateway, Agent.ORCHESTRATOR, Phase.EXECUTE, tool, args)
        assert isinstance(out, ToolError) and out.code == "invalid_arguments", (tool, args)
    assert backend.calls == before


def test_handler_refusals_reach_the_agent_with_code_and_hint(gateway: PolicyGateway) -> None:
    out = run(
        gateway,
        Agent.ORCHESTRATOR,
        Phase.EXECUTE,
        "cancel_investigation",
        {"handle": "inv-1", "reason": "stuck"},
    )
    assert isinstance(out, ToolError)
    assert out.code == "not_running" and out.hint == "read it with collect"


def test_every_call_is_logged_like_any_other_tool(backend: StubBackend) -> None:
    sink = InMemoryEventSink()
    gw = PolicyGateway(build_orchestrator_registry(backend), sink)
    run(gw, Agent.ORCHESTRATOR, Phase.EXECUTE, "collect_findings", {"all": True})
    run(gw, Agent.ORCHESTRATOR, Phase.EXECUTE, "collect_findings", {"handles": []})  # invalid
    events = sink.list_events("run-o")
    assert [e.event_type.value for e in events] == [
        "tool_call",
        "tool_result",
        "tool_call",
        "error",  # a rejected call is logged as an error event
    ]
    assert all(e.node == "orchestrator" for e in events)


def test_call_limits_are_enforced(gateway: PolicyGateway) -> None:
    ctx = RunContext("run-o", budget=orchestrator_budget())
    q = "Gross or net revenue? I assume net."
    for _ in range(ORCHESTRATOR_CALL_LIMITS["request_clarification"]):
        assert gateway.call(
            Agent.ORCHESTRATOR, Phase.EXECUTE, "request_clarification", {"question": q}, ctx
        ).ok
    out = gateway.call(
        Agent.ORCHESTRATOR, Phase.EXECUTE, "request_clarification", {"question": q}, ctx
    )
    assert isinstance(out, ToolError) and out.code == "budget_exceeded"


def test_out_of_sync_orchestrator_table_is_a_build_error(backend: StubBackend) -> None:
    from dataworker.tools.orchestrator_tools import register_orchestrator_tools
    from dataworker.tools.registry import ToolRegistry

    scratch = ToolRegistry()
    register_orchestrator_tools(scratch, backend)
    with pytest.raises(ToolsetError, match="out of sync"):
        apply_allowlist(scratch)  # the investigators' table has no rows for these tools


def test_descriptions_follow_the_house_style(backend: StubBackend) -> None:
    for s in build_orchestrator_registry(backend).list():
        assert 20 <= len(s.description) <= 520, s.name
        for marker in ("Use when:", "Not for:", "Example:"):
            assert marker in s.description, (s.name, marker)
        schema = s.args_model.model_json_schema()
        assert all(p.get("description") for p in schema.get("properties", {}).values()), s.name


def test_orchestrator_tables_in_docs_match_code(backend: StubBackend) -> None:
    reg = build_orchestrator_registry(backend)
    text = DOCS.read_text()
    agents = (Agent.ORCHESTRATOR,)
    for name, table in (
        ("orchestrator-allowlist", render_allowlist_markdown(reg, agents)),
        ("orchestrator-menu-sizes", render_menu_sizes_markdown(reg, agents)),
    ):
        m = re.search(rf"<!-- {name}:start -->\n(.*?)\n<!-- {name}:end -->", text, re.S)
        assert m, f"docs/tools.md lacks the {name} markers"
        assert m.group(1).strip() == table.strip(), f"docs/tools.md {name} table is stale"
