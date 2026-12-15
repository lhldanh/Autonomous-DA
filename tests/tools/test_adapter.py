from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from dataworker.events import InMemoryEventSink
from dataworker.tools import Agent, Phase, PolicyGateway, RunContextStore
from dataworker.tools.langgraph_adapter import make_tool_node, to_structured_tools
from tests.tools.helpers import make_registry, make_spec


def build() -> tuple[PolicyGateway, InMemoryEventSink, RunContextStore]:
    sink = InMemoryEventSink()
    gw = PolicyGateway(
        make_registry(make_spec("echo"), make_spec("hidden", phases=frozenset({Phase.PLAN}))), sink
    )
    return gw, sink, RunContextStore()


def ctx_for(store: RunContextStore) -> Any:
    return lambda config: store.get(config["configurable"]["thread_id"])


CONFIG: RunnableConfig = {"configurable": {"thread_id": "run-a"}}


def test_tool_node_routes_every_call_through_the_gateway() -> None:
    gw, sink, store = build()
    node = make_tool_node(gw, Agent.INVESTIGATOR, Phase.EXPLORE, ctx_for(store))
    ai = AIMessage(
        content="",
        tool_calls=[
            {"name": "echo", "args": {"text": "hi"}, "id": "call_1", "type": "tool_call"},
            {"name": "hidden", "args": {"text": "hi"}, "id": "call_2", "type": "tool_call"},
            {"name": "echo", "args": {"nope": 1}, "id": "call_3", "type": "tool_call"},
        ],
    )
    out = node({"messages": [ai]}, CONFIG)["messages"]
    assert [m.tool_call_id for m in out] == ["call_1", "call_2", "call_3"]
    assert all(isinstance(m, ToolMessage) for m in out)
    assert [m.status for m in out] == ["success", "error", "error"]
    assert json.loads(str(out[0].content))["data"]["text"] == "hi"
    assert json.loads(str(out[1].content))["code"] == "not_allowed"
    assert json.loads(str(out[2].content))["code"] == "invalid_arguments"
    keys = {e.idempotency_key for e in sink.list_events("run-a")}
    assert "run-a:call_1:tool_call" in keys and "run-a:call_2:error" in keys
    assert store.get("run-a").calls_by_tool["echo"] == 1  # only the valid call was charged


def test_tool_node_ignores_state_without_tool_calls() -> None:
    gw, _, store = build()
    node = make_tool_node(gw, Agent.INVESTIGATOR, Phase.EXPLORE, ctx_for(store))
    assert node({"messages": []}, CONFIG) == {"messages": []}


def test_structured_tools_list_only_visible_tools_and_call_the_gateway() -> None:
    gw, _, store = build()
    tools = to_structured_tools(gw, Agent.INVESTIGATOR, Phase.EXPLORE, ctx_for(store))
    assert [t.name for t in tools] == ["echo"]
    ok = tools[0].invoke({"text": "yo"}, CONFIG)
    assert json.loads(ok)["data"]["text"] == "yo"
    # invalid arguments reach the gateway (not raised by LangChain) and come back structured
    bad = json.loads(tools[0].invoke({"text": "yo", "extra": 1}, CONFIG))
    assert bad["ok"] is False and bad["code"] == "invalid_arguments"
    assert tools[0].args["text"]["description"] == "Text to echo back."
