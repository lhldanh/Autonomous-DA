"""The only module that knows about LangChain/LangGraph message and tool types.

``make_tool_node`` returns a node callable shaped like LangGraph's ``ToolNode`` (reads the last
AI message's tool calls from ``state['messages']`` and returns ``{'messages': [ToolMessage]}``),
but every call goes through :class:`PolicyGateway`. ``to_structured_tools`` gives the matching
``StructuredTool`` list for ``llm.bind_tools``: it contains only the tools visible to that agent
in that phase.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from dataworker.tools.context import RunContext
from dataworker.tools.gateway import PolicyGateway
from dataworker.tools.results import ToolError
from dataworker.tools.spec import Phase, ToolSpec

RunContextFor = Callable[[RunnableConfig], RunContext]


def _structured(
    gateway: PolicyGateway, spec: ToolSpec, agent: str, phase: Phase, ctx_for: RunContextFor
) -> StructuredTool:
    def run(config: RunnableConfig, **kwargs: Any) -> str:
        outcome = gateway.call(agent, phase, spec.name, kwargs, ctx_for(config))
        return outcome.render(gateway.max_result_bytes)

    # A JSON-schema dict (not the pydantic class) so LangChain does not validate arguments
    # itself: invalid arguments must reach the gateway and come back as a ToolError.
    return StructuredTool.from_function(
        func=run,
        name=spec.name,
        description=spec.description,
        args_schema=spec.args_model.model_json_schema(),
        infer_schema=False,
    )


def to_structured_tools(
    gateway: PolicyGateway,
    agent: str,
    phase: Phase,
    ctx_for: RunContextFor,
    loaded_toolboxes: Collection[str] | None = None,
) -> list[StructuredTool]:
    return [
        _structured(gateway, s, agent, phase, ctx_for)
        for s in gateway.visible_tools(agent, phase, loaded_toolboxes)
    ]


def make_tool_node(
    gateway: PolicyGateway, agent: str, phase: Phase, ctx_for: RunContextFor
) -> Callable[[dict[str, Any], RunnableConfig], dict[str, list[ToolMessage]]]:
    def node(state: dict[str, Any], config: RunnableConfig) -> dict[str, list[ToolMessage]]:
        messages: list[AnyMessage] = state.get("messages", [])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage):
            return {"messages": []}
        ctx = ctx_for(config)
        out: list[ToolMessage] = []
        for tc in last.tool_calls:
            outcome = gateway.call(
                agent, phase, tc["name"], tc.get("args"), ctx, call_id=tc.get("id")
            )
            out.append(
                ToolMessage(
                    content=outcome.render(gateway.max_result_bytes),
                    tool_call_id=tc.get("id") or outcome.call_id,
                    name=tc["name"],
                    status="error" if isinstance(outcome, ToolError) else "success",
                )
            )
        return {"messages": out}

    return node
