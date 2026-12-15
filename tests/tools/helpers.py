from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dataworker.tools import (
    Agent,
    CostClass,
    Phase,
    SideEffect,
    ToolCallContext,
    ToolRegistry,
    ToolSpec,
)


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Text to echo back.", max_length=100)
    times: int = Field(default=1, ge=1, le=5, description="Repeat count.")


class EchoResult(BaseModel):
    text: str
    rows: int = 0
    artifact_id: str | None = None


def make_spec(name: str = "echo", **kw: Any) -> ToolSpec:
    def handler(args: EchoArgs, ctx: ToolCallContext) -> EchoResult:
        return EchoResult(text=args.text * args.times, rows=args.times)

    base: dict[str, Any] = {
        "name": name,
        "description": "Echo text.",
        "args_model": EchoArgs,
        "result_model": EchoResult,
        "handler": handler,
        "side_effect": SideEffect.READ_ONLY,
        "phases": frozenset({Phase.EXPLORE}),
        "agents": frozenset({Agent.INVESTIGATOR}),
        "cost": CostClass.FREE,
    }
    base.update(kw)
    return ToolSpec(**base)


def make_registry(*specs: ToolSpec) -> ToolRegistry:
    reg = ToolRegistry()
    for s in specs or (make_spec(),):
        reg.register(s)
    return reg
