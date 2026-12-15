"""Tool registry: validated registration, lookup, and JSON-schema export for function calling."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from dataworker.tools.spec import TOOL_NAME, Phase, ToolSpec


class ToolRegistrationError(ValueError):
    pass


class UnknownToolError(KeyError):
    pass


def _check_model(kind: str, name: str, model: Any) -> None:
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ToolRegistrationError(f"{name}: {kind} must be a pydantic BaseModel subclass")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        name = spec.name
        if not TOOL_NAME.fullmatch(name):
            raise ToolRegistrationError(
                f"bad tool name {name!r}: use lowercase letters, digits and underscores, "
                "2-40 chars, starting with a letter"
            )
        if name in self._tools:
            raise ToolRegistrationError(f"duplicate tool name {name!r}")
        if not spec.description.strip() or len(spec.description) > 1_000:
            raise ToolRegistrationError(f"{name}: description must be 1-1000 characters")
        _check_model("args_model", name, spec.args_model)
        _check_model("result_model", name, spec.result_model)
        if spec.args_model.model_config.get("extra") != "forbid":
            raise ToolRegistrationError(
                f"{name}: args_model must set extra='forbid' so unknown arguments are rejected"
            )
        if not spec.phases or not spec.agents:
            raise ToolRegistrationError(f"{name}: needs at least one phase and one agent")
        if not all(isinstance(p, Phase) for p in spec.phases):
            raise ToolRegistrationError(f"{name}: phases must be Phase members")
        if spec.timeout_s <= 0:
            raise ToolRegistrationError(f"{name}: timeout_s must be positive")
        if not spec.toolbox.strip():
            raise ToolRegistrationError(f"{name}: toolbox must be non-empty")
        try:
            schema = spec.args_model.model_json_schema()
            json.dumps(schema)
            spec.result_model.model_json_schema()
        except Exception as exc:
            raise ToolRegistrationError(f"{name}: model has no valid JSON schema: {exc}") from exc
        missing = [f for f, p in schema.get("properties", {}).items() if not p.get("description")]
        if missing:
            raise ToolRegistrationError(
                f"{name}: describe every argument for the LLM (missing: {', '.join(missing)})"
            )
        self._tools[name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name) from None

    def find(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def list(
        self,
        *,
        toolbox: str | None = None,
        agent: str | None = None,
        phase: Phase | None = None,
    ) -> list[ToolSpec]:
        out = [
            s
            for s in self._tools.values()
            if (toolbox is None or s.toolbox == toolbox)
            and (agent is None or agent in s.agents)
            and (phase is None or phase in s.phases)
        ]
        return sorted(out, key=lambda s: s.name)

    def toolboxes(self) -> list[str]:
        return sorted({s.toolbox for s in self._tools.values()})

    @staticmethod
    def function_schema(spec: ToolSpec) -> dict[str, Any]:
        """OpenAI-style function definition (also what LangChain's ``bind_tools`` accepts)."""
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.args_model.model_json_schema(),
            },
        }

    def export_schemas(self, specs: list[ToolSpec] | None = None) -> list[dict[str, Any]]:
        return [self.function_schema(s) for s in (specs if specs is not None else self.list())]
