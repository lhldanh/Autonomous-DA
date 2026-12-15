from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field

from dataworker.tools import Phase, ToolRegistrationError, ToolRegistry, UnknownToolError
from tests.tools.helpers import EchoArgs, EchoResult, make_registry, make_spec


def test_register_get_list_and_filters() -> None:
    reg = make_registry(
        make_spec("a_tool"),
        make_spec("b_tool", toolbox="extra", phases=frozenset({Phase.PLAN})),
    )
    assert reg.get("a_tool").name == "a_tool"
    assert [s.name for s in reg.list()] == ["a_tool", "b_tool"]
    assert [s.name for s in reg.list(toolbox="extra")] == ["b_tool"]
    assert [s.name for s in reg.list(phase=Phase.PLAN)] == ["b_tool"]
    assert [s.name for s in reg.list(agent="nobody")] == []
    assert reg.toolboxes() == ["core", "extra"]
    assert "a_tool" in reg and len(reg) == 2


def test_unknown_get_raises_and_find_returns_none() -> None:
    reg = make_registry()
    with pytest.raises(UnknownToolError):
        reg.get("nope")
    assert reg.find("nope") is None


def test_duplicate_name_rejected() -> None:
    reg = make_registry()
    with pytest.raises(ToolRegistrationError, match="duplicate"):
        reg.register(make_spec())


@pytest.mark.parametrize("name", ["", "A", "1abc", "has-dash", "x", "a" * 41, "spa ce"])
def test_bad_names_rejected(name: str) -> None:
    with pytest.raises(ToolRegistrationError, match="bad tool name"):
        ToolRegistry().register(make_spec(name))


def test_args_model_must_forbid_extra() -> None:
    class Lax(BaseModel):
        x: int = Field(description="x")

    with pytest.raises(ToolRegistrationError, match="extra='forbid'"):
        ToolRegistry().register(make_spec(args_model=Lax))


def test_every_argument_needs_a_description() -> None:
    class Undescribed(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: int

    with pytest.raises(ToolRegistrationError, match="missing: x"):
        ToolRegistry().register(make_spec(args_model=Undescribed))


def test_non_model_and_bad_fields_rejected() -> None:
    with pytest.raises(ToolRegistrationError, match="BaseModel"):
        ToolRegistry().register(make_spec(args_model=dict))
    with pytest.raises(ToolRegistrationError, match="BaseModel"):
        ToolRegistry().register(make_spec(result_model=int))
    with pytest.raises(ToolRegistrationError, match="description"):
        ToolRegistry().register(make_spec(description="  "))
    with pytest.raises(ToolRegistrationError, match="phase and one agent"):
        ToolRegistry().register(make_spec(phases=frozenset()))
    with pytest.raises(ToolRegistrationError, match="phase and one agent"):
        ToolRegistry().register(make_spec(agents=frozenset()))
    with pytest.raises(ToolRegistrationError, match="timeout"):
        ToolRegistry().register(make_spec(timeout_s=0))
    with pytest.raises(ToolRegistrationError, match="Phase members"):
        ToolRegistry().register(make_spec(phases=frozenset({"explore"})))


def test_schema_export_for_function_calling() -> None:
    reg = make_registry()
    [fn] = reg.export_schemas()
    assert fn["type"] == "function"
    f = fn["function"]
    assert f["name"] == "echo" and f["description"] == "Echo text."
    params = f["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["properties"]) == {"text", "times"}
    assert params["required"] == ["text"]
    assert EchoArgs.model_json_schema() == params and EchoResult
