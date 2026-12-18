from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import ConfigDict

from dataworker.events import InMemoryEventSink
from dataworker.execution import ExecutionLimits, LocalArtifactStore, SafeExecutor
from dataworker.investigator import (
    InMemoryFindingsLedger,
    Investigator,
    InvestigatorConfig,
    build_investigator,
    register_finding_tools,
)
from dataworker.sql import SchemaCatalog
from dataworker.tools import Agent, Phase, PolicyGateway, RunContextStore, ToolRegistry
from dataworker.tools.sql_tools import register_sql_tools
from tests.connectors.fake import FakeConnector
from tests.tools.helpers import make_spec

RUN = "run-inv"
Step = AIMessage | Callable[[list[BaseMessage]], AIMessage] | Exception


def call(name: str, args: dict[str, Any], id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def ai(*calls: dict[str, Any], text: str = "") -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))


def tool_json(messages: Sequence[BaseMessage], index: int = -1) -> dict[str, Any]:
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    return json.loads(str(tool_msgs[index].content))


class ScriptedToolModel(BaseChatModel):
    """Plays back AI messages (with tool calls). A step may be a callable that sees the
    conversation, so a later call can cite an artifact id returned earlier."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[Any]
    seen: list[list[BaseMessage]] = []  # noqa: RUF012
    bound_history: list[list[str]] = []  # noqa: RUF012
    on_call: Callable[[int], None] | None = None
    tin: int = 10
    tout: int = 5

    @property
    def _llm_type(self) -> str:
        return "scripted-tools"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.seen.append(list(messages))
        if self.on_call:
            self.on_call(len(self.seen))
        assert self.script, "model called more often than the script allows"
        step: Any = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        msg: AIMessage = step(list(messages)) if not isinstance(step, AIMessage) else step
        msg = msg.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": self.tin,
                    "output_tokens": self.tout,
                    "total_tokens": self.tin + self.tout,
                }
            }
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        self.bound_history.append(sorted(getattr(t, "name", str(t)) for t in tools))
        return self


def script_model(*steps: Step, **kw: Any) -> ScriptedToolModel:
    return ScriptedToolModel(script=list(steps), seen=[], bound_history=[], **kw)


@dataclass
class Env:
    tmp_path: Path
    limits: ExecutionLimits = field(default_factory=lambda: ExecutionLimits(head_rows=2))
    max_result_bytes: int = 8_192

    def __post_init__(self) -> None:
        connector = FakeConnector()
        self.store = LocalArtifactStore(self.tmp_path / "artifacts")
        executor = SafeExecutor(
            connector, SchemaCatalog.from_connector(connector), self.store, self.limits
        )
        self.registry = ToolRegistry()
        register_sql_tools(self.registry, executor)
        self.ledger = InMemoryFindingsLedger()
        register_finding_tools(self.registry, self.ledger, self.store)
        # A tool the investigator may not use while executing.
        self.registry.register(
            make_spec(
                "plan_only_tool", phases=frozenset({Phase.PLAN}), agents=frozenset({Agent.PLANNER})
            )
        )
        self.sink = InMemoryEventSink()
        self.gateway = PolicyGateway(
            self.registry, self.sink, max_result_bytes=self.max_result_bytes
        )
        self.runs = RunContextStore()

    def ctx_for(self, config: RunnableConfig) -> Any:
        return self.runs.get((config.get("configurable") or {})["thread_id"])

    def investigator(
        self,
        model: BaseChatModel,
        *,
        phase: Phase = Phase.EXECUTE,
        cancel_check: Callable[[str], bool] | None = None,
        **cfg: Any,
    ) -> Investigator:
        # Scripted models stop whenever their script ends: the finalize nudge (one more model
        # turn, covered in test_finalize_nudge.py) is off here unless a test asks for it.
        cfg.setdefault("finalize_nudge", False)
        cfg.setdefault("wrap_up_hint", False)  # covered in test_wrap_up.py
        return build_investigator(
            model,
            self.gateway,
            self.ctx_for,
            sink=self.sink,
            phase=phase,
            config=InvestigatorConfig(**cfg),
            cancel_check=cancel_check,
        )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


SQL_ARGS = {"sql": "SELECT * FROM orders", "purpose": "look at all orders"}


def cite_last_artifact(claim: str = "Orders are all present in the table.") -> Step:
    """A model step that records a finding citing the artifact from the previous tool result."""

    def step(messages: list[BaseMessage]) -> AIMessage:
        artifact = tool_json(messages)["data"]["artifact_id"]
        return ai(
            call(
                "record_finding",
                {
                    "claim": claim,
                    "evidence_artifact_ids": [artifact],
                    "caveat": "Four sample rows only.",
                    "confidence": "medium",
                },
                "c2",
            )
        )

    return step
