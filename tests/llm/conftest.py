from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel, RetryPolicy


class HttpError(Exception):
    def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.headers = headers or {}


class ScriptedChatModel(BaseChatModel):
    """Plays back a script: exceptions are raised, strings become AI replies."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[Any]
    calls: list[dict[str, Any]] = []  # noqa: RUF012
    tin: int = 10
    tout: int = 5

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        msg = AIMessage(
            content=item,
            usage_metadata={
                "input_tokens": self.tin,
                "output_tokens": self.tout,
                "total_tokens": self.tin + self.tout,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        return self.bind(tools=[getattr(t, "name", str(t)) for t in tools], **kwargs)


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def recorder() -> InMemoryUsageRecorder:
    return InMemoryUsageRecorder()


@pytest.fixture
def make_model(fake_time: FakeTime, recorder: InMemoryUsageRecorder):
    def _make(script: list[Any], policy: RetryPolicy | None = None, **kw: Any) -> ManagedChatModel:
        import random

        return ManagedChatModel(
            inner=ScriptedChatModel(script=script, calls=[]),
            recorder=recorder,
            model_name="fake-model",
            policy=policy or RetryPolicy(max_attempts=4, base_delay_s=1, max_delay_s=8),
            clock=fake_time.clock,
            sleep=fake_time.sleep,
            rng=random.Random(0),
            **kw,
        )

    return _make
