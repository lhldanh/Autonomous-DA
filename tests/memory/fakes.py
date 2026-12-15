"""Offline helpers for the reflect / memory-context tests (no network, no real model)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from dataworker.events import InMemoryEventSink
from dataworker.memory import (
    InMemoryMemoryStore,
    MemoryManager,
    MemoryStatus,
    StaticEvidenceChecker,
)
from dataworker.memory.models import Memory, MemoryKind, content_sha256

WS = "ws_test"
RUN = "run_1"
T0 = datetime(2026, 12, 1, tzinfo=UTC)


class ScriptedChat(BaseChatModel):
    """Replies from a fixed list, in order; records every prompt. An exception instance in the
    script is raised instead of returned."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    replies: list[Any]
    calls: list[list[BaseMessage]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("script exhausted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        raise NotImplementedError


def scripted(*replies: Any) -> ScriptedChat:
    return ScriptedChat(replies=list(replies), calls=[])


def reply(*memories: dict[str, Any]) -> str:
    return "```json\n" + json.dumps({"memories": list(memories)}) + "\n```"


def draft(kind: str, key: str, content: str, evidence: list[str], confidence: float = 0.7):
    return {
        "kind": kind,
        "key": key,
        "content": content,
        "confidence": confidence,
        "evidence": evidence,
    }


def make_manager(
    *,
    store: InMemoryMemoryStore | None = None,
    evidence: StaticEvidenceChecker | None = None,
    sink: InMemoryEventSink | None = None,
    **kw: Any,
) -> MemoryManager:
    return MemoryManager(
        store or InMemoryMemoryStore(),
        evidence=evidence or StaticEvidenceChecker(),
        sink=sink,
        **kw,
    )


def approved(
    id: str,
    key: str,
    content: str,
    *,
    ws: str = WS,
    kind: MemoryKind = MemoryKind.DATA_QUIRK,
    status: MemoryStatus = MemoryStatus.APPROVED,
) -> Memory:
    """A stored row as if a human had approved it (inserted straight into the test store)."""
    return Memory(
        id=id,
        workspace_id=ws,
        kind=kind,
        key=key,
        status=status,
        content=content,
        content_sha256=content_sha256(kind, content),
        confidence=0.8,
        created_at=T0,
        updated_at=T0,
    )
