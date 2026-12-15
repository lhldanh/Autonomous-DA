"""LangChain callback handler: llm_call / tool_call / tool_result events with token usage."""

from __future__ import annotations

import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink


class EventCallbackHandler(BaseCallbackHandler):
    """Create one per node execution (`node`, `step` come from the node's config) so that the
    per-handler counter yields keys that repeat identically when the node is re-run."""

    def __init__(self, sink: EventSink, run_id: str, node: str, step: int = 0) -> None:
        self._sink = sink
        self._run_id = run_id
        self._node = node
        self._step = step
        self._n = 0
        self._starts: dict[UUID, float] = {}
        self._tools: dict[UUID, str] = {}
        self._lock = threading.Lock()

    def _key(self, kind: str) -> str:
        with self._lock:
            self._n += 1
            return f"{self._node}:{self._step}:{kind}:{self._n}"

    def _elapsed_ms(self, run_id: UUID) -> int | None:
        t0 = self._starts.pop(run_id, None)
        return None if t0 is None else int((time.perf_counter() - t0) * 1000)

    def _emit(self, etype: EventType, **kw: Any) -> None:
        self._sink.emit(self._run_id, etype, node=self._node, **kw)

    # --- LLM ---
    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        tin = tout = None
        model = (response.llm_output or {}).get("model_name")
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None)
                if usage:
                    tin = (tin or 0) + int(usage.get("input_tokens", 0))
                    tout = (tout or 0) + int(usage.get("output_tokens", 0))
        self._emit(
            EventType.LLM_CALL,
            payload={"model": model},
            input_tokens=tin,
            output_tokens=tout,
            duration_ms=self._elapsed_ms(run_id),
            idempotency_key=self._key("llm_call"),
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._emit(
            EventType.ERROR,
            payload={"source": "llm", "error_type": type(error).__name__, "message": str(error)},
            duration_ms=self._elapsed_ms(run_id),
        )

    # --- tools ---
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._starts[run_id] = time.perf_counter()
        tool = str(serialized.get("name") or kwargs.get("name") or "tool")
        self._tools[run_id] = tool
        self._emit(
            EventType.TOOL_CALL,
            payload={"tool": tool, "input": inputs if inputs is not None else input_str},
            idempotency_key=self._key("tool_call"),
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        content = getattr(output, "content", output)
        self._emit(
            EventType.TOOL_RESULT,
            payload={"tool": self._tools.pop(run_id, "tool"), "output": content},
            duration_ms=self._elapsed_ms(run_id),
            idempotency_key=self._key("tool_result"),
        )

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._emit(
            EventType.ERROR,
            payload={
                "source": "tool",
                "tool": self._tools.pop(run_id, "tool"),
                "error_type": type(error).__name__,
                "message": str(error),
            },
            duration_ms=self._elapsed_ms(run_id),
        )
