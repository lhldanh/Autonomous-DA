"""`ManagedChatModel`: a BaseChatModel decorator adding retry and usage accounting.

LangGraph nodes use it like any chat model (`invoke`, `bind_tools`, structured output).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import BaseTool
from pydantic import ConfigDict

from dataworker.events.tagging import current_agent_run_id
from dataworker.execution.cancel import current_token
from dataworker.llm.cost import CostMeter
from dataworker.llm.errors import LLMRetryExhausted
from dataworker.llm.queue import LlmCallQueue, estimate_tokens
from dataworker.llm.retry import RetryPolicy, call_with_retry
from dataworker.llm.usage import UsageEvent, UsageRecorder, extract_token_counts
from dataworker.observability import span


class ManagedChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseChatModel
    recorder: UsageRecorder
    model_name: str = "unknown"
    run_id: str = "unattributed"  # placeholder for the agent_run id
    caller: str = "unlabeled"
    policy: RetryPolicy = RetryPolicy()
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = random.Random()
    # Optional shared queue (concurrency, rate limits, 429 backoff). None: calls go straight out.
    queue: LlmCallQueue | None = None
    priority: int | None = None  # None: derived from `caller`
    # Optional dollar meter: refuses a call once the run's dollar budget is used up, and prices
    # every call it makes. None: no cost accounting (the default).
    cost_meter: CostMeter | None = None

    @property
    def _llm_type(self) -> str:
        return f"managed-{self.inner._llm_type}"

    def attributed(self, *, run_id: str | None = None, caller: str | None = None):
        """Copy sharing the inner model and recorder, with a new run id / caller label."""
        return self.model_copy(
            update={
                "run_id": run_id if run_id is not None else self.run_id,
                "caller": caller if caller is not None else self.caller,
            }
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        attempts = 0
        if self.cost_meter is not None:
            self.cost_meter.admit(self.model_name, self.caller)  # raises CostBudgetExceeded

        def mark(n: int) -> None:
            nonlocal attempts
            attempts = n

        def once() -> ChatResult:
            return self.inner._generate(messages, stop, run_manager, **kwargs)

        send = once
        queue = self.queue
        if queue is not None:
            # One slot per attempt: backoff sleeps in call_with_retry happen outside the queue.
            est = estimate_tokens(messages)
            # An investigator's calls carry its agent run id; when its cancel token is set the
            # queue drops this agent's waiting calls (and only this agent's).
            agent_id = current_agent_run_id()
            token = current_token()
            if token is not None and agent_id is not None:
                token.checkpoint()
                token.on_cancel(
                    f"llm-queue:{id(queue)}", lambda: queue.cancel_agent(agent_id, self.run_id)
                )

            def send() -> ChatResult:
                return queue.call(
                    once,
                    run_id=self.run_id,
                    caller=self.caller,
                    priority=self.priority,
                    est_tokens=est,
                    actual_tokens=lambda r: sum(extract_token_counts(r)) or None,
                    agent_id=agent_id,
                )

        start = self.clock()
        with span("llm_call", run_id=self.run_id, caller=self.caller, model=self.model_name) as sp:
            try:
                result = call_with_retry(
                    send,
                    self.policy,
                    sleep=self.sleep,
                    rng=self.rng,
                    on_attempt=mark,
                )
            except Exception as exc:
                self._record(0, 0, self.clock() - start, attempts, False, exc)
                sp.set(attempts=attempts, duration_s=self.clock() - start)
                sp.status(False, type(exc).__name__)
                raise
            if not (result.llm_output or {}).get("model_name"):  # name the model for event logs
                result.llm_output = {**(result.llm_output or {}), "model_name": self.model_name}
            tin, tout = extract_token_counts(result)
            self._record(tin, tout, self.clock() - start, attempts, True, None)
            sp.set(
                input_tokens=tin,
                output_tokens=tout,
                attempts=attempts,
                duration_s=self.clock() - start,
            )
            sp.status(True)
            return result

    def _record(
        self,
        tin: int,
        tout: int,
        latency: float,
        attempts: int,
        success: bool,
        exc: Exception | None,
    ) -> None:
        error = None
        if exc is not None:
            error = type(exc).__name__ if not isinstance(exc, LLMRetryExhausted) else repr(exc)
        event = UsageEvent(
            run_id=self.run_id,
            caller=self.caller,
            model=self.model_name,
            input_tokens=tin,
            output_tokens=tout,
            latency_s=latency,
            attempts=attempts,
            success=success,
            error=error,
        )
        self.recorder.record(event)
        if self.cost_meter is not None:
            self.cost_meter.record(event)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        **kwargs: Any,
    ) -> Runnable:
        """Let the provider model format the tools, but keep calls routed through this wrapper.

        The inner model's `bind_tools` returns a RunnableBinding whose kwargs carry the
        provider-specific tool payload; we re-bind those kwargs onto `self` so retry and
        accounting still apply (they are forwarded to `inner._generate`).
        """
        bound = self.inner.bind_tools(tools, **kwargs)
        if not isinstance(bound, RunnableBinding):
            raise NotImplementedError(
                f"{type(self.inner).__name__}.bind_tools did not return a RunnableBinding"
            )
        return self.bind(**bound.kwargs)
