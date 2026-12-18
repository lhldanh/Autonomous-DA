"""PolicyGateway: the single choke point between an agent and its tools.

Policy is enforced here, below the prompt: the model is only shown tools it may use, and every
call is re-checked (tool exists, allowed for this agent and phase, arguments valid and small,
budgets left) before the handler runs. Rejections are structured, never exceptions, and say
what to do next. See ``docs/tools.md`` for the guarantees and what is not covered.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.observability import span
from dataworker.tools.context import RunContext
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import (
    DEFAULT_MAX_RESULT_BYTES,
    ToolError,
    ToolErrorCode,
    ToolHandlerError,
    ToolOutcome,
    ToolResult,
    cap_data,
)
from dataworker.tools.spec import Phase, ToolCallContext, ToolSpec

log = logging.getLogger(__name__)

DEFAULT_MAX_ARGS_BYTES = 16_384
_PREVIEW_CHARS = 500


@dataclass(frozen=True, slots=True)
class HookDenial:
    """A typed refusal from a hook: its own error code and a repair hint for the agent."""

    code: str
    message: str
    repairable: bool = False
    hint: str | None = None


# (spec, validated args, run context) -> reason to refuse (a plain string becomes a
# ``budget_exceeded`` error, a ``HookDenial`` keeps its own code and hint), or None.
CallHook = Callable[[ToolSpec, BaseModel, RunContext], str | HookDenial | None]

# (spec, validated args, run context, outcome) -> extra fields for the outcome event, or None.
# Called after every call that got past argument validation, including refused ones.
CallObserver = Callable[[ToolSpec, BaseModel, RunContext, ToolOutcome], dict[str, Any] | None]


def _short(text: str, n: int = _PREVIEW_CHARS) -> str:
    return text if len(text) <= n else text[:n] + "...[truncated]"


def _error_summary(exc: ValidationError) -> str:
    """Field-level messages without echoing the offending values (they may be huge or secret)."""
    parts = []
    for err in exc.errors(include_input=False, include_url=False, include_context=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(arguments)"
        if err["type"] == "extra_forbidden":
            parts.append(f"'{loc}': unknown argument, remove it")
        elif err["type"] == "missing":
            parts.append(f"'{loc}': required argument is missing")
        else:
            parts.append(f"'{loc}': {err['msg']}")
    return "; ".join(parts)


LOW_BUDGET_CALLS = 2  # tell the model when this many calls (or fewer) of a tool remain


class PolicyGateway:
    def __init__(
        self,
        registry: ToolRegistry,
        sink: EventSink,
        *,
        max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES,
        max_args_bytes: int = DEFAULT_MAX_ARGS_BYTES,
        hooks: Sequence[CallHook] = (),
        observers: Sequence[CallObserver] = (),
    ) -> None:
        self.registry = registry
        self.sink = sink
        self.max_result_bytes = max_result_bytes
        self.max_args_bytes = max_args_bytes
        self.hooks = tuple(hooks)
        self.observers = tuple(observers)

    def with_hooks(self, *hooks: CallHook, first: bool = True) -> PolicyGateway:
        """A copy of this gateway (same registry, sink, observers and subclass) with extra hooks,
        run before the existing ones when `first`. For per-agent limits on a shared gateway."""
        clone = copy.copy(self)
        clone.hooks = (*hooks, *self.hooks) if first else (*self.hooks, *hooks)
        return clone

    # -- what the model is shown -------------------------------------------------------------

    def visible_tools(
        self, agent: str, phase: Phase | str, loaded_toolboxes: Collection[str] | None = None
    ) -> list[ToolSpec]:
        """Tools this agent may call in this phase. Everything else must not be shown."""
        ph = self._phase(phase)
        if ph is None:
            return []
        return [
            s
            for s in self.registry.list()
            if s.allows(agent, ph) and (loaded_toolboxes is None or s.toolbox in loaded_toolboxes)
        ]

    def visible_schemas(
        self, agent: str, phase: Phase | str, loaded_toolboxes: Collection[str] | None = None
    ) -> list[dict[str, Any]]:
        return self.registry.export_schemas(self.visible_tools(agent, phase, loaded_toolboxes))

    # -- the call path -----------------------------------------------------------------------

    def call(
        self,
        agent: str,
        phase: Phase | str,
        tool_name: str,
        raw_args: Any,
        run_ctx: RunContext,
        *,
        call_id: str | None = None,
    ) -> ToolOutcome:
        """Never raises for agent mistakes or handler failures; returns ToolResult or ToolError.

        Pass the model's own tool-call id as ``call_id`` so a replayed call after resume maps to
        the same events (the sink deduplicates on run id + call id).
        """
        call_id = run_ctx.distinct_call_id(
            self._call_id(call_id), self._fingerprint(agent, phase, tool_name, raw_args)
        )
        ph = self._phase(phase)
        phase_name = ph.value if ph else str(phase)[:32]
        base = {"tool": str(tool_name)[:64], "agent": agent, "phase": phase_name}

        try:
            self._emit(
                run_ctx,
                EventType.TOOL_CALL,
                call_id,
                agent,
                {
                    **base,
                    "call_id": call_id,
                    "args": self._redacted(tool_name, "args", self._args_for_event(raw_args)),
                },
            )
        except Exception:
            log.exception("tool_call event could not be recorded; refusing the call")
            return self._fail_unlogged(
                tool_name, call_id, "The audit log is unavailable, so the call was not run. Retry."
            )

        trace: dict[str, Any] = {}
        with span(
            "tool_call",
            run_id=run_ctx.run_id,
            call_id=call_id,
            agent=agent,
            phase=phase_name,
            tool=base["tool"],
        ) as sp:
            outcome = self._run(agent, ph, tool_name, raw_args, run_ctx, call_id, trace)
            sp.status(outcome.ok if isinstance(outcome, ToolResult) else False)
            if isinstance(outcome, ToolError):
                sp.set(error_code=str(outcome.code))
        extra = self._observe(outcome, run_ctx, trace)
        self._record_outcome(outcome, run_ctx, call_id, agent, base, extra)
        return outcome

    # -- internals ---------------------------------------------------------------------------

    def _run(
        self,
        agent: str,
        ph: Phase | None,
        tool_name: str,
        raw_args: Any,
        ctx: RunContext,
        call_id: str,
        trace: dict[str, Any],
    ) -> ToolOutcome:
        name = str(tool_name)[:64]

        def reject(code: ToolErrorCode | str, message: str, **kw: Any) -> ToolError:
            return ToolError(
                tool=name,
                call_id=call_id,
                code=str(getattr(code, "value", code)),
                message=message,
                **kw,
            )

        spec = self.registry.find(name) if isinstance(tool_name, str) else None
        available = (
            [s.name for s in self.visible_tools(agent, ph, ctx.loaded_toolboxes)] if ph else []
        )
        listing = ", ".join(available) if available else "none"
        if spec is None:
            return reject(
                ToolErrorCode.UNKNOWN_TOOL,
                f"There is no tool named '{name}'.",
                repairable=True,
                hint=f"Tools you can use now: {listing}.",
            )
        if ph is None or spec.name not in available:
            return reject(
                ToolErrorCode.NOT_ALLOWED,
                f"Tool '{name}' is not available to the {agent} agent in the "
                f"'{ph.value if ph else 'unknown'}' phase.",
                repairable=True,
                hint=f"Tools you can use now: {listing}.",
            )

        # Arguments: size first (cheap, before any parsing), then shape, then the schema.
        if isinstance(raw_args, str):
            if len(raw_args.encode("utf-8", errors="ignore")) > self.max_args_bytes:
                return self._too_large(name, call_id)
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                return reject(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    "Arguments are not valid JSON.",
                    repairable=True,
                    hint="Send a JSON object matching the tool's parameter schema.",
                )
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return reject(
                ToolErrorCode.INVALID_ARGUMENTS,
                "Arguments must be a JSON object of named parameters.",
                repairable=True,
                hint=self._schema_hint(spec),
            )
        try:
            size = len(json.dumps(raw_args, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            size = self.max_args_bytes + 1
        if size > self.max_args_bytes:
            return self._too_large(name, call_id)
        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return reject(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"Invalid arguments for '{name}': {_error_summary(exc)}.",
                repairable=True,
                hint=self._schema_hint(spec),
            )

        trace["spec"], trace["args"] = spec, args
        reason: str | HookDenial | None = ctx.check_budget(spec.name, ph.value)
        for hook in self.hooks:
            if reason is None:
                reason = hook(spec, args, ctx)
        if isinstance(reason, HookDenial):
            return reject(
                reason.code, reason.message, repairable=reason.repairable, hint=reason.hint
            )
        if reason is not None:
            finish = (
                "record_finding for what the evidence supports, then give your final answer "
                "and say what you could not check"
                if "record_finding" in available
                else "report what you know and say what you could not check"
            )
            return reject(
                ToolErrorCode.BUDGET_EXCEEDED,
                f"Call refused: {reason}.",
                hint=f"Do not call '{name}' again. Finish with the evidence you already have: "
                f"{finish}.",
            )

        ctx.charge_call(spec.name, ph.value)
        call_ctx = ToolCallContext(
            run_id=ctx.run_id, call_id=call_id, agent=agent, phase=ph, timeout_s=spec.timeout_s
        )
        try:
            result = spec.handler(args, call_ctx)
        except ToolHandlerError as exc:
            return ToolError(
                tool=name,
                call_id=call_id,
                code=exc.code,
                message=exc.message,
                retryable=exc.retryable,
                repairable=exc.repairable,
                hint=exc.hint,
            )
        except Exception:
            log.exception("tool %s failed", name)  # details stay in logs, not in the prompt
            return reject(
                ToolErrorCode.INTERNAL, f"Tool '{name}' failed unexpectedly.", retryable=True
            )
        if not isinstance(result, spec.result_model):
            log.error("tool %s returned %s, expected %s", name, type(result), spec.result_model)
            return reject(ToolErrorCode.INTERNAL, f"Tool '{name}' returned a malformed result.")

        if spec.rows_of is not None:
            ctx.charge_rows(spec.rows_of(result))
        full = result.model_dump(mode="json")
        data, truncated = cap_data(full, self.max_result_bytes)
        # Collected from the full result so a cut preview does not lose the ids.
        ids = [full.get("artifact_id"), *(full.get("artifact_ids") or [])]
        left = ctx.remaining_calls(spec.name, ph.value)
        return ToolResult(
            tool=name,
            call_id=call_id,
            data=data,
            truncated=truncated,
            artifact_ids=list(dict.fromkeys(i for i in ids if isinstance(i, str))),
            budget_note=_budget_note(name, left),
        )

    def _observe(
        self, outcome: ToolOutcome, ctx: RunContext, trace: dict[str, Any]
    ) -> dict[str, Any]:
        if "args" not in trace:
            return {}
        extra: dict[str, Any] = {}
        for observer in self.observers:
            try:
                extra.update(observer(trace["spec"], trace["args"], ctx, outcome) or {})
            except Exception:
                log.exception("call observer failed")
        return extra

    def _too_large(self, name: str, call_id: str) -> ToolError:
        return ToolError(
            tool=name,
            call_id=call_id,
            code=ToolErrorCode.ARGS_TOO_LARGE.value,
            message=f"Arguments for '{name}' exceed {self.max_args_bytes} bytes.",
            repairable=True,
            hint="Send shorter arguments; do not paste data into a call, refer to artifact ids.",
        )

    @staticmethod
    def _schema_hint(spec: ToolSpec) -> str:
        schema = spec.args_model.model_json_schema()
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        parts = [f"{k} ({'required' if k in required else 'optional'})" for k in props]
        return f"'{spec.name}' takes: {', '.join(parts) or 'no arguments'}."

    @staticmethod
    def _phase(phase: Phase | str) -> Phase | None:
        try:
            return Phase(phase)
        except ValueError:
            return None

    @staticmethod
    def _fingerprint(agent: Any, phase: Any, tool_name: Any, raw_args: Any) -> str:
        try:
            args = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True)
        except (TypeError, ValueError, RecursionError):
            args = repr(type(raw_args))
        text = f"{agent}\x00{phase}\x00{tool_name}\x00{args}"
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

    @staticmethod
    def _call_id(call_id: str | None) -> str:
        if not call_id:
            return uuid.uuid4().hex[:16]
        if len(call_id) > 64 or not call_id.isprintable():
            return "h" + hashlib.sha256(call_id.encode()).hexdigest()[:24]
        return call_id

    def _redacted(self, tool_name: Any, kind: str, payload: Any) -> Any:
        """Apply the tool's ``redact_event`` hook, failing closed to a placeholder."""
        spec = self.registry.find(tool_name) if isinstance(tool_name, str) else None
        if spec is None or spec.redact_event is None:
            return payload
        try:
            if isinstance(payload, str):  # unparsed arguments: JSON if possible
                try:
                    payload = json.loads(payload)
                except ValueError:
                    return {"redacted": True, "reason": "arguments were not valid JSON"}
            if not isinstance(payload, dict):
                return {"redacted": True}
            return spec.redact_event(kind, payload)
        except Exception:
            log.exception("redact_event failed for tool %s", spec.name)
            return {"redacted": True, "reason": "redaction failed"}

    def _args_for_event(self, raw_args: Any) -> Any:
        try:
            text = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, default=str)
        except (TypeError, ValueError):
            return "<unserializable>"
        if len(text) > self.max_args_bytes:
            return {"oversize_preview": _short(text), "bytes": len(text)}
        return raw_args if isinstance(raw_args, dict) else _short(text)

    def _emit(
        self,
        ctx: RunContext,
        event_type: EventType,
        call_id: str,
        agent: str,
        payload: dict[str, Any],
        duration_ms: int | None = None,
    ) -> None:
        self.sink.emit(
            ctx.run_id,
            event_type,
            node=agent,
            payload=payload,
            duration_ms=duration_ms,
            idempotency_key=f"{ctx.run_id}:{call_id}:{event_type.value}",
        )

    def _record_outcome(
        self,
        outcome: ToolOutcome,
        ctx: RunContext,
        call_id: str,
        agent: str,
        base: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        try:
            if isinstance(outcome, ToolResult):
                payload = {
                    **base,
                    "call_id": call_id,
                    "truncated": outcome.truncated,
                    "artifact_ids": outcome.artifact_ids,
                    "data": self._redacted(base["tool"], "data", outcome.data),
                    **(extra or {}),
                }
                self._emit(ctx, EventType.TOOL_RESULT, call_id, agent, payload)
            else:
                payload = {
                    **base,
                    **self._redacted(base["tool"], "error", outcome.model_dump(exclude_none=True)),
                    **(extra or {}),
                }
                self._emit(ctx, EventType.ERROR, call_id, agent, payload)
        except Exception:
            log.exception("could not record the outcome of tool call %s", call_id)

    @staticmethod
    def _fail_unlogged(tool_name: str, call_id: str, message: str) -> ToolError:
        return ToolError(
            tool=str(tool_name)[:64],
            call_id=call_id,
            code=ToolErrorCode.INTERNAL.value,
            message=message,
            retryable=True,
        )


def _budget_note(tool: str, left: int | None) -> str | None:
    if left is None or left > LOW_BUDGET_CALLS:
        return None
    if left == 0:
        return (
            f"That was the last allowed call to '{tool}'. Finish with the evidence you have "
            "(record the findings, then answer)."
        )
    return (
        f"Only {left} call{'s' if left != 1 else ''} to '{tool}' left in this run. Make each "
        "count, and be ready to finish with the evidence you have."
    )


__all__ = ["CallHook", "CallObserver", "HookDenial", "PolicyGateway"]
