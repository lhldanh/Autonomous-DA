"""The ``context_built`` run event: one per context build, with per-section token usage and what
was truncated, compacted or dropped. Telemetry never breaks a run."""

from __future__ import annotations

import contextlib
from typing import Any

from dataworker.context.builder import BuiltContext

EVENT_KIND_CONTEXT_BUILT = "context_built"


def context_built_payload(
    built: BuiltContext, *, agent: str | None = None, source: str = "prompt"
) -> dict[str, Any]:
    payload = built.report.to_event()
    sections = payload["sections"]
    payload["truncated"] = [
        s["name"] for s in sections if s["actions_total"] and s["status"] != "dropped"
    ]
    payload.update(
        {
            "kind": EVENT_KIND_CONTEXT_BUILT,
            "agent": agent or built.agent,
            "source": source,
            "excluded": list(built.excluded),
        }
    )
    return payload


def history_context_payload(stats: Any, *, agent: str) -> dict[str, Any]:
    """``context_built`` payload of a message-history compaction (``CompactionStats`` of
    ``investigator.compaction``, duck-typed): tokens before and after, what became a digest.
    ``total_tokens`` is what is sent after compaction and ``budget`` the limit it is held to;
    ``over_budget`` says it still exceeds it (only the task / brief and pinned messages are
    never rewritten), ``forced_*`` which digests were needed only because of that limit."""
    compacted = ["tool_messages"] * bool(stats.digested_tool) + ["ai_messages"] * bool(
        stats.digested_ai
    )
    return {
        "kind": EVENT_KIND_CONTEXT_BUILT,
        "agent": agent,
        "source": "history",
        "budget": stats.budget_tokens,
        "total_tokens": stats.tokens_after,
        "original_tokens": stats.tokens_before,
        "kept_verbatim_messages": stats.kept_verbatim,
        "compacted": compacted,
        "truncated": compacted,
        "over_budget": bool(stats.tokens_after > stats.budget_tokens),
        "forced_digests": len(getattr(stats, "forced_tool", ()))
        + len(getattr(stats, "forced_ai", ())),
        "dropped": [],
        "excluded": [],
        "digested_tool_calls": list(stats.digested_tool),
        "digested_ai_messages": list(stats.digested_ai),
    }


def emit_context_built(
    sink: Any,
    run_id: str | None,
    built: BuiltContext,
    *,
    node: str | None = None,
    agent: str | None = None,
    source: str = "prompt",
) -> None:
    """Emit through any ``EventSink``; a no-op without a sink or run id."""
    if sink is None or not run_id:
        return
    from dataworker.db.models import EventType

    with contextlib.suppress(Exception):
        sink.emit(
            run_id,
            EventType.TOOL_RESULT,
            node=node,
            payload=context_built_payload(built, agent=agent, source=source),
        )


__all__ = [
    "EVENT_KIND_CONTEXT_BUILT",
    "context_built_payload",
    "emit_context_built",
    "history_context_payload",
]
