"""Render a run's event stream as a readable timeline.

Works on any list of `EventRecord`: from `InMemoryEventSink`, `PostgresEventSink` or an exported
demo fixture. Payloads are redacted again here (defence in depth: a sink with a custom redactor,
or an old fixture, must not leak through the printer) and clipped to one line.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from dataworker.db.models import EventType
from dataworker.events import EventRecord, default_redact
from dataworker.orchestrator import Phase

GRAPH_NODES = frozenset(p.value for p in Phase)
EVENT_LABELS = {
    EventType.NODE_START: "start",
    EventType.NODE_END: "end",
    EventType.LLM_CALL: "llm",
    EventType.TOOL_CALL: "tool",
    EventType.TOOL_RESULT: "result",
    EventType.CHECKPOINT: "ckpt",
    EventType.CANCEL_REQUESTED: "cancel?",
    EventType.CANCELLED: "cancel",
    EventType.ERROR: "ERROR",
}
DETAIL_WIDTH = 110
VERBOSE_WIDTH = 400


def clip(text: object, limit: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def fmt_duration(ms: int | None) -> str:
    if ms is None:
        return ""
    return f"{ms}ms" if ms < 1000 else f"{ms / 1000:.1f}s"


def _safe(payload: dict[str, Any]) -> dict[str, Any]:
    out = default_redact(payload)
    return out if isinstance(out, dict) else {"value": out}


def _tool_call_detail(p: dict[str, Any]) -> str:
    tool = p.get("tool", "tool")
    if "sql" in p:
        where = f"{p['step_id']} try {p['attempt']}: " if "step_id" in p else ""
        return f"{tool} {where}{clip(p['sql'], DETAIL_WIDTH)}"
    return f"{tool} {clip(p.get('input', ''), DETAIL_WIDTH)}".rstrip()


def _kind_detail(p: dict[str, Any]) -> tuple[str, str]:
    """(detail, status) for a tool_result carrying a pipeline-level `kind`."""
    kind = p["kind"]
    status = ""
    if kind == "plan_saved":
        detail = f"plan rev {p.get('rev')}: {p.get('steps')} steps"
        if isinstance(p.get("replan"), dict):
            detail += f" (replan: {p['replan'].get('trigger')})"
    elif kind == "repair_attempt":
        detail = f"repair attempt {p.get('index')}: {p.get('outcome')} ({p.get('class')})"
        status = "ok" if p.get("outcome") == "success" else "retry"
    elif kind == "repair_escalated":
        detail = f"repair gave up: {clip(p.get('reason', ''), DETAIL_WIDTH)}"
        status = "failed"
    elif kind == "verified":
        detail = f"verdict {p.get('verdict')}; steps {p.get('steps')}"
        status = "ok" if p.get("verdict") == "pass" else "replan"
    elif kind == "schema_explored":
        detail = f"{len(p.get('tables', []))} tables"
    elif kind == "run_started":
        detail = f"objective: {clip(p.get('objective', ''), DETAIL_WIDTH)}"
    elif kind == "final_report":
        detail = f"{p.get('report_kind')} report, {len(str(p.get('markdown', '')))} chars"
        status = "ok" if p.get("report_kind") == "full" else "partial"
    elif kind == "ambiguity_assumed":
        detail = f"assumed: {clip('; '.join(p.get('notes', [])), DETAIL_WIDTH)}"
    else:
        rest = {k: v for k, v in p.items() if k != "kind"}
        detail = f"{kind} {clip(json.dumps(rest, default=str), DETAIL_WIDTH)}".rstrip()
    return detail, status


def describe(event: EventRecord) -> tuple[str, str]:
    """(detail, status) of one event."""
    p = _safe(event.payload)
    t = event.event_type
    if t is EventType.NODE_START:
        return "", ""
    if t is EventType.NODE_END:
        return "", "ok"
    if t is EventType.LLM_CALL:
        tokens = f"{event.input_tokens or 0} in / {event.output_tokens or 0} out"
        model = f"{p['model']} " if p.get("model") else ""
        return f"{model}{tokens} tokens", "ok"
    if t is EventType.TOOL_CALL:
        return _tool_call_detail(p), ""
    if t is EventType.TOOL_RESULT:
        if "kind" in p:
            return _kind_detail(p)
        tool = p.get("tool", "tool")
        if p.get("status") == "error":
            reason = clip(p.get("message", ""), DETAIL_WIDTH)
            return f"{tool} {p.get('error_code', 'error')}: {reason}", "error"
        if "rows" in p:
            more = ", truncated" if p.get("truncated") else ""
            return f"{tool} {p['rows']} rows{more}, artifact {p.get('artifact_id', '-')}", "ok"
        return f"{tool} {clip(p.get('output', ''), DETAIL_WIDTH)}".rstrip(), "ok"
    if t is EventType.ERROR:
        name = p.get("error_type") or p.get("source") or "error"
        return f"{name}: {clip(p.get('message', ''), DETAIL_WIDTH)}", "ERROR"
    if t in (EventType.CANCEL_REQUESTED, EventType.CANCELLED):
        return "", "cancel"
    return clip(json.dumps(p, default=str), DETAIL_WIDTH), ""


def run_outcome(events: Sequence[EventRecord]) -> str:
    """complete | partial | failed | incomplete, from the event stream alone."""
    if any(e.event_type is EventType.CANCELLED for e in events):
        return "cancelled"
    for e in reversed(events):
        if e.event_type is EventType.TOOL_RESULT and e.payload.get("kind") == "final_report":
            return "partial" if e.payload.get("report_kind") == "partial" else "complete"
    if any(e.event_type is EventType.ERROR and e.node in GRAPH_NODES for e in events):
        return "failed"
    return "incomplete"


def render_trace(events: Sequence[EventRecord], *, verbose: bool = False) -> str:
    if not events:
        return "(no events)"
    t0 = events[0].ts
    span_ms = int((events[-1].ts - t0).total_seconds() * 1000)
    errors = sum(1 for e in events if e.event_type is EventType.ERROR)
    llm = [e for e in events if e.event_type is EventType.LLM_CALL]
    tokens = sum((e.input_tokens or 0) + (e.output_tokens or 0) for e in llm)
    lines = [
        f"Run {events[0].run_id}: {run_outcome(events)}, {len(events)} events, "
        f"{fmt_duration(span_ms) or '0ms'}, {len(llm)} llm calls ({tokens} tokens), "
        f"{errors} errors",
        "",
        f"{'SEQ':>4}  {'T+':>7}  {'PHASE':<10} {'NODE':<12} {'EVENT':<7} {'DUR':>6}  "
        f"{'STATUS':<7} DETAIL",
    ]
    phase = "-"
    for e in events:
        if e.event_type is EventType.NODE_START and e.node in GRAPH_NODES:
            phase = e.node or "-"
        detail, status = describe(e)
        inside = e.event_type not in (EventType.NODE_START, EventType.NODE_END)
        node = ("  " if inside and phase != "-" else "") + (e.node or "-")
        offset = f"+{(e.ts - t0).total_seconds():.2f}s"
        flag = " [payload truncated]" if e.payload_truncated else ""
        lines.append(
            f"{e.seq:>4}  {offset:>7}  {phase:<10} {node:<12} {EVENT_LABELS[e.event_type]:<7} "
            f"{fmt_duration(e.duration_ms):>6}  {status:<7} {detail}{flag}".rstrip()
        )
        if verbose and e.payload:
            body = clip(json.dumps(_safe(e.payload), default=str), VERBOSE_WIDTH)
            lines.append(f"{'':>4}  {'':>7}    payload: {body}")
        if e.event_type is EventType.NODE_END and e.node in GRAPH_NODES:
            phase = "-"
    return "\n".join(lines)


def events_as_json(events: Sequence[EventRecord]) -> list[dict[str, Any]]:
    return [
        {
            "seq": e.seq,
            "ts": e.ts.isoformat(),
            "type": e.event_type.value,
            "node": e.node,
            "payload": _safe(e.payload),
            "payload_truncated": e.payload_truncated,
            "input_tokens": e.input_tokens,
            "output_tokens": e.output_tokens,
            "duration_ms": e.duration_ms,
        }
        for e in events
    ]
