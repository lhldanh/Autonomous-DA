"""Render a run's event stream as a readable timeline.

Works on any list of `EventRecord`: from `InMemoryEventSink`, `PostgresEventSink` or an exported
demo fixture. Payloads are redacted again here (defence in depth: a sink with a custom redactor,
or an old fixture, must not leak through the printer) and clipped to one line.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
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


def _num(value: Any, default: str = "?") -> str:
    return default if value is None else str(value)


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _usd(value: Any) -> str:
    return "?" if not isinstance(value, int | float) else f"${value:.4f}".rstrip("0").rstrip(".")


def _orchestrator_started(p: dict[str, Any]) -> tuple[str, str]:
    return f"orchestrator started: up to {_num(p.get('max_turns'))} turns", ""


def _orchestrator_decision(p: dict[str, Any]) -> tuple[str, str]:
    head = f"orchestrator turn {_num(p.get('turn'))}: {p.get('tool', '?')}"
    args = p.get("args")
    if args:
        head += f" {clip(json.dumps(args, default=str, sort_keys=True), 60)}"
    if p.get("reason"):
        head += f" - {clip(p['reason'], 80)}"
    if p.get("ok") is False:
        return f"{head} (refused: {p.get('code') or 'error'})", "retry"
    return head, "ok"


def _orchestrator_stopped(p: dict[str, Any]) -> tuple[str, str]:
    detail = (
        f"orchestrator stopped: {_num(p.get('reason'))} after {_num(p.get('turns'))} turns, "
        f"{_num(p.get('spawned'))} spawned"
    )
    if p.get("fallback"):
        detail += ", deterministic scheduler takes over"
    return detail, "failed" if p.get("error") else "ok"


def _investigator_cancelled(p: dict[str, Any]) -> tuple[str, str]:
    detail = f"investigator {p.get('step_id', '?')} cancelled: {_num(p.get('reason'))}"
    if not p.get("started"):
        detail += ", before it started"
    if p.get("interrupted"):
        detail += f", interrupted {len(p['interrupted'])} operation(s)"
    if p.get("abandoned"):
        detail += ", abandoned (ignored the stop)"
    return detail, "cancel"


def _investigator_stuck(p: dict[str, Any]) -> tuple[str, str]:
    detail = f"investigator stuck ({_num(p.get('detector'))}, rung {_num(p.get('rung'))})"
    detail += f": {clip(p.get('pattern', ''), 80)}"
    if p.get("narrowed_tools"):
        detail += f"; narrowed tools: {', '.join(map(str, p['narrowed_tools']))}"
    return detail, "retry"


def _context_built(p: dict[str, Any]) -> tuple[str, str]:
    truncated = p.get("truncated")
    n = len(truncated) if isinstance(truncated, list) else 0
    detail = (
        f"context {p.get('agent', '?')}: {_num(p.get('total_tokens'))}/{_num(p.get('budget'))} "
        f"tokens, {n} truncated"
    )
    if p.get("over_budget"):
        detail += " (OVER BUDGET)"
    return detail, ""


def _cost_budget(p: dict[str, Any]) -> tuple[str, str]:
    detail = f"cost after {p.get('phase', '?')}: {_usd(p.get('spent_usd'))}"
    if p.get("max_usd") is not None:
        detail += f" of {_usd(p['max_usd'])}"
    if p.get("status") and p["status"] != "ok":
        detail += f" ({p['status']})"
    return detail, ""


def _plan_critique(p: dict[str, Any]) -> tuple[str, str]:
    if p.get("verdict") == "revise_failed":
        return f"plan critique rev {_num(p.get('rev'))}: revision failed", "failed"
    detail = (
        f"plan critique round {_num(p.get('round'))} rev {_num(p.get('rev'))}: "
        f"{_num(p.get('verdict'))}, {_num(p.get('n_issues'), '0')} issues"
    )
    return detail, "replan" if p.get("verdict") == "revise" else "ok"


def _replan_triggered(p: dict[str, Any]) -> tuple[str, str]:
    detail = f"replan triggered: {_num(p.get('trigger'))}"
    if p.get("reason"):
        detail += f" ({clip(p['reason'], 80)})"
    return detail, "replan"


def _verification_skipped(p: dict[str, Any]) -> tuple[str, str]:
    return f"verification skipped: {_num(p.get('level'))} ({_num(p.get('reason'))})", ""


def _memory_used(p: dict[str, Any]) -> tuple[str, str]:
    memories = _list(p.get("memories"))
    keys = ", ".join(str(m.get("key", "?")) for m in memories if isinstance(m, dict))
    return f"used {len(memories)} memories: {clip(keys, DETAIL_WIDTH)}".rstrip(": "), "ok"


def _scratchpad_note(p: dict[str, Any]) -> tuple[str, str]:
    text = p.get("note") or p.get("text") or p.get("content") or ""
    return f"scratchpad note: {clip(text, DETAIL_WIDTH)}".rstrip(": "), ""


def _sql_cache_hit(p: dict[str, Any]) -> tuple[str, str]:
    how = "coalesced with an in-flight query" if p.get("coalesced") else "served from cache"
    return f"sql cache hit ({how}), artifact {p.get('artifact_id', '-')}", "ok"


def _tool_narrowing(p: dict[str, Any]) -> tuple[str, str]:
    selected = _list(p.get("selected"))
    shown = clip(", ".join(map(str, selected)), 80)
    head = f"tools narrowed to {len(selected)} of {_num(p.get('allowed'))} (k={_num(p.get('k'))})"
    return f"{head}: {shown}", ""


def _finalize_nudge(p: dict[str, Any]) -> tuple[str, str]:
    who, step = p.get("agent", "?"), _num(p.get("step"))
    return f"finalize nudge: {who} stopped with no finding (step {step})", "retry"


def _wrap_up_hint(p: dict[str, Any]) -> tuple[str, str]:
    return (
        f"wrap-up hint: {p.get('agent', '?')} step {_num(p.get('step'))}, "
        f"{_num(p.get('tokens_left'))} tokens left"
    ), "retry"


def _step_stopped_early(p: dict[str, Any]) -> tuple[str, str]:
    detail = (
        f"step {_num(p.get('step_id'))} stopped early ({_num(p.get('stop_reason'))}) "
        f"with {_num(p.get('findings'), '0')} finding(s), counted as done"
    )
    if p.get("caveat"):
        detail += f": {clip(p['caveat'], 80)}"
    return detail, "retry"


def _finding_deduplicated(p: dict[str, Any]) -> tuple[str, str]:
    return f"finding {_num(p.get('dropped'))} dropped, same as {_num(p.get('kept'))}", ""


def _synthesis_built(p: dict[str, Any]) -> tuple[str, str]:
    detail = (
        f"answer synthesized: {_num(p.get('key_points'), '0')} key points, "
        f"{_num(p.get('dropped_sentences'), '0')} dropped, confidence {_num(p.get('confidence'))}, "
        f"{_num(p.get('tokens'), '0')} tokens"
    )
    return detail, "retry" if p.get("fallback") else "ok"


def _synthesis_fallback(p: dict[str, Any]) -> tuple[str, str]:
    return f"answer fell back to the findings: {clip(p.get('reason', ''), DETAIL_WIDTH)}", "retry"


# kind -> (detail, status) for tool_result events; unknown kinds use the generic line.
_KIND_RENDERERS: dict[str, Callable[[dict[str, Any]], tuple[str, str]]] = {
    "orchestrator_started": _orchestrator_started,
    "orchestrator_decision": _orchestrator_decision,
    "orchestrator_stopped": _orchestrator_stopped,
    "investigator_cancelled": _investigator_cancelled,
    "investigator_stuck": _investigator_stuck,
    "context_built": _context_built,
    "cost_budget": _cost_budget,
    "plan_critique": _plan_critique,
    "replan_triggered": _replan_triggered,
    "verification_skipped": _verification_skipped,
    "memory_used": _memory_used,
    "scratchpad_note": _scratchpad_note,
    "sql_cache_hit": _sql_cache_hit,
    "tool_narrowing": _tool_narrowing,
    "finalize_nudge": _finalize_nudge,
    "wrap_up_hint": _wrap_up_hint,
    "step_stopped_early": _step_stopped_early,
    "finding_deduplicated": _finding_deduplicated,
    "synthesis_built": _synthesis_built,
    "synthesis_fallback": _synthesis_fallback,
}


def _kind_detail(p: dict[str, Any]) -> tuple[str, str]:
    """(detail, status) for a tool_result carrying a pipeline-level `kind`."""
    kind = p["kind"]
    status = ""
    if kind == "plan_saved":
        detail = f"plan rev {p.get('rev')}: {p.get('steps')} steps"
        if isinstance(p.get("replan"), dict):
            detail += f" (replan: {p['replan'].get('trigger')})"
    elif kind == "repair_attempt":
        tool = f" [{p['tool']}]" if p.get("tool") else ""
        detail = f"repair attempt {p.get('index')}{tool}: {p.get('outcome')} ({p.get('class')})"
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
    elif kind in _KIND_RENDERERS:
        detail, status = _KIND_RENDERERS[kind](p)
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
            reason = _error_message(p)
            return f"{tool} {p.get('error_code', 'error')}: {reason}", "error"
        if "rows" in p:
            more = ", truncated" if p.get("truncated") else ""
            return f"{tool} {p['rows']} rows{more}, artifact {p.get('artifact_id', '-')}", "ok"
        return f"{tool} {clip(p.get('output', ''), DETAIL_WIDTH)}".rstrip(), "ok"
    if t is EventType.ERROR:
        name = p.get("error_type") or p.get("source") or p.get("code") or "error"
        return f"{name}: {_error_message(p)}", "ERROR"
    if t in (EventType.CANCEL_REQUESTED, EventType.CANCELLED):
        return "", "cancel"
    return clip(json.dumps(p, default=str), DETAIL_WIDTH), ""


def _error_message(p: Mapping[str, Any]) -> str:
    """The message of an error event, never empty. Some tools keep the text out of the log (it may
    quote the model's code) and record only its size."""
    text = p.get("message")
    if isinstance(text, str) and text.strip():
        return clip(text, DETAIL_WIDTH)
    tool = f"{p['tool']} " if p.get("tool") else ""
    size = p.get("message_chars")
    if isinstance(size, int) and size > 0:
        return f"{tool}message withheld from the log ({size} chars)"
    return f"{tool}no message recorded"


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
