"""Stuck detection and the loop-breaker ladder of the investigator (`PIPELINE_STUCK_DETECTION`).

The ReAct loop stops on hard caps only; this module gives it a notion of being STUCK. Everything
here is deterministic and works on the investigator's own history, a small log of one record per
tool call (kept in the graph state, so context compaction cannot erase it):

* ``repeat``       the same tool with normalized-identical arguments N times in a row, and the
                   same result each time (a repeat after the data changed is legitimate);
* ``error_loop``   N failed calls of the same error class since the last successful call;
* ``oscillation``  the calls alternate A, B, A, B ... between two states whose results do not
                   change;
* ``no_progress``  K consecutive results that add nothing: no new result content (artifact ids
                   are per call, so novelty is judged by what the artifact holds: rows, row
                   count, columns) and no recorded finding.

Ladder (``rung`` counts firings of any detector, in order, and never goes down): 1 a corrective
hint listing what was already tried, 2 the repeating tool is taken away for one turn, 3 the
investigation stops with `StopReason.STUCK` and a caveat that states the pattern and what was
tried. Nothing here invents evidence: the caveat is built from the log alone.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from dataworker.context.builder import ContextBuilder
from dataworker.context.isolation import AgentType, build_isolated
from dataworker.context.layout import SYSTEM_RULES
from dataworker.context.sections import Section

EVENT_STUCK = "investigator_stuck"
RECORD_FINDING_TOOL = "record_finding"
MAX_RUNG = 3
MAX_LOG = 48
_BRIEF_CHARS = 110
_HINT_TRIED = 6
_HINT_BUDGET_TOKENS = 2_000
MAX_CAVEAT_CHARS = 280  # the ledger caps a caveat at 300

DETECTOR_REPEAT = "repeat"
DETECTOR_ERRORS = "error_loop"
DETECTOR_OSCILLATION = "oscillation"
DETECTOR_NO_PROGRESS = "no_progress"

# Arguments that only explain a call; two calls that differ in them alone are the same call.
_EXPLAIN_KEYS = frozenset({"purpose", "reason", "description", "note", "rationale"})
_SQL_KEYS = frozenset({"sql", "query", "statement", "where", "condition", "expression"})
_NAME_KEYS = frozenset({"table", "tables"})
# Result fields that differ on every call without the result being different.
_VOLATILE_KEYS = frozenset(
    {
        "artifact_id",
        "artifact_ids",
        "call_id",
        "provenance",
        "query_id",
        "duration_ms",
        "elapsed_ms",
        "elapsed_s",
        "created_at",
        "timestamp",
        "cached",
    }
)
_ART_ID = re.compile(r"art-[0-9a-f]{20}")
_WS = re.compile(r"\s+")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT = re.compile(r"^\s*--.*$", re.M)
_PUNCT = re.compile(r"\s*([,()=<>])\s*")


# -- normalization -------------------------------------------------------------------------
def normalize_sql(sql: str) -> str:
    """Whitespace, case, comments, a trailing `;` and the spacing around `, ( ) = < >` do not
    make a different query."""
    text = _LINE_COMMENT.sub(" ", _BLOCK_COMMENT.sub(" ", sql))
    text = _PUNCT.sub(r"\1", _WS.sub(" ", text).strip())
    return text.rstrip("; ").lower()


def _canon(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {
            str(k): _canon(v, str(k))
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if str(k) not in _EXPLAIN_KEYS
        }
    if isinstance(value, list | tuple):
        return [_canon(v, key) for v in value]
    if isinstance(value, str):
        if key in _SQL_KEYS:
            return normalize_sql(value)
        text = _WS.sub(" ", value).strip()
        return text.casefold() if key in _NAME_KEYS else text
    return value


def normalize_args(args: Any) -> str:
    """Canonical text of a call's arguments: JSON keys sorted, whitespace collapsed, SQL and
    table names case-folded, explanatory fields (`purpose` ...) ignored."""
    return json.dumps(_canon(args), sort_keys=True, separators=(",", ":"), default=str)


def call_signature(tool: str, args: Any) -> str:
    return hashlib.sha256(f"{tool}|{normalize_args(args)}".encode()).hexdigest()[:12]


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_volatile(v) for k, v in value.items() if k not in _VOLATILE_KEYS}
    if isinstance(value, list):
        return [_strip_volatile(v) for v in value]
    return value


def _loads(content: str) -> Any:
    try:
        return json.loads(content)
    except ValueError:
        return None


def result_fingerprint(content: str) -> str:
    """What a result says, without the ids and timings that differ on every call."""
    data = _loads(content)
    if data is None:
        text = _ART_ID.sub("ART", content)
    else:
        text = json.dumps(_strip_volatile(data), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def error_class(content: str) -> str:
    data = _loads(content)
    if isinstance(data, dict) and isinstance(data.get("code"), str):
        return str(data["code"])
    return "error"


def _artifacts(content: str) -> list[str]:
    return sorted(set(_ART_ID.findall(content)))


def _clip(text: str, n: int) -> str:
    text = _WS.sub(" ", text).strip()
    return text if len(text) <= n else text[: n - 3] + "..."


def _brief(tool: str, args: Any) -> str:
    shown = args
    if isinstance(args, dict):
        shown = {k: v for k, v in args.items() if k not in _EXPLAIN_KEYS}
        sql = next((shown[k] for k in _SQL_KEYS if isinstance(shown.get(k), str)), None)
        if sql is not None:
            return f"{tool} {_clip(sql, _BRIEF_CHARS)}"
    return f"{tool} {_clip(json.dumps(shown, default=str, sort_keys=True), _BRIEF_CHARS)}"


# -- the call log ------------------------------------------------------------------------------
# One plain dict per tool call (JSON-safe: it lives in the checkpointed graph state):
#   id, tool, sig, brief, ok, err (error class or ""), fp (result fingerprint),
#   found (a finding was recorded), progress (the result added something new)
Record = dict[str, Any]


def records_from_round(
    ai: AIMessage, results: list[ToolMessage], log: list[Record]
) -> list[Record]:
    """Log records for one tool round (the calls of `ai` and their answers, in call order)."""
    by_id = {m.tool_call_id: m for m in results}
    seen = {r["fp"] for r in log if r["ok"]}
    out: list[Record] = []
    calls: list[tuple[str, str, Any]] = [
        (str(tc.get("id") or ""), tc["name"], tc.get("args")) for tc in ai.tool_calls
    ]
    calls += [
        (str(bad.get("id") or "invalid"), str(bad.get("name") or "unknown"), bad.get("args"))
        for bad in ai.invalid_tool_calls
    ]
    for cid, tool, args in calls:
        msg = by_id.get(cid)
        if msg is None:
            continue
        content = str(msg.content)
        ok = msg.status != "error"
        fp = result_fingerprint(content)
        found = ok and tool == RECORD_FINDING_TOOL
        out.append(
            {
                "id": cid,
                "tool": tool,
                "sig": call_signature(tool, args),
                "brief": _brief(tool, args),
                "ok": ok,
                "err": "" if ok else error_class(content),
                "fp": fp,
                "found": found,
                "progress": found or (ok and fp not in seen),
            }
        )
        if ok:
            seen.add(fp)
    return out


# -- detectors ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    detector: str
    tool: str  # the tool that repeats (what rung 2 takes away)
    evidence: tuple[str, ...]  # call ids
    pattern: str  # one line, for the hint, the caveat and the event


def _trailing_same(log: list[Record]) -> list[Record]:
    """The newest records that share the last one's call signature AND result."""
    last = log[-1]
    run: list[Record] = []
    for r in reversed(log):
        if r["sig"] != last["sig"] or r["fp"] != last["fp"]:
            break
        run.append(r)
    run.reverse()
    return run


def _repeat(log: list[Record], n: int) -> Detection | None:
    run = _trailing_same(log)
    if len(run) < n:
        return None
    last = run[-1]
    return Detection(
        DETECTOR_REPEAT,
        last["tool"],
        tuple(r["id"] for r in run[-n:]),
        f"the same {last['tool']} call was made {len(run)} times with the same result "
        f"({_clip(last['brief'], 70)})",
    )


def _errors(log: list[Record], n: int) -> Detection | None:
    since: list[Record] = []
    for r in reversed(log):
        if r["ok"]:
            break
        since.append(r)
    since.reverse()
    if not since:
        return None
    cls = since[-1]["err"]
    same = [r for r in since if r["err"] == cls]
    if len(same) < n:
        return None
    return Detection(
        DETECTOR_ERRORS,
        same[-1]["tool"],
        tuple(r["id"] for r in same[-n:]),
        f"{len(same)} calls failed with `{cls}` and none succeeded since "
        f"(last: {_clip(same[-1]['brief'], 70)})",
    )


def _oscillation(log: list[Record], length: int) -> Detection | None:
    if len(log) < length:
        return None
    tail = log[-length:]
    a, b = tail[-2], tail[-1]
    if a["sig"] == b["sig"]:
        return None
    for i, r in enumerate(reversed(tail)):
        want = b if i % 2 == 0 else a
        if r["sig"] != want["sig"] or r["fp"] != want["fp"]:
            return None
    return Detection(
        DETECTOR_OSCILLATION,
        b["tool"],
        tuple(r["id"] for r in tail),
        f"the calls alternate between `{_clip(a['brief'], 50)}` and `{_clip(b['brief'], 50)}` "
        f"({length} calls) without the results changing",
    )


def _no_progress(log: list[Record], k: int) -> Detection | None:
    if len(log) < k or any(r["progress"] for r in log[-k:]):
        return None
    tail = log[-k:]
    return Detection(
        DETECTOR_NO_PROGRESS,
        tail[-1]["tool"],
        tuple(r["id"] for r in tail),
        f"the last {k} tool results added nothing new (no new result content, no finding recorded)",
    )


def detect(
    log: list[Record],
    *,
    repeat_n: int,
    error_n: int,
    no_progress_k: int,
    oscillation_len: int,
) -> Detection | None:
    """The first detector that fires on the newest records, in the order repeat, error loop,
    oscillation, no progress; None when the loop is healthy."""
    if not log:
        return None
    return (
        _repeat(log, repeat_n)
        or _errors(log, error_n)
        or _oscillation(log, oscillation_len)
        or _no_progress(log, no_progress_k)
    )


# -- hint, caveat, event ------------------------------------------------------------------------
def tried(log: list[Record], limit: int = _HINT_TRIED) -> list[str]:
    """What was tried, newest last: distinct calls with how often each was made."""
    counts: dict[str, int] = {}
    order: dict[str, str] = {}
    for r in log:
        counts[r["sig"]] = counts.get(r["sig"], 0) + 1
        order[r["sig"]] = r["brief"]
    sigs = list(order)[-limit:]
    return [f"{order[s]} (x{counts[s]})" if counts[s] > 1 else order[s] for s in sigs]


def corrective_hint(log: list[Record], det: Detection) -> str:
    """The rung-1 text, built as an investigator-whitelisted system section (the Context Builder's
    isolation rules decide what an investigator may be given)."""
    lines = [
        f"You appear to be stuck: {det.pattern}.",
        "Already tried (do not repeat these):",
        *[f"- {t}" for t in tried(log)],
        "Take a different approach: another table or column, a narrower or different "
        "aggregate, or a different tool. If the data cannot answer the task, record what you "
        "do have with record_finding (status inconclusive in the caveat) and give your final "
        "answer saying what is missing.",
    ]
    text = "\n".join(lines)
    built = build_isolated(
        ContextBuilder(_HINT_BUDGET_TOKENS),
        AgentType.INVESTIGATOR,
        [Section(SYSTEM_RULES, text=text, role="system", priority=100)],
    )
    return "\n\n".join(m.content for m in built.messages if m.role == "system")


def stuck_caveat(log: list[Record], det: Detection) -> str:
    """The caveat of the inconclusive outcome: the pattern and what was tried, from the log only."""
    text = f"Stopped as stuck ({det.detector}): {det.pattern}. Tried: " + "; ".join(tried(log, 3))
    return _clip(text, MAX_CAVEAT_CHARS)


def event_payload(
    det: Detection, rung: int, *, narrowed: list[str] | None = None
) -> dict[str, Any]:
    return {
        "kind": EVENT_STUCK,
        "detector": det.detector,
        "rung": rung,
        "evidence": list(det.evidence),
        "tool": det.tool,
        "pattern": det.pattern,
        "narrowed_tools": narrowed or [],
    }


# -- who is stuck right now (read by the orchestrator's status block) ----------------------------
class StuckRegistry:
    """Investigators whose detector fires at this moment, by (run id, agent run id). The
    orchestrator loop reads it for its status line; a detector that stops firing clears the
    entry, and so does the end of the investigation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rungs: dict[tuple[str, str], tuple[str, int]] = {}

    def mark(self, run_id: str, agent_run_id: str, detector: str, rung: int) -> None:
        with self._lock:
            self._rungs[(run_id, agent_run_id)] = (detector, rung)

    def clear(self, run_id: str, agent_run_id: str) -> None:
        with self._lock:
            self._rungs.pop((run_id, agent_run_id), None)

    def get(self, run_id: str, agent_run_id: str) -> tuple[str, int] | None:
        with self._lock:
            return self._rungs.get((run_id, agent_run_id))

    def stuck_among(self, run_id: str, agent_run_ids: list[str]) -> list[str]:
        with self._lock:
            return [a for a in agent_run_ids if (run_id, a) in self._rungs]


STUCK = StuckRegistry()


__all__ = [
    "DETECTOR_ERRORS",
    "DETECTOR_NO_PROGRESS",
    "DETECTOR_OSCILLATION",
    "DETECTOR_REPEAT",
    "EVENT_STUCK",
    "MAX_LOG",
    "MAX_RUNG",
    "STUCK",
    "Detection",
    "StuckRegistry",
    "call_signature",
    "corrective_hint",
    "detect",
    "event_payload",
    "normalize_args",
    "normalize_sql",
    "records_from_round",
    "result_fingerprint",
    "stuck_caveat",
    "tried",
]
