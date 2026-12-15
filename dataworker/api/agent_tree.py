"""Agent tree views for `GET /runs/{id}/agents` (the trace viewer, ADA-213).

Two sources, one output shape (`AgentView`, parents before children):

* `agent_views(nodes)`: from `AgentRunRepository.tree(run_id)` (live runs with fan-out).
* `synthesize_agents(events)`: from tagged events only, for replay sessions whose fixture has no
  `agent_run` rows. The rules mirror the console's `agents.js` so both give the same tree.

All text is redacted and clipped here; the console masks again before showing it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from dataworker.agents.models import AgentNode, AgentRun
from dataworker.api.errors import clip
from dataworker.api.models import AgentBudgetView, AgentUsageView, AgentView
from dataworker.db.models import EventType
from dataworker.events import EventRecord, default_redact

MAX_BRIEF = 240
MAX_SUMMARY = 400
MAX_ERROR = 300
MAX_AGENTS = 200

KIND_FAN_OUT_STARTED = "fan_out_started"
KIND_COLLECTED = "fan_out_collected"
KIND_STARTED = "investigator_started"
KIND_FINISHED = "investigator_finished"


def _text(value: Any, limit: int) -> str | None:
    if value is None or not str(value).strip():
        return None
    return clip(" ".join(str(default_redact(str(value))).split()), limit)


def _brief_summary(brief: dict[str, Any]) -> str | None:
    for key in ("question", "hypothesis", "objective", "description"):
        if (t := _text(brief.get(key), MAX_BRIEF)) is not None:
            return t
    return None


def _view(r: AgentRun) -> AgentView:
    return AgentView(
        id=r.id,
        parent_id=r.parent_agent_run_id,
        role=r.role.value,
        status=r.status.value,
        brief_summary=_brief_summary(r.brief),
        result_summary=_text(r.result_summary, MAX_SUMMARY),
        budget=AgentBudgetView(
            max_tokens=r.budget.max_tokens,
            max_steps=r.budget.max_steps,
            max_sql_calls=r.budget.max_sql_calls,
        ),
        usage=AgentUsageView(
            tokens=r.usage.tokens, steps=r.usage.steps, sql_calls=r.usage.sql_calls
        ),
        started_at=r.started_at,
        finished_at=r.finished_at,
        findings_count=r.findings_count,
        error=_text(r.error, MAX_ERROR),
    )


def agent_views(nodes: Sequence[AgentNode]) -> list[AgentView]:
    out: list[AgentView] = []
    for node in nodes:
        out.extend(_view(r) for r in node.walk())
    return out[:MAX_AGENTS]


# -- synthesis from tagged events -----------------------------------------------------------
def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def synthesize_agents(events: Sequence[EventRecord]) -> list[AgentView]:
    """Rebuild the tree of a recording from events tagged with `agent_run_id`.

    The orchestrator is the agent that carries `fan_out_started` / `fan_out_collected`;
    investigators are the ids named by `investigator_started`, `investigator_finished` or the
    `agent_run_ids` of `fan_out_started`, and hang under it. Any other tagged id becomes an
    investigator too. With no tagged event the result is `[]`.
    """
    tagged = [e for e in events if e.agent_run_id]
    if not tagged:
        return []
    order: list[str] = []
    by_id: dict[str, list[EventRecord]] = {}
    for e in tagged:
        assert e.agent_run_id is not None
        if e.agent_run_id not in by_id:
            order.append(e.agent_run_id)
            by_id[e.agent_run_id] = []
        by_id[e.agent_run_id].append(e)

    orchestrator: str | None = None
    declared: list[str] = []
    for e in tagged:
        kind = e.payload.get("kind")
        if kind in (KIND_FAN_OUT_STARTED, KIND_COLLECTED) and orchestrator is None:
            orchestrator = e.agent_run_id
        if kind == KIND_FAN_OUT_STARTED:
            declared += [str(i) for i in e.payload.get("agent_run_ids") or []]
        if kind in (KIND_STARTED, KIND_FINISHED) and isinstance(e.payload.get("agent_run_id"), str):
            declared.append(e.payload["agent_run_id"])
    head: list[str] = [orchestrator] if orchestrator else []
    ids: list[str] = list(dict.fromkeys([*head, *order, *declared]))

    views: list[AgentView] = []
    for aid in ids[:MAX_AGENTS]:
        mine = by_id.get(aid, [])
        views.append(_synth_one(aid, mine, orchestrator))
    return views


def _synth_one(aid: str, mine: list[EventRecord], orchestrator: str | None) -> AgentView:
    is_orch = aid == orchestrator
    started: dict[str, Any] | None = None
    finished: dict[str, Any] | None = None
    collected = False
    started_at: datetime | None = mine[0].ts if mine else None
    finished_at: datetime | None = None
    for e in mine:
        kind = e.payload.get("kind")
        if kind == KIND_STARTED:
            started, started_at = e.payload, e.ts
        elif kind == KIND_FINISHED:
            finished, finished_at = e.payload, e.ts
        elif kind == KIND_COLLECTED:
            collected, finished_at = True, e.ts
        elif kind == KIND_FAN_OUT_STARTED:
            collected = False  # a later pass started again
    tokens = sum((e.input_tokens or 0) + (e.output_tokens or 0) for e in mine)
    if finished and (t := _int(finished.get("tokens"))) is not None:
        tokens = max(tokens, t)
    steps = sum(1 for e in mine if e.event_type is EventType.LLM_CALL)
    sql_calls = sum(
        1
        for e in mine
        if e.event_type is EventType.TOOL_CALL and e.payload.get("tool") == "run_sql"
    )
    status = "pending"
    if is_orch:
        status = "succeeded" if collected else "running"
    elif finished is not None:
        status = str(finished.get("status") or "succeeded")
    elif started is not None or mine:
        status = "running"
    budget = AgentBudgetView()
    step_id: str | None = None
    if started is not None:
        b = started.get("budget") or {}
        if isinstance(b, dict):
            budget = AgentBudgetView(
                max_tokens=_int(b.get("max_tokens")),
                max_steps=_int(b.get("max_steps")),
                max_sql_calls=_int(b.get("max_sql_calls")),
            )
        step_id = str(started["step_id"]) if started.get("step_id") else None
    if step_id is None and finished is not None and finished.get("step_id"):
        step_id = str(finished["step_id"])
    return AgentView(
        id=aid,
        parent_id=None if is_orch or orchestrator is None else orchestrator,
        role="orchestrator" if is_orch else "investigator",
        status=status,
        brief_summary=_text(f"Plan step {step_id}", MAX_BRIEF) if step_id else None,
        budget=budget,
        usage=AgentUsageView(tokens=tokens, steps=steps, sql_calls=sql_calls),
        started_at=started_at,
        finished_at=finished_at if status not in ("pending", "running") else None,
        findings_count=_int((finished or {}).get("findings")) or 0,
        error=_text((finished or {}).get("error"), MAX_ERROR),
    )
