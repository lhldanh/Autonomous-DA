"""Workspace-memory hooks of the pipeline prompts (ADA-292). Off unless a manager is given.

The planner and the Text-to-SQL prompts get a quoted `<workspace_memory>` block (approved
memories only, retrieved through the `MemoryManager`, marked as untrusted data). The system
prompts are never touched; the block is added to the user message only.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from dataworker.memory import MemoryManager
from dataworker.memory.context import memory_prompt_block
from dataworker.memory.signals import (
    CostFact,
    PythonRepairFact,
    RefutedHypothesisFact,
    SchemaAssumptionFact,
    SignalFacts,
    StuckFact,
    VetoFact,
    schema_refs,
)
from dataworker.planning import Planner
from dataworker.planning.planner import PlannerInput, PlanResult

_SQL_TAIL = "\nWrite the Spark SQL query now."

# Event kinds of the signals Reflect learns from (each is emitted by the module that owns it).
EVENT_REPAIR_ATTEMPT = "repair_attempt"
EVENT_STUCK = "investigator_stuck"
EVENT_DEPRECATION = "memory_deprecation_proposed"
EVENT_HYPOTHESIS_REFUTED = "hypothesis_refuted"
EVENT_INVESTIGATOR_FINISHED = "investigator_finished"
EVENT_INVESTIGATOR_STARTED = "investigator_started"
EVENT_COST_BUDGET = "cost_budget"
PYTHON_REPAIR_NODE = "python_repair"
SCHEMA_TAG = "schema_assumption_invalid"
COST_EXHAUSTED = "cost_budget_exhausted"
_LABEL = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


class MemoryPlanner(Planner):
    """A `Planner` whose prompt carries the retrieved workspace memory for the objective."""

    def __init__(
        self,
        *args,
        manager: MemoryManager,
        workspace_id: str,
        budget_tokens: int,
        run_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._manager = manager
        self._workspace_id = workspace_id
        self._budget = budget_tokens
        self._run_id = run_id

    def plan(self, inp: PlannerInput) -> PlanResult:
        block = ""
        with contextlib.suppress(Exception):  # memory is an aid: a failure never blocks planning
            block = memory_prompt_block(
                self._manager,
                self._workspace_id,
                inp.objective,
                self._budget,
                run_id=self._run_id,
            )
        return super().plan(replace(inp, memory_text=block))


def memory_block_for(
    manager: MemoryManager | None,
    workspace_id: str | None,
    query: str,
    budget_tokens: int,
    run_id: str | None = None,
) -> str:
    if manager is None or workspace_id is None:
        return ""
    with contextlib.suppress(Exception):
        return memory_prompt_block(manager, workspace_id, query, budget_tokens, run_id=run_id)
    return ""


def add_memory_to_messages(messages: list[dict[str, str]], block: str) -> list[dict[str, str]]:
    """Put `block` in the LAST user message, before the closing instruction line. The system
    message is returned unchanged."""
    if not block:
        return messages
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m["role"] != "user":
            continue
        content = m["content"]
        head, sep, tail = content.rpartition(_SQL_TAIL)
        m["content"] = f"{head}\n{block}\n{sep}{tail}" if sep else f"{content}\n\n{block}"
        break
    return out


# -- Reflect: facts from the run's signals ------------------------------------------------------


def _step_of_agents(events: Sequence[Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in events:
        p = e.payload
        if p.get("kind") in (EVENT_INVESTIGATOR_STARTED, EVENT_INVESTIGATOR_FINISHED):
            aid, sid = p.get("agent_run_id"), p.get("step_id")
            if isinstance(aid, str) and isinstance(sid, str):
                out[aid] = sid
    return out


def _cost_fact(state: Any, events: Sequence[Any], tree: Any, validated_at: str) -> CostFact | None:
    reason = getattr(state, "budget_exhausted", None)
    if getattr(reason, "value", reason) != COST_EXHAUSTED:
        return None
    snaps = [e.payload for e in events if e.payload.get("kind") == EVENT_COST_BUDGET]
    spent = float(snaps[-1].get("spent_usd") or 0.0) if snaps else float(state.budget.cost_usd)
    max_usd = snaps[-1].get("max_usd") if snaps else None
    phases: dict[str, float] = {}
    prev = 0.0
    for p in snaps:  # one snapshot per phase boundary: the delta is what that phase cost
        now = float(p.get("spent_usd") or 0.0)
        name = str(p.get("phase", ""))
        phases[name] = phases.get(name, 0.0) + max(0.0, now - prev)
        prev = now
    tokens: dict[str, int] = {}
    for e in events:
        p = e.payload
        if p.get("kind") == EVENT_INVESTIGATOR_FINISHED and isinstance(p.get("step_id"), str):
            tokens[p["step_id"]] = tokens.get(p["step_id"], 0) + int(p.get("tokens") or 0)
    label = {}
    for st in tree.steps if tree else []:
        hint = st.intent or st.tool_hint or ""
        label[st.id] = hint.lower() if _LABEL.match(hint.lower()) else "step"
    steps = sorted(tokens.items(), key=lambda kv: (-kv[1], kv[0]))
    return CostFact(
        spent_usd=spent,
        max_usd=float(max_usd) if isinstance(max_usd, int | float) else None,
        phases=tuple(sorted(phases.items(), key=lambda kv: (-kv[1], kv[0]))),
        steps=tuple((sid, label.get(sid, "step"), n) for sid, n in steps if n > 0),
        validated_at=validated_at,
    )


def collect_signal_facts(
    state: Any,
    events: Sequence[Any],
    ledger_findings: Sequence[Any],
    tree: Any,
    verified: dict[str, bool],
) -> SignalFacts:
    """The signal facts of a run, read from its events, findings ledger and plan tree.

    `verified` maps a finding id to True when verification did not reject it; a finding with no
    verification record is not in it and counts as unverified. Only ids, closed-vocabulary
    classes and counters are taken from events; never their free text. Never raises past the
    caller's guard, and returns empty facts when the run has none of these signals.
    """
    agents = _step_of_agents(events)
    by_step: dict[str, list[Any]] = {}
    for f in ledger_findings:
        if f.step_id and f.status != "inconclusive" and verified.get(f.id):
            by_step.setdefault(f.step_id, []).append(f)

    def step_findings(agent_run_id: str | None) -> tuple[str | None, tuple[str, ...]]:
        sid = agents.get(agent_run_id or "")
        return sid, tuple(f.id for f in by_step.get(sid or "", []))

    repairs: list[PythonRepairFact] = []
    stuck: dict[str | None, StuckFact] = {}
    vetoes: list[VetoFact] = []
    refuted_events: list[Any] = []
    for e in events:
        p = e.payload
        kind = p.get("kind")
        if kind == EVENT_REPAIR_ATTEMPT and e.node == PYTHON_REPAIR_NODE:
            if p.get("outcome") == "success" and isinstance(p.get("class"), str):
                sid, fids = step_findings(e.agent_run_id)
                repairs.append(
                    PythonRepairFact(p["class"], str(p.get("tool", "")), e.agent_run_id, sid, fids)
                )
        elif kind == EVENT_STUCK and isinstance(p.get("detector"), str):
            rung = p["rung"] if isinstance(p.get("rung"), int) else 0
            prior = stuck.get(e.agent_run_id)
            sid, fids = step_findings(e.agent_run_id)
            tool = p.get("tool") if isinstance(p.get("tool"), str) else None
            stuck[e.agent_run_id] = StuckFact(  # first detector and tool, highest rung reached
                prior.detector if prior else p["detector"],
                max(rung, prior.rung) if prior else rung,
                prior.tool if prior else tool,
                e.agent_run_id,
                sid,
                fids,
            )
        elif kind == EVENT_DEPRECATION and isinstance(p.get("memory_id"), str):
            vetoes.append(
                VetoFact(
                    p["memory_id"],
                    str(p.get("finding_id", "")),
                    e.agent_run_id,
                    bool(p.get("feedback_recorded")),
                )
            )
        elif kind == EVENT_HYPOTHESIS_REFUTED:
            refuted_events.append(e)

    statements = {h.id: h.statement for h in (tree.hypotheses if tree else [])}
    refuted: list[RefutedHypothesisFact] = []
    for e in refuted_events:
        hid = str(e.payload.get("hypothesis_id", ""))
        steps = [s for s in e.payload.get("steps", []) if isinstance(s, str)]
        refuting = [
            f
            for f in ledger_findings
            if f.step_id in steps and f.status == "refuted" and verified.get(f.id)
        ]
        if hid in statements and refuting:
            refuted.append(
                RefutedHypothesisFact(
                    hid,
                    statements[hid],
                    tuple(f.id for f in refuting),
                    tuple(a for f in refuting for a in f.evidence_artifact_ids)[:10],
                    e.ts.isoformat(),
                )
            )

    schema = [
        SchemaAssumptionFact(
            f.id,
            f.step_id,
            refs,
            verified.get(f.id, True),
        )
        for f in ledger_findings
        if SCHEMA_TAG in " ".join([f.caveat or "", *f.suggested_followups]).lower()
        and (refs := schema_refs(f.caveat, *f.suggested_followups))
    ]
    stamp = events[-1].ts.isoformat() if events else ""
    return SignalFacts(
        python_repairs=tuple(repairs),
        stuck=tuple(stuck.values()),
        vetoes=tuple(vetoes),
        refuted=tuple(refuted),
        schema_assumptions=tuple(schema),
        cost=_cost_fact(state, events, tree, stamp),
    )
