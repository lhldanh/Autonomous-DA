"""The verifier's memory veto (plan section 8): a claim that rests on a memory must survive a
fresh check.

A finding lists the memories it rests on (`Finding.memory_ids`, ids the brief showed). The
isolated verifier never sees memory: it re-derives the claim from the data. If that fresh,
completed check does not reproduce the claim (it contradicts it, or reproduces too little to
confirm it), the claim is not accepted on the memory's word: `apply_memory_veto` turns the
verdict into `contradicted` with a `memory_veto` reason, and `propose_deprecation` records a
deprecation proposal for each memory (a run event, plus negative feedback through the Memory
Manager, which alone decides when a memory goes stale). A check that did not complete (timeout,
budget, error) is no evidence either way: no veto.

The veto only ever makes a verdict worse, like the rest of the verifier.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.memory.access import MemoryActor, MemoryRole
from dataworker.memory.manager import MemoryManager

if TYPE_CHECKING:
    from dataworker.verification.agent import VerifierVerdict

MEMORY_VETO = "memory_veto"
EVENT_KIND_DEPRECATION = "memory_deprecation_proposed"
VETO_NODE = "verifier.memory"


def should_veto(memory_ids: Sequence[str], verdict: VerifierVerdict) -> bool:
    """True when the claim rests on memory and a completed fresh check did not confirm it."""
    return bool(memory_ids) and verdict.stop == "completed" and verdict.verdict != "confirmed"


def apply_memory_veto(memory_ids: Sequence[str], verdict: VerifierVerdict) -> VerifierVerdict:
    """`verdict`, or its `contradicted` replacement carrying the `memory_veto` reason."""
    if not should_veto(memory_ids, verdict):
        return verdict
    why = (
        f"{MEMORY_VETO}: the claim rests on memory ({', '.join(memory_ids[:5])}) and a fresh "
        f"check could not reproduce it ({verdict.verdict})"
    )
    return verdict.model_copy(
        update={
            "verdict": "contradicted",
            "reasons": [why[:300], *verdict.reasons][:5],
            "memory_veto": True,
        }
    )


def propose_deprecation(
    memory_ids: Sequence[str],
    *,
    run_id: str,
    finding_id: str,
    sink: EventSink | None = None,
    manager: MemoryManager | None = None,
    workspace_id: str | None = None,
    agent_run_id: str | None = None,
) -> list[str]:
    """One `memory_deprecation_proposed` event per memory (ids only, never content) and, when a
    manager and workspace are given, negative feedback on each. Returns the ids proposed. Never
    raises: a memory that is already stale, unknown or not feedback-able is skipped."""
    done: list[str] = []
    for mid in dict.fromkeys(memory_ids):
        recorded = False
        if manager is not None and workspace_id is not None:
            with contextlib.suppress(Exception):
                manager.record_negative_feedback(
                    workspace_id,
                    mid,
                    actor=MemoryActor(
                        role=MemoryRole.VERIFIER,
                        workspace_id=workspace_id,
                        run_id=run_id,
                        agent_run_id=agent_run_id,
                    ),
                    run_id=run_id,
                )
                recorded = True
        if sink is not None:
            payload: dict[str, Any] = {
                "kind": EVENT_KIND_DEPRECATION,
                "memory_id": mid,
                "finding_id": finding_id,
                "reason": MEMORY_VETO,
                "workspace_id": workspace_id,
            }
            if recorded:  # Reflect must not count the same veto a second time
                payload["feedback_recorded"] = True
            with contextlib.suppress(Exception):
                sink.emit(
                    run_id,
                    EventType.TOOL_RESULT,
                    node=VETO_NODE,
                    payload=payload,
                    idempotency_key=f"memory_deprecation:{finding_id}:{mid}",
                    agent_run_id=agent_run_id,
                )
        done.append(mid)
    return done


__all__ = [
    "EVENT_KIND_DEPRECATION",
    "MEMORY_VETO",
    "apply_memory_veto",
    "propose_deprecation",
    "should_veto",
]
