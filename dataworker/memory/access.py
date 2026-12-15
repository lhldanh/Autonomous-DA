"""Multi-agent access rules for workspace memory (ADA-297).

An explicit, table-driven `MemoryAccessPolicy` says which role may do what to which kind of
memory. The `MemoryManager` enforces it on every read and write through a `MemoryActor` (role +
workspace). The policy is data, not logic scattered over call sites, so the whole role x action x
kind matrix is testable and reviewable in one place.

Rules (the default policy):

* READ (retrieval serves approved, unexpired rows only, whatever the role): the investigator gets
  what it needs to write queries (schema facts, quirks, query patterns, metric definitions); the
  verifier and critic get only metric definitions and caveats (they check claims, they must not be
  nudged by query recipes); planner, orchestrator and reflector read every kind; the human
  reviewer reads everything; the internal `system` role reads nothing.
* PROPOSE: reflector (every kind) and orchestrator (preferences, caveats, quirks, schema facts).
  Nobody else, and nobody approves: proposals wait for a human unless the gate's auto-approve
  policy is configured.
* APPROVE / REJECT / EDIT / DELETE / SUPERSEDE / REVALIDATE / list-for-review: human reviewer only.
* MARK_STALE (sweeps): human reviewer and the internal `system` role (the scheduled sweep).
* FEEDBACK (a retrieved memory misled a run: verifier rejected a claim that rested on it):
  verifier, orchestrator, system.
* Cross-workspace access is impossible for every role: the actor's workspace must equal the
  workspace being touched.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from dataworker.memory.models import MemoryError_, MemoryKind


class MemoryRole(enum.StrEnum):
    ORCHESTRATOR = "orchestrator"
    PLANNER = "planner"
    INVESTIGATOR = "investigator"
    VERIFIER = "verifier"
    CRITIC = "critic"
    REFLECTOR = "reflector"
    HUMAN_REVIEWER = "human_reviewer"
    SYSTEM = "system"  # the scheduled staleness sweep; no read access


class MemoryAction(enum.StrEnum):
    READ = "read"
    PROPOSE = "propose"
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"
    DELETE = "delete"
    SUPERSEDE = "supersede"
    REVALIDATE = "revalidate"
    MARK_STALE = "mark_stale"
    FEEDBACK = "feedback"
    REVIEW = "review"  # list every status, read history (the review queue)


class MemoryAccessDenied(MemoryError_, PermissionError):
    def __init__(self, role: MemoryRole, action: MemoryAction, why: str) -> None:
        super().__init__(f"{role.value} may not {action.value}: {why}")
        self.role = role
        self.action = action
        self.why = why


class MemoryActor(BaseModel):
    """Who is acting on memory, in which workspace. Built by the caller's trusted code (the
    orchestrator, the API), never from model output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: MemoryRole
    workspace_id: str = Field(min_length=1, max_length=64)
    run_id: str | None = Field(default=None, max_length=64)
    agent_run_id: str | None = Field(default=None, max_length=64)
    label: str = Field(default="", max_length=64)  # who, for the audit trail (a user name)

    @property
    def name(self) -> str:
        return self.label or self.role.value


ALL_KINDS = frozenset(MemoryKind)

_HUMAN_ONLY = frozenset({MemoryRole.HUMAN_REVIEWER})


def _default_read() -> dict[MemoryRole, frozenset[MemoryKind]]:
    return {
        MemoryRole.ORCHESTRATOR: ALL_KINDS,
        MemoryRole.PLANNER: ALL_KINDS,
        MemoryRole.REFLECTOR: ALL_KINDS,
        MemoryRole.HUMAN_REVIEWER: ALL_KINDS,
        MemoryRole.INVESTIGATOR: frozenset(
            {
                MemoryKind.SCHEMA_FACT,
                MemoryKind.DATA_QUIRK,
                MemoryKind.QUERY_PATTERN,
                MemoryKind.METRIC_DEFINITION,
            }
        ),
        MemoryRole.VERIFIER: frozenset({MemoryKind.CAVEAT, MemoryKind.METRIC_DEFINITION}),
        MemoryRole.CRITIC: frozenset({MemoryKind.CAVEAT, MemoryKind.METRIC_DEFINITION}),
        MemoryRole.SYSTEM: frozenset(),
    }


def _default_propose() -> dict[MemoryRole, frozenset[MemoryKind]]:
    return {
        MemoryRole.REFLECTOR: ALL_KINDS,
        MemoryRole.ORCHESTRATOR: frozenset(
            {
                MemoryKind.USER_PREFERENCE,
                MemoryKind.CAVEAT,
                MemoryKind.DATA_QUIRK,
                MemoryKind.SCHEMA_FACT,
            }
        ),
    }


def _default_actions() -> dict[MemoryAction, frozenset[MemoryRole]]:
    return {
        MemoryAction.APPROVE: _HUMAN_ONLY,
        MemoryAction.REJECT: _HUMAN_ONLY,
        MemoryAction.EDIT: _HUMAN_ONLY,
        MemoryAction.DELETE: _HUMAN_ONLY,
        MemoryAction.SUPERSEDE: _HUMAN_ONLY,
        MemoryAction.REVALIDATE: _HUMAN_ONLY,
        MemoryAction.REVIEW: _HUMAN_ONLY,
        MemoryAction.MARK_STALE: frozenset({MemoryRole.HUMAN_REVIEWER, MemoryRole.SYSTEM}),
        MemoryAction.FEEDBACK: frozenset(
            {MemoryRole.VERIFIER, MemoryRole.ORCHESTRATOR, MemoryRole.SYSTEM}
        ),
    }


@dataclass(frozen=True)
class MemoryAccessPolicy:
    """`read` and `propose` are per kind; every other action is per role. Anything not listed
    is denied (default deny)."""

    read: Mapping[MemoryRole, frozenset[MemoryKind]] = field(default_factory=_default_read)
    propose: Mapping[MemoryRole, frozenset[MemoryKind]] = field(default_factory=_default_propose)
    actions: Mapping[MemoryAction, frozenset[MemoryRole]] = field(default_factory=_default_actions)

    def kinds_for(self, role: MemoryRole, action: MemoryAction) -> frozenset[MemoryKind]:
        """Kinds `role` may READ or PROPOSE (empty for other actions)."""
        if action is MemoryAction.READ:
            return self.read.get(role, frozenset())
        if action is MemoryAction.PROPOSE:
            return self.propose.get(role, frozenset())
        return frozenset()

    def allows(
        self, role: MemoryRole, action: MemoryAction, kind: MemoryKind | None = None
    ) -> bool:
        if action in (MemoryAction.READ, MemoryAction.PROPOSE):
            kinds = self.kinds_for(role, action)
            return bool(kinds) if kind is None else kind in kinds
        return role in self.actions.get(action, frozenset())


DEFAULT_POLICY = MemoryAccessPolicy()


def human_actor(workspace_id: str, label: str = "", run_id: str | None = None) -> MemoryActor:
    return MemoryActor(
        role=MemoryRole.HUMAN_REVIEWER, workspace_id=workspace_id, label=label, run_id=run_id
    )


__all__ = [
    "ALL_KINDS",
    "DEFAULT_POLICY",
    "MemoryAccessDenied",
    "MemoryAccessPolicy",
    "MemoryAction",
    "MemoryActor",
    "MemoryRole",
    "human_actor",
]
