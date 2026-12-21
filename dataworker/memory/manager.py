"""The Memory Manager: the ONLY writer of workspace memory.

Agents never touch the store. They hand `propose` a `Candidate`; the deterministic write gate
(`gate.evaluate`) admits or rejects it and the decision is recorded as a run event. Humans use
`approve / reject / edit / delete / supersede`. Writes are serialised by one lock, so parallel
agents cannot interleave a check and a write (the database's partial unique indexes still guard
several processes). Reads go through `retrieve`, which also bumps hit counters; that is the only
other mutation. Rejected proposals are NOT stored (poisoned text never lands in the table); the
event carries the reason code, the key and the content hash, never the text.

No LLM is called here. The Reflect phase and prompt retrieval (`reflect.py`, `context.py`) call it.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections import deque
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime
from typing import Any

from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.memory.access import (
    DEFAULT_POLICY,
    MemoryAccessDenied,
    MemoryAccessPolicy,
    MemoryAction,
    MemoryActor,
    MemoryRole,
)
from dataworker.memory.gate import (
    EvidenceChecker,
    GateConfig,
    GateVerdict,
    StaticEvidenceChecker,
    check_content,
    evaluate,
)
from dataworker.memory.models import (
    FEEDBACK_KEY,
    LIVE_STATUSES,
    OCCURRENCES_KEY,
    Candidate,
    Decision,
    IllegalMemoryTransition,
    Memory,
    MemoryConflict,
    MemoryKind,
    MemoryNotFound,
    MemoryStatus,
    Outcome,
    Reason,
    WriteContext,
    content_sha256,
    normalize_key,
)
from dataworker.memory.retrieval import RetrievedMemory, SemanticRanker, retrieve
from dataworker.memory.staleness import (
    DEFAULT_NEGATIVE_THRESHOLD,
    StalenessContext,
    negative_feedback,
    select_stale,
)
from dataworker.memory.store import MemoryStore

log = logging.getLogger(__name__)

# `actor` of the lifecycle methods: a MemoryActor, or a plain string (a human's name; "system" is
# the scheduled sweep), which keeps the pre-ADA-297 call style working.
ActorArg = MemoryActor | str
NODE = "memory_manager"
EVENT_KIND = "memory_decision"
USED_KIND = "memory_used"
_GATE_STATUSES = (*sorted(LIVE_STATUSES, key=str), MemoryStatus.REJECTED)


class MemoryManager:
    def __init__(
        self,
        store: MemoryStore,
        *,
        evidence: EvidenceChecker | None = None,
        sink: EventSink | None = None,
        config: GateConfig | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        new_id: Callable[[], str] = lambda: f"mem_{uuid.uuid4().hex[:20]}",
        policy: MemoryAccessPolicy = DEFAULT_POLICY,
        staleness_context: Callable[[str], StalenessContext | None] | None = None,
        negative_threshold: int = DEFAULT_NEGATIVE_THRESHOLD,
        hybrid: SemanticRanker | None = None,
    ) -> None:
        self._hybrid = hybrid  # vector ranking fused into `retrieve` (off when None)
        self._store = store
        self._evidence = evidence or StaticEvidenceChecker()
        self._sink = sink
        self._config = config or GateConfig()
        self._clock = clock
        self._new_id = new_id
        self._lock = threading.RLock()
        self._policy = policy
        self._context_for = staleness_context
        self._negative_threshold = negative_threshold
        # bounded in-process audit of denials (each is also emitted as a run event when the actor
        # carries a run id, and logged)
        self.denials: deque[dict[str, str]] = deque(maxlen=500)

    @property
    def config(self) -> GateConfig:
        return self._config

    @property
    def policy(self) -> MemoryAccessPolicy:
        return self._policy

    # -- access control ------------------------------------------------------------------------
    @staticmethod
    def _as_actor(actor: ActorArg, workspace_id: str, run_id: str | None = None) -> MemoryActor:
        if isinstance(actor, MemoryActor):
            return actor
        role = MemoryRole.SYSTEM if actor == "system" else MemoryRole.HUMAN_REVIEWER
        return MemoryActor(role=role, workspace_id=workspace_id, label=actor, run_id=run_id)

    def _deny(
        self,
        actor: MemoryActor,
        action: MemoryAction,
        workspace_id: str,
        why: str,
        *,
        kind: MemoryKind | None = None,
        run_id: str | None = None,
    ) -> MemoryAccessDenied:
        """Record a denial (audit list, log, run event) and return the exception to raise."""
        self.denials.append(
            {
                "role": actor.role.value,
                "action": action.value,
                "workspace_id": workspace_id,
                "actor_workspace_id": actor.workspace_id,
                "kind": kind.value if kind else "",
                "why": why,
            }
        )
        log.warning(
            "memory access denied: role=%s action=%s kind=%s why=%s",
            actor.role.value,
            action.value,
            kind.value if kind else "-",
            why,
        )
        self._emit(
            run_id or actor.run_id,
            workspace_id,
            action.value,
            "denied",
            Reason.ACCESS_DENIED,
            kind=kind,
            detail=why,
            actor=actor.role.value,
            agent_run_id=actor.agent_run_id,
        )
        return MemoryAccessDenied(actor.role, action, why)

    def _authorize(
        self,
        actor: ActorArg,
        action: MemoryAction,
        workspace_id: str,
        *,
        kind: MemoryKind | None = None,
        run_id: str | None = None,
    ) -> MemoryActor:
        """Raise `MemoryAccessDenied` unless `actor` may `action` in `workspace_id`."""
        who = self._as_actor(actor, workspace_id, run_id)
        if who.workspace_id != workspace_id:
            raise self._deny(
                who,
                action,
                workspace_id,
                "actor belongs to another workspace",
                kind=kind,
                run_id=run_id,
            )
        if not self._policy.allows(who.role, action, kind):
            raise self._deny(
                who,
                action,
                workspace_id,
                "role is not allowed this action",
                kind=kind,
                run_id=run_id,
            )
        return who

    # -- events --------------------------------------------------------------------------------
    def _emit(
        self,
        ctx_run_id: str | None,
        workspace_id: str,
        action: str,
        outcome: Outcome | str,
        reason: Reason,
        *,
        key: str = "",
        kind: MemoryKind | None = None,
        sha: str = "",
        memory_id: str | None = None,
        detail: str = "",
        actor: str | None = None,
        agent_run_id: str | None = None,
    ) -> None:
        """Emitted on the run's event stream (TOOL_RESULT with payload kind), never with content.
        Lifecycle actions without a run (human review) have no stream and are skipped."""
        if self._sink is None or ctx_run_id is None:
            return
        payload: dict[str, Any] = {
            "kind": EVENT_KIND,
            "action": action,
            "workspace_id": workspace_id,
            "outcome": str(outcome),
            "reason": reason.value,
            "memory_kind": kind.value if kind else None,
            "key": key,
            "content_sha256": sha,
            "memory_id": memory_id,
            "detail": detail,
            "actor": actor,
        }
        self._sink.emit(
            ctx_run_id,
            EventType.TOOL_RESULT,
            node=NODE,
            payload=payload,
            agent_run_id=agent_run_id,
        )

    # -- agent write path ----------------------------------------------------------------------
    def _live(self, workspace_id: str, kind: MemoryKind) -> list[Memory]:
        return self._store.list(workspace_id, kinds=[kind], statuses=_GATE_STATUSES, limit=1000)

    def _verdict(
        self, candidate: Candidate, ctx: WriteContext, *, ignore_id: str | None = None
    ) -> GateVerdict:
        if candidate.workspace_id != ctx.workspace_id:
            # never even read the other workspace's rows
            return evaluate(
                candidate,
                ctx,
                config=self._config,
                live=[],
                evidence=self._evidence,
                run_writes=0,
            )
        return evaluate(
            candidate,
            ctx,
            config=self._config,
            live=self._live(ctx.workspace_id, candidate.kind),
            evidence=self._evidence,
            run_writes=self._store.count_from_run(ctx.workspace_id, ctx.run_id),
            ignore_id=ignore_id,
        )

    def _build(
        self,
        candidate: Candidate,
        ctx: WriteContext,
        verdict: GateVerdict,
        *,
        status: MemoryStatus,
        version: int,
        reason: str,
    ) -> Memory:
        now = self._clock()
        return Memory(
            id=self._new_id(),
            workspace_id=ctx.workspace_id,
            kind=candidate.kind,
            key=verdict.key,
            version=version,
            status=status,
            content=candidate.content.strip(),
            structured=_clean(candidate.structured),
            content_sha256=verdict.sha256,
            source_run_id=ctx.run_id,
            source_agent_run_id=ctx.agent_run_id,
            source_finding_id=candidate.finding_id,
            source_step_id=candidate.step_id,
            evidence=candidate.evidence,
            confidence=candidate.confidence,
            dataset_hash=candidate.dataset_hash,
            conflicts_with=verdict.conflicts_with,
            status_reason=reason,
            created_at=now,
            updated_at=now,
            expires_at=candidate.expires_at,
        )

    def _next_version(self, workspace_id: str, kind: MemoryKind, key: str) -> int:
        hist = self._store.history(workspace_id, kind, key)
        return hist[-1].version + 1 if hist else 1

    def propose(
        self, candidate: Candidate, ctx: WriteContext, *, actor: MemoryActor | None = None
    ) -> Decision:
        """`actor` defaults to the reflector of the context's workspace and run (the existing
        call sites). A role that may not propose this kind is rejected (`access_denied`)."""
        who = actor or MemoryActor(
            role=MemoryRole.REFLECTOR,
            workspace_id=ctx.workspace_id,
            run_id=ctx.run_id,
            agent_run_id=ctx.agent_run_id,
        )
        try:
            self._authorize(who, MemoryAction.PROPOSE, ctx.workspace_id, kind=candidate.kind)
        except MemoryAccessDenied as exc:
            return Decision(outcome=Outcome.REJECTED, reason=Reason.ACCESS_DENIED, detail=exc.why)
        with self._lock:
            verdict = self._verdict(candidate, ctx)
            decision = self._apply(candidate, ctx, verdict)
        self._emit(
            ctx.run_id,
            ctx.workspace_id,
            "propose",
            decision.outcome,
            decision.reason,
            key=verdict.key or normalize_key(candidate.key)[:120],
            kind=candidate.kind,
            sha=verdict.sha256,
            memory_id=decision.memory_id or verdict.matched_id,
            detail=decision.detail,
            actor=who.role.value,
            agent_run_id=ctx.agent_run_id,
        )
        return decision

    def _apply(self, candidate: Candidate, ctx: WriteContext, verdict: GateVerdict) -> Decision:
        if verdict.outcome is Outcome.REJECTED:
            return Decision(
                outcome=Outcome.REJECTED,
                reason=verdict.reason,
                detail=verdict.detail,
                memory_id=verdict.matched_id,
            )
        status = (
            MemoryStatus.APPROVED if verdict.outcome is Outcome.APPROVED else MemoryStatus.CANDIDATE
        )
        mem = self._build(
            candidate,
            ctx,
            verdict,
            status=status,
            version=self._next_version(ctx.workspace_id, candidate.kind, verdict.key),
            reason=verdict.reason.value,
        )
        try:
            self._store.insert(mem)
        except MemoryConflict:  # lost a race with another process on the same key
            return Decision(
                outcome=Outcome.REJECTED,
                reason=Reason.PENDING_CONFLICT,
                detail="concurrent write for this key",
            )
        return Decision(
            outcome=verdict.outcome,
            reason=verdict.reason,
            detail=verdict.detail,
            memory_id=mem.id,
            version=mem.version,
            conflicts_with=verdict.conflicts_with,
        )

    # -- human review --------------------------------------------------------------------------
    def _get(self, workspace_id: str, memory_id: str) -> Memory:
        m = self._store.get(workspace_id, memory_id)
        if m is None:
            raise MemoryNotFound(memory_id)
        return m

    def _review_event(
        self, action: str, m: Memory, reason: Reason, actor: str, run_id: str | None
    ) -> None:
        self._emit(
            run_id,
            m.workspace_id,
            action,
            m.status.value,
            reason,
            key=m.key,
            kind=m.kind,
            sha=m.content_sha256,
            memory_id=m.id,
            actor=actor,
        )

    def approve(
        self, workspace_id: str, memory_id: str, *, actor: ActorArg, run_id: str | None = None
    ) -> Memory:
        """candidate|stale -> approved; an approved row of the same key it conflicts with is
        superseded atomically (a human saw the conflict and chose the newer text). A stale row is
        re-approved as it is; use `revalidate` to also refresh its dataset snapshot."""
        who = self._authorize(actor, MemoryAction.APPROVE, workspace_id, run_id=run_id)
        with self._lock:
            m = self._get(workspace_id, memory_id)
            if m.status is MemoryStatus.CANDIDATE:
                # content was checked at proposal time; re-check in case rules tightened since
                bad = check_content(m.key, m.content, m.structured, self._config)
                if bad is not None:
                    raise IllegalMemoryTransition(f"cannot approve: {bad.reason.value}")
            out = self._store.approve(
                workspace_id, memory_id, reason=Reason.HUMAN_APPROVED.value, now=self._clock()
            )
        self._review_event("approve", out, Reason.HUMAN_APPROVED, who.name, run_id)
        return out

    def reject(
        self, workspace_id: str, memory_id: str, *, actor: ActorArg, run_id: str | None = None
    ) -> Memory:
        who = self._authorize(actor, MemoryAction.REJECT, workspace_id, run_id=run_id)
        with self._lock:
            out = self._store.update_status(
                workspace_id,
                memory_id,
                MemoryStatus.REJECTED,
                reason=Reason.HUMAN_REJECTED.value,
                now=self._clock(),
            )
        self._review_event("reject", out, Reason.HUMAN_REJECTED, who.name, run_id)
        return out

    def mark_stale(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        reason: Reason = Reason.MARKED_STALE,
        actor: ActorArg = "system",
        run_id: str | None = None,
    ) -> Memory:
        who = self._authorize(actor, MemoryAction.MARK_STALE, workspace_id, run_id=run_id)
        with self._lock:
            out = self._store.update_status(
                workspace_id,
                memory_id,
                MemoryStatus.STALE,
                reason=reason.value,
                now=self._clock(),
            )
        self._review_event("mark_stale", out, reason, who.name, run_id)
        return out

    def sweep_stale(
        self,
        workspace_id: str,
        context: StalenessContext | None = None,
        *,
        current_dataset_hash: str | None = None,
        actor: ActorArg = "system",
        run_id: str | None = None,
    ) -> list[Memory]:
        """Mark approved rows `stale` when a staleness rule fires (see `staleness.py`): expired,
        dataset content hash changed, schema fingerprint changed, contradicted by a newer approved
        memory, or repeated negative feedback. `context` defaults to the manager's
        `staleness_context(workspace_id)` provider; `current_dataset_hash` overrides its hash.
        Idempotent: stale rows are not touched again."""
        who = self._authorize(actor, MemoryAction.MARK_STALE, workspace_id, run_id=run_id)
        ctx = context or (self._context_for(workspace_id) if self._context_for else None)
        ctx = ctx or StalenessContext(negative_threshold=self._negative_threshold)
        dataset_hash = (
            current_dataset_hash if current_dataset_hash is not None else ctx.dataset_hash
        )
        with self._lock:
            now = self._clock()
            approved = self._store.list(
                workspace_id, statuses=[MemoryStatus.APPROVED], limit=10_000
            )
            hits = select_stale(
                approved,
                now=now,
                current_dataset_hash=dataset_hash,
                schema_fingerprints={k.lower(): v for k, v in ctx.schema_fingerprints.items()},
                negative_threshold=ctx.negative_threshold,
            )
            marked = [
                self._store.update_status(
                    workspace_id, m.id, MemoryStatus.STALE, reason=why.value, now=now
                )
                for m, why in hits
            ]
        for (_, why), out in zip(hits, marked, strict=True):
            self._review_event("mark_stale", out, why, who.name, run_id)
        return marked

    def record_negative_feedback(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        actor: ActorArg,
        run_id: str | None = None,
    ) -> Memory:
        """A retrieved memory was used and the verifier rejected the claim resting on it. Counts
        it on the memory; at `negative_threshold` the memory goes stale (`negative_feedback`)."""
        who = self._authorize(actor, MemoryAction.FEEDBACK, workspace_id, run_id=run_id)
        with self._lock:
            m = self._get(workspace_id, memory_id)
            if m.status is not MemoryStatus.APPROVED:
                raise IllegalMemoryTransition(f"feedback on a {m.status.value} memory")
            out = self._store.bump_feedback(workspace_id, memory_id)
            if negative_feedback(out) >= self._negative_threshold:
                out = self._store.update_status(
                    workspace_id,
                    memory_id,
                    MemoryStatus.STALE,
                    reason=Reason.NEGATIVE_FEEDBACK.value,
                    now=self._clock(),
                )
                self._review_event("mark_stale", out, Reason.NEGATIVE_FEEDBACK, who.name, run_id)
        return out

    def record_recurrence(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        actor: ActorArg,
        run_id: str | None = None,
    ) -> Memory:
        """A later run proposed the same lesson again: count it on the live row instead of storing
        a duplicate. No status change, no new version; a rejected, stale-and-gone or superseded
        row is not counted. The caller needs the right to PROPOSE that kind."""
        with self._lock:
            m = self._get(workspace_id, memory_id)
            who = self._authorize(
                actor, MemoryAction.PROPOSE, workspace_id, kind=m.kind, run_id=run_id
            )
            if m.status not in LIVE_STATUSES:
                raise IllegalMemoryTransition(f"recurrence on a {m.status.value} memory")
            out = self._store.bump_occurrence(workspace_id, memory_id)
        self._emit(
            run_id,
            workspace_id,
            "recur",
            out.status.value,
            Reason.DUPLICATE,
            key=out.key,
            kind=out.kind,
            sha=out.content_sha256,
            memory_id=out.id,
            actor=who.role.value,
            agent_run_id=who.agent_run_id,
        )
        return out

    def revalidate(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        actor: ActorArg,
        context: StalenessContext | None = None,
        expires_at: datetime | None = None,
        run_id: str | None = None,
    ) -> Memory:
        """A human confirms a stale memory still holds: a NEW approved version with the current
        dataset snapshot and schema fingerprint, the feedback counter reset and the expiry kept
        if still in the future (else `expires_at`, else none). Without the new snapshot the next
        sweep would just mark it stale again."""
        who = self._authorize(actor, MemoryAction.REVALIDATE, workspace_id, run_id=run_id)
        with self._lock:
            old = self._get(workspace_id, memory_id)
            if old.status is not MemoryStatus.STALE:
                raise IllegalMemoryTransition(f"cannot revalidate a {old.status.value} memory")
            ctx = context or (self._context_for(workspace_id) if self._context_for else None)
            now = self._clock()
            structured = _clean(old.structured)
            table = structured.get("table")
            if ctx is not None and isinstance(table, str) and "schema_fingerprint" in structured:
                fp = {k.lower(): v for k, v in ctx.schema_fingerprints.items()}.get(table.lower())
                if fp is not None:
                    structured["schema_fingerprint"] = fp
            keep_expiry = old.expires_at if old.expires_at and old.expires_at > now else None
            new = self._new_version(
                old,
                content=old.content,
                structured=structured,
                status=MemoryStatus.APPROVED,
                reason=Reason.REVALIDATED,
            ).model_copy(
                update={
                    "dataset_hash": ctx.dataset_hash
                    if ctx is not None and ctx.dataset_hash is not None
                    else old.dataset_hash,
                    "expires_at": expires_at or keep_expiry,
                }
            )
            out = self._store.replace(workspace_id, old.id, new, now=now)
        self._review_event("revalidate", out, Reason.REVALIDATED, who.name, run_id)
        return out

    def _new_version(
        self,
        old: Memory,
        *,
        content: str,
        structured: Mapping[str, Any],
        status: MemoryStatus,
        reason: Reason,
        evidence_from: Memory | None = None,
        confidence: float | None = None,
        conflicts_with: str | None = None,
    ) -> Memory:
        now = self._clock()
        src = evidence_from or old
        return old.model_copy(
            update={
                "id": self._new_id(),
                "version": self._next_version(old.workspace_id, old.kind, old.key),
                "status": status,
                "content": content.strip(),
                "structured": dict(structured),
                "content_sha256": content_sha256(old.kind, content),
                "evidence": src.evidence,
                "confidence": old.confidence if confidence is None else confidence,
                "conflicts_with": conflicts_with,
                "superseded_by": None,
                "status_reason": reason.value,
                "hit_count": 0,
                "last_used_at": None,
                "created_at": now,
                "updated_at": now,
            }
        )

    def edit(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        content: str,
        structured: Mapping[str, Any] | None = None,
        actor: ActorArg,
        run_id: str | None = None,
    ) -> Memory:
        """A reviewer's correction: a NEW version (same status, same evidence) supersedes the
        old row. The text passes the same safety checks as an agent's."""
        who = self._authorize(actor, MemoryAction.EDIT, workspace_id, run_id=run_id)
        with self._lock:
            old = self._get(workspace_id, memory_id)
            if old.status not in (MemoryStatus.CANDIDATE, MemoryStatus.APPROVED):
                raise IllegalMemoryTransition(f"cannot edit a {old.status.value} memory")
            data = _clean(old.structured if structured is None else structured)
            bad = check_content(old.key, content, data, self._config)
            if bad is not None:
                raise ValueError(f"edit refused: {bad.reason.value} ({bad.detail})")
            new = self._new_version(
                old,
                content=content,
                structured=data,
                status=old.status,
                reason=Reason.HUMAN_EDITED,
                conflicts_with=old.conflicts_with,
            )
            out = self._store.replace(workspace_id, old.id, new, now=self._clock())
        self._review_event("edit", out, Reason.HUMAN_EDITED, who.name, run_id)
        return out

    def supersede(
        self,
        workspace_id: str,
        old_id: str,
        candidate: Candidate,
        ctx: WriteContext,
        *,
        actor: ActorArg,
    ) -> Decision:
        """Replace an approved memory by a reviewed new version, approved at once (the actor is
        a human or an explicitly authorised process). The candidate still passes every safety,
        evidence and scope check; only the conflict rule is waived, for `old_id` alone."""
        who = self._authorize(actor, MemoryAction.SUPERSEDE, workspace_id, run_id=ctx.run_id)
        with self._lock:
            if ctx.workspace_id != workspace_id:
                return Decision(
                    outcome=Outcome.REJECTED,
                    reason=Reason.WORKSPACE_MISMATCH,
                    detail="context is for another workspace",
                )
            old = self._get(workspace_id, old_id)
            if old.status not in (MemoryStatus.APPROVED, MemoryStatus.STALE):
                raise IllegalMemoryTransition(f"cannot supersede a {old.status.value} memory")
            if (candidate.kind, normalize_key(candidate.key)) != (old.kind, old.key):
                return Decision(
                    outcome=Outcome.REJECTED,
                    reason=Reason.BAD_KEY,
                    detail="a new version must keep the kind and key",
                )
            verdict = self._verdict(candidate, ctx, ignore_id=old.id)
            if verdict.outcome is Outcome.REJECTED:
                decision = Decision(
                    outcome=Outcome.REJECTED,
                    reason=verdict.reason,
                    detail=verdict.detail,
                    memory_id=verdict.matched_id,
                )
            elif verdict.sha256 == old.content_sha256:
                decision = Decision(
                    outcome=Outcome.REJECTED,
                    reason=Reason.DUPLICATE,
                    detail="same content as the memory being replaced",
                    memory_id=old.id,
                )
            else:
                new = self._build(
                    candidate,
                    ctx,
                    verdict,
                    status=MemoryStatus.APPROVED,
                    version=self._next_version(workspace_id, old.kind, old.key),
                    reason=Reason.SUPERSEDED.value,
                )
                self._store.replace(workspace_id, old.id, new, now=self._clock())
                decision = Decision(
                    outcome=Outcome.APPROVED,
                    reason=Reason.SUPERSEDED,
                    memory_id=new.id,
                    version=new.version,
                )
        self._emit(
            ctx.run_id,
            workspace_id,
            "supersede",
            decision.outcome,
            decision.reason,
            key=old.key,
            kind=old.kind,
            sha=verdict.sha256,
            memory_id=decision.memory_id,
            detail=decision.detail,
            actor=who.name,
            agent_run_id=ctx.agent_run_id,
        )
        return decision

    def delete(
        self, workspace_id: str, memory_id: str, *, actor: ActorArg, run_id: str | None = None
    ) -> int:
        """Erase a memory and ALL its versions (privacy: no history of deleted text is kept).
        Returns the number of rows removed."""
        who = self._authorize(actor, MemoryAction.DELETE, workspace_id, run_id=run_id)
        with self._lock:
            m = self._get(workspace_id, memory_id)
            n = self._store.delete_lineage(workspace_id, m.kind, m.key)
        self._review_event("delete", m, Reason.DELETED, who.name, run_id)
        return n

    # -- read path -----------------------------------------------------------------------------
    def retrieve(
        self,
        workspace_id: str,
        query: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        k: int = 5,
        budget_tokens: int = 600,
        counter: TokenCounter = DEFAULT_COUNTER,
        actor: MemoryActor | None = None,
        run_id: str | None = None,
    ) -> list[RetrievedMemory]:
        """Approved, unexpired memories ranked for `query` within `budget_tokens`; bumps the hit
        counters of what is returned (the one write on the read path, owned by the manager).

        `actor` defaults to the orchestrator of `workspace_id` (the existing call sites). Kinds the
        actor's role may not read are dropped from the request (each drop is a denial event); an
        actor of another workspace gets nothing."""
        who = actor or MemoryActor(role=MemoryRole.ORCHESTRATOR, workspace_id=workspace_id)
        if who.workspace_id != workspace_id:
            self._deny(who, MemoryAction.READ, workspace_id, "actor belongs to another workspace")
            return []
        allowed = self._policy.kinds_for(who.role, MemoryAction.READ)
        wanted = set(MemoryKind) if kinds is None else set(kinds)
        for kind in sorted(wanted - allowed, key=str) if kinds is not None else ():
            self._deny(who, MemoryAction.READ, workspace_id, "kind not readable by role", kind=kind)
        kinds = wanted & allowed
        if not kinds:
            return []
        with self._lock:
            now = self._clock()
            got = retrieve(
                self._store,
                workspace_id,
                query,
                now=now,
                kinds=None if kinds == set(MemoryKind) else kinds,
                k=k,
                budget_tokens=budget_tokens,
                counter=counter,
                hybrid=self._hybrid,
            )
            self._store.record_hits(workspace_id, [r.memory.id for r in got], now)
        if run_id is not None and got and self._sink is not None:
            # which memories this run was shown (ids and keys only, never content): ADA-324
            self._sink.emit(
                run_id,
                EventType.TOOL_RESULT,
                node=NODE,
                payload={
                    "kind": USED_KIND,
                    "workspace_id": workspace_id,
                    "memories": [
                        {
                            "id": r.memory.id,
                            "kind": r.memory.kind.value,
                            "key": r.memory.key,
                            "version": r.memory.version,
                        }
                        for r in got
                    ],
                },
            )
        return got

    # -- review queue --------------------------------------------------------------------------
    def list(
        self,
        workspace_id: str,
        *,
        statuses: Collection[MemoryStatus] | None = None,
        kinds: Collection[MemoryKind] | None = None,
        limit: int = 200,
        actor: ActorArg | None = None,
    ) -> list[Memory]:
        """Every status, for review. Human reviewer only (`actor` defaults to one: the existing
        callers are the review tooling)."""
        self._authorize(actor or "reviewer", MemoryAction.REVIEW, workspace_id)
        return self._store.list(workspace_id, kinds=kinds, statuses=statuses, limit=limit)

    def history(
        self, workspace_id: str, kind: MemoryKind, key: str, *, actor: ActorArg | None = None
    ) -> list[Memory]:
        self._authorize(actor or "reviewer", MemoryAction.REVIEW, workspace_id)
        return self._store.history(workspace_id, kind, normalize_key(key))

    def get(self, workspace_id: str, memory_id: str, *, actor: ActorArg | None = None) -> Memory:
        self._authorize(actor or "reviewer", MemoryAction.REVIEW, workspace_id)
        return self._get(workspace_id, memory_id)


def _clean(structured: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the manager-owned counter key: proposals and edits cannot set or carry it."""
    return {k: v for k, v in structured.items() if k not in (FEEDBACK_KEY, OCCURRENCES_KEY)}
