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

import threading
import uuid
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime
from typing import Any

from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.memory.gate import (
    EvidenceChecker,
    GateConfig,
    GateVerdict,
    StaticEvidenceChecker,
    check_content,
    evaluate,
)
from dataworker.memory.models import (
    LIVE_STATUSES,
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
from dataworker.memory.retrieval import RetrievedMemory, retrieve
from dataworker.memory.staleness import select_stale
from dataworker.memory.store import MemoryStore

NODE = "memory_manager"
EVENT_KIND = "memory_decision"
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
    ) -> None:
        self._store = store
        self._evidence = evidence or StaticEvidenceChecker()
        self._sink = sink
        self._config = config or GateConfig()
        self._clock = clock
        self._new_id = new_id
        self._lock = threading.RLock()

    @property
    def config(self) -> GateConfig:
        return self._config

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
            structured=dict(candidate.structured),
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

    def propose(self, candidate: Candidate, ctx: WriteContext) -> Decision:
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
        self, workspace_id: str, memory_id: str, *, actor: str, run_id: str | None = None
    ) -> Memory:
        """candidate|stale -> approved; an approved row of the same key it conflicts with is
        superseded atomically (a human saw the conflict and chose the newer text)."""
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
        self._review_event("approve", out, Reason.HUMAN_APPROVED, actor, run_id)
        return out

    def reject(
        self, workspace_id: str, memory_id: str, *, actor: str, run_id: str | None = None
    ) -> Memory:
        with self._lock:
            out = self._store.update_status(
                workspace_id,
                memory_id,
                MemoryStatus.REJECTED,
                reason=Reason.HUMAN_REJECTED.value,
                now=self._clock(),
            )
        self._review_event("reject", out, Reason.HUMAN_REJECTED, actor, run_id)
        return out

    def mark_stale(
        self,
        workspace_id: str,
        memory_id: str,
        *,
        reason: Reason = Reason.MARKED_STALE,
        actor: str = "system",
        run_id: str | None = None,
    ) -> Memory:
        with self._lock:
            out = self._store.update_status(
                workspace_id,
                memory_id,
                MemoryStatus.STALE,
                reason=reason.value,
                now=self._clock(),
            )
        self._review_event("mark_stale", out, reason, actor, run_id)
        return out

    def sweep_stale(
        self,
        workspace_id: str,
        *,
        current_dataset_hash: str | None = None,
        run_id: str | None = None,
    ) -> list[Memory]:
        """Apply the staleness rules (expiry, source dataset hash changed) to approved rows."""
        with self._lock:
            approved = self._store.list(
                workspace_id, statuses=[MemoryStatus.APPROVED], limit=10_000
            )
            hits = select_stale(
                approved, now=self._clock(), current_dataset_hash=current_dataset_hash
            )
            marked = [
                self._store.update_status(
                    workspace_id,
                    m.id,
                    MemoryStatus.STALE,
                    reason=why.value,
                    now=self._clock(),
                )
                for m, why in hits
            ]
        for (_, why), out in zip(hits, marked, strict=True):
            self._review_event("mark_stale", out, why, "system", run_id)
        return marked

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
        actor: str,
        run_id: str | None = None,
    ) -> Memory:
        """A reviewer's correction: a NEW version (same status, same evidence) supersedes the
        old row. The text passes the same safety checks as an agent's."""
        with self._lock:
            old = self._get(workspace_id, memory_id)
            if old.status not in (MemoryStatus.CANDIDATE, MemoryStatus.APPROVED):
                raise IllegalMemoryTransition(f"cannot edit a {old.status.value} memory")
            data = dict(old.structured if structured is None else structured)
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
        self._review_event("edit", out, Reason.HUMAN_EDITED, actor, run_id)
        return out

    def supersede(
        self,
        workspace_id: str,
        old_id: str,
        candidate: Candidate,
        ctx: WriteContext,
        *,
        actor: str,
    ) -> Decision:
        """Replace an approved memory by a reviewed new version, approved at once (the actor is
        a human or an explicitly authorised process). The candidate still passes every safety,
        evidence and scope check; only the conflict rule is waived, for `old_id` alone."""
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
            actor=actor,
            agent_run_id=ctx.agent_run_id,
        )
        return decision

    def delete(
        self, workspace_id: str, memory_id: str, *, actor: str, run_id: str | None = None
    ) -> int:
        """Erase a memory and ALL its versions (privacy: no history of deleted text is kept).
        Returns the number of rows removed."""
        with self._lock:
            m = self._get(workspace_id, memory_id)
            n = self._store.delete_lineage(workspace_id, m.kind, m.key)
        self._review_event("delete", m, Reason.DELETED, actor, run_id)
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
    ) -> list[RetrievedMemory]:
        """Approved, unexpired memories ranked for `query` within `budget_tokens`; bumps the hit
        counters of what is returned (the one write on the read path, owned by the manager)."""
        with self._lock:
            now = self._clock()
            got = retrieve(
                self._store,
                workspace_id,
                query,
                now=now,
                kinds=kinds,
                k=k,
                budget_tokens=budget_tokens,
                counter=counter,
            )
            self._store.record_hits(workspace_id, [r.memory.id for r in got], now)
        return got

    # -- review queue --------------------------------------------------------------------------
    def list(
        self,
        workspace_id: str,
        *,
        statuses: Collection[MemoryStatus] | None = None,
        kinds: Collection[MemoryKind] | None = None,
        limit: int = 200,
    ) -> list[Memory]:
        return self._store.list(workspace_id, kinds=kinds, statuses=statuses, limit=limit)

    def history(self, workspace_id: str, kind: MemoryKind, key: str) -> list[Memory]:
        return self._store.history(workspace_id, kind, normalize_key(key))
