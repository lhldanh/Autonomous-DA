"""The write gate: a deterministic admit / reject decision for one proposed memory.

`evaluate` is a pure function of the candidate, the write context, the workspace's live memories
and an evidence lookup. No model, no clock, no randomness: the same input gives the same verdict,
so the gate can be unit-tested with adversarial text and replayed. Nothing here writes.

Order (cheapest and most security-relevant first): scope, per-run cap, size and shape, hidden
characters, injection, secrets / URLs / personal data, evidence, confidence, duplicates, conflict
with an approved memory (which needs a human, never a silent overwrite), then the auto-approve
policy (default: nothing is auto-approved).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from dataworker.events.payload import default_redact
from dataworker.memory.models import (
    LIVE_STATUSES,
    MAX_CONTENT_CHARS,
    MAX_EVIDENCE,
    MAX_KEY_CHARS,
    MAX_STRUCTURED_BYTES,
    Candidate,
    EvidenceRef,
    Memory,
    MemoryKind,
    MemoryStatus,
    Outcome,
    Reason,
    WriteContext,
    content_sha256,
    normalize_key,
)
from dataworker.memory.safety import iter_strings, scan_text, structured_size
from dataworker.text2sql.text import tokenize


@dataclass(frozen=True)
class GateConfig:
    max_content_chars: int = MAX_CONTENT_CHARS
    max_structured_bytes: int = MAX_STRUCTURED_BYTES
    max_key_chars: int = MAX_KEY_CHARS
    max_evidence: int = MAX_EVIDENCE
    min_evidence: int = 1
    min_confidence: float = 0.5
    max_writes_per_run: int = 5
    near_duplicate_similarity: float = 0.85
    allow_urls: bool = False
    # kind -> minimum confidence for auto-approval. Empty by default: everything stays a
    # candidate until a human approves it.
    auto_approve: Mapping[MemoryKind, float] = field(default_factory=dict)


class EvidenceChecker(Protocol):
    def exists(self, ref: EvidenceRef) -> bool:
        """True if the referenced finding / step / artifact / query exists for `ref.run_id`."""
        ...


class StaticEvidenceChecker:
    """An explicit allow-list of (run_id, kind, id); handy in tests and replays."""

    def __init__(self, refs: Collection[tuple[str, str, str]] = ()) -> None:
        self._refs = set(refs)

    def add(self, run_id: str, kind: str, id: str) -> None:
        self._refs.add((run_id, kind, id))

    def exists(self, ref: EvidenceRef) -> bool:
        return (ref.run_id, ref.kind, ref.id) in self._refs


@dataclass(frozen=True)
class GateVerdict:
    outcome: Outcome
    reason: Reason
    detail: str = ""
    key: str = ""  # canonical key (an existing peer's key when the candidate matches one)
    sha256: str = ""
    conflicts_with: str | None = None
    matched_id: str | None = None  # the memory a duplicate duplicates


def _reject(reason: Reason, detail: str, key: str = "", sha: str = "") -> GateVerdict:
    return GateVerdict(Outcome.REJECTED, reason, detail, key, sha)


def key_signature(key: str) -> tuple[str, ...]:
    return tuple(sorted(set(tokenize(key))))


def similarity(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def check_content(
    key: str, content: str, structured: Mapping[str, Any], config: GateConfig
) -> GateVerdict | None:
    """Size, shape and safety of the text. Returns a rejection, or None when it is clean.
    Also used for human edits: a reviewer must not be able to paste a secret either."""
    if not content.strip():
        return _reject(Reason.EMPTY, "content is empty")
    if len(content) > config.max_content_chars:
        return _reject(Reason.OVERSIZE, f"content over {config.max_content_chars} chars")
    if len(key) > config.max_key_chars * 2:
        return _reject(Reason.OVERSIZE, "key too long")
    nkey = normalize_key(key)
    if not nkey or len(nkey) > config.max_key_chars:
        return _reject(Reason.BAD_KEY, "key empty or too long after normalisation")
    data = dict(structured)
    try:
        strings = iter_strings(data)
        size = structured_size(data)
    except (ValueError, TypeError) as exc:
        return _reject(Reason.BAD_STRUCTURED, str(exc), nkey)
    if size > config.max_structured_bytes:
        return _reject(Reason.OVERSIZE, f"structured data over {config.max_structured_bytes} bytes")
    if default_redact(data) != data:
        return _reject(Reason.SECRET, "secret-looking key or value in structured data", nkey)
    found = scan_text([key, content, *strings], allow_urls=config.allow_urls)
    if found is not None:
        return _reject(found[0], found[1], nkey)
    return None


def evaluate(
    candidate: Candidate,
    ctx: WriteContext,
    *,
    config: GateConfig,
    live: Sequence[Memory],
    evidence: EvidenceChecker,
    run_writes: int,
    ignore_id: str | None = None,
) -> GateVerdict:
    """`live`: the workspace's candidate / approved / stale (and rejected, for exact repeats)
    memories of `candidate.kind`.
    `run_writes`: memories already stored from `ctx.run_id`. `ignore_id`: a row being replaced
    (not a peer for duplicate / conflict purposes)."""
    if candidate.workspace_id != ctx.workspace_id:
        return _reject(Reason.WORKSPACE_MISMATCH, "candidate is for another workspace")
    if run_writes >= config.max_writes_per_run:
        return _reject(Reason.RUN_CAP, f"run already wrote {config.max_writes_per_run} memories")

    bad = check_content(candidate.key, candidate.content, candidate.structured, config)
    if bad is not None:
        return bad
    key = normalize_key(candidate.key)
    sha = content_sha256(candidate.kind, candidate.content)

    if len(candidate.evidence) < config.min_evidence:
        return _reject(Reason.NO_EVIDENCE, "no evidence reference", key, sha)
    if len(candidate.evidence) > config.max_evidence:
        return _reject(Reason.OVERSIZE, "too many evidence references", key, sha)
    for ref in candidate.evidence:
        if ref.run_id != ctx.run_id:
            return _reject(Reason.EVIDENCE_FOREIGN_RUN, "evidence belongs to another run", key, sha)
    for ref in candidate.evidence:
        if not evidence.exists(ref):
            return _reject(
                Reason.EVIDENCE_MISSING, f"evidence {ref.kind}:{ref.id} not found", key, sha
            )
    if candidate.confidence < config.min_confidence:
        return _reject(Reason.LOW_CONFIDENCE, f"confidence below {config.min_confidence}", key, sha)

    known = [m for m in live if m.id != ignore_id and m.kind == candidate.kind]
    # A human-rejected row only blocks the exact same content from coming back.
    others = [m for m in known if m.status in LIVE_STATUSES]
    sig = key_signature(key)
    peers = [m for m in others if m.key == key or key_signature(m.key) == sig]
    canonical = peers[0].key if peers else key

    for m in known:
        if m.content_sha256 == sha:
            return GateVerdict(
                Outcome.REJECTED,
                Reason.DUPLICATE,
                "same content already stored"
                if m.status in LIVE_STATUSES
                else "same content was rejected before",
                canonical,
                sha,
                matched_id=m.id,
            )
    for m in peers:
        if m.status is MemoryStatus.CANDIDATE:
            return GateVerdict(
                Outcome.REJECTED,
                Reason.PENDING_CONFLICT,
                "a different candidate for this key awaits review",
                canonical,
                sha,
                matched_id=m.id,
            )
    peer_ids = {m.id for m in peers}
    for m in others:
        if (
            m.id not in peer_ids
            and similarity(m.content, candidate.content) >= config.near_duplicate_similarity
        ):
            return GateVerdict(
                Outcome.REJECTED,
                Reason.NEAR_DUPLICATE,
                "near-duplicate of a stored memory",
                canonical,
                sha,
                matched_id=m.id,
            )
    if peers:  # approved / stale with different content: a human decides, nothing is overwritten
        return GateVerdict(
            Outcome.REVIEW,
            Reason.CONFLICT,
            "differs from the stored memory for this key",
            canonical,
            sha,
            conflicts_with=peers[0].id,
        )

    threshold = config.auto_approve.get(candidate.kind)
    if threshold is not None and candidate.confidence >= threshold:
        return GateVerdict(Outcome.APPROVED, Reason.AUTO_APPROVED, "", canonical, sha)
    return GateVerdict(Outcome.CANDIDATE, Reason.OK, "", canonical, sha)
