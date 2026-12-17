"""Reflect extractors for the run signals added after the first Reflect (plan section 8).

Each extractor turns ONE kind of run signal into a STRUCTURED candidate lesson. Nothing from tool
output, SQL, code or data is copied: a lesson is built from a closed vocabulary (failure classes,
detector names, fix patterns written here) plus ids and, at most, a short planner-written
hypothesis statement or identifier-shaped schema names, and every candidate text is screened with
`memory.safety` before it is proposed. A candidate is only ever PROPOSED through the Memory
Manager (the write gate decides, nothing here is approved), carries its provenance (run id, agent
run id, evidence ids in `structured`) and is a hint, never a fact.

Signals and lessons:

* python repair that succeeded and whose run later fed a verified finding -> `query_pattern`
* stuck pattern that ended in a verified finding after a hint or narrowing -> `query_pattern`
* verifier memory veto -> negative feedback through the Manager (`VetoFact`), not a candidate
* hypothesis refuted by verified refuting findings -> `caveat` with `last_validated_at`
* schema assumption invalid -> `data_quirk` naming the identifiers involved
* cost budget exhausted -> `caveat`, an episodic plan-shape summary (cost, costly steps, no claims)

The facts are collected by `pipeline.memory.collect_signal_facts`; everything here is pure.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from dataworker.memory.models import (
    MAX_CONTENT_CHARS,
    MAX_EVIDENCE,
    MAX_KEY_CHARS,
    Candidate,
    EvidenceRef,
    MemoryKind,
    normalize_key,
)
from dataworker.memory.safety import scan_text

MAX_SIGNAL_CANDIDATES = 3  # per run, all signal extractors together
MAX_VETOES = 5  # negative-feedback calls per run
LAST_VALIDATED_KEY = "last_validated_at"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_DOTTED = re.compile(
    r"(?<![\w.@])([A-Za-z_][A-Za-z0-9_]{0,62})\.([A-Za-z_][A-Za-z0-9_]{0,62})(?![\w.])"
)

# -- facts ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class PythonRepairFact:
    """A `python_repair` attempt that succeeded, tied to the step and the findings of that step."""

    failure_class: str  # a `sandbox.classify.PythonFailure` value
    tool: str
    agent_run_id: str | None
    step_id: str | None
    verified_finding_ids: tuple[str, ...]  # verified findings of that step (empty: no lesson)


@dataclass(frozen=True)
class StuckFact:
    detector: str
    rung: int  # the highest rung reached (1 hint, 2 narrowing, 3 stop)
    tool: str | None
    agent_run_id: str | None
    step_id: str | None
    verified_finding_ids: tuple[str, ...]


@dataclass(frozen=True)
class VetoFact:
    """A `memory_deprecation_proposed` event: a claim resting on this memory was vetoed."""

    memory_id: str
    finding_id: str
    agent_run_id: str | None = None
    feedback_recorded: bool = False  # the verifier already counted it through the Manager


@dataclass(frozen=True)
class RefutedHypothesisFact:
    hypothesis_id: str
    statement: str  # written by the planner; screened before use
    refuting_finding_ids: tuple[str, ...]  # verified findings with status "refuted"
    evidence_artifact_ids: tuple[str, ...] = ()
    validated_at: str = ""  # ISO timestamp of the refutation


@dataclass(frozen=True)
class SchemaAssumptionFact:
    finding_id: str
    step_id: str | None
    refs: tuple[str, ...]  # identifier-shaped `table.column` names found in the finding
    verified: bool = True  # the finding was not rejected by verification


@dataclass(frozen=True)
class CostFact:
    spent_usd: float
    max_usd: float | None
    phases: tuple[tuple[str, float], ...] = ()  # (phase, dollars spent in it), largest first
    steps: tuple[tuple[str, str, int], ...] = ()  # (step id, intent or tool hint, tokens)
    validated_at: str = ""


@dataclass(frozen=True)
class SignalFacts:
    python_repairs: tuple[PythonRepairFact, ...] = ()
    stuck: tuple[StuckFact, ...] = ()
    vetoes: tuple[VetoFact, ...] = ()
    refuted: tuple[RefutedHypothesisFact, ...] = ()
    schema_assumptions: tuple[SchemaAssumptionFact, ...] = ()
    cost: CostFact | None = None

    def is_empty(self) -> bool:
        return not (
            self.python_repairs
            or self.stuck
            or self.vetoes
            or self.refuted
            or self.schema_assumptions
            or self.cost
        )


@dataclass(frozen=True)
class SignalProposal:
    source: str  # "signal:<name>"
    candidate: Candidate
    agent_run_id: str | None = None


# -- closed vocabularies -------------------------------------------------------------------

_FIX_PATTERNS: dict[str, tuple[str, str]] = {
    # python failure class -> (what failed, abstract fix pattern)
    "syntax_error": ("syntax", "fix brackets, quotes and indentation and change nothing else"),
    "reference_error": (
        "name or column reference",
        "use only column names and dtypes from the input schema and define every name before use",
    ),
    "dtype_shape": (
        "dtype or shape",
        "cast the column to a numeric type (non-strict) before aggregating or comparing, and "
        "align lengths before combining",
    ),
    "import_not_allowed": (
        "disallowed import",
        "use only polars and the standard library",
    ),
    "empty_input": (
        "empty input",
        "check that the input has rows before computing statistics",
    ),
    "invalid_data": (
        "invalid data for a statistic",
        "drop nulls and make sure there are enough rows before running a statistics tool",
    ),
    "timeout": ("timeout", "aggregate or filter first so the computation touches fewer rows"),
    "memory_limit": ("memory limit", "aggregate or select fewer columns before heavy work"),
    "output_too_large": ("oversized output", "return an aggregate or a bounded sample"),
}

_STUCK_LESSONS: dict[str, str] = {
    "repeat": (
        "kept repeating the same call; after a corrective hint it varied the table, column or "
        "aggregate"
    ),
    "error_loop": (
        "kept failing with the same error class; after a corrective hint it changed approach "
        "(another tool or a narrower query)"
    ),
    "oscillation": (
        "alternated between two calls; after a corrective hint it committed to one narrower "
        "question"
    ),
    "no_progress": (
        "got results that added nothing new; after a corrective hint it narrowed the question to "
        "a specific table or aggregate"
    ),
}


# -- helpers -------------------------------------------------------------------------------


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _safe(*texts: str) -> bool:
    """True when `memory.safety` finds nothing in the texts."""
    return scan_text(list(texts)) is None


def schema_refs(*texts: str | None, limit: int = 3) -> tuple[str, ...]:
    """Identifier-shaped `table.column` names mentioned in the texts. Pure string matching: the
    caller's text is never copied, only names of this shape (letters, digits, underscores)."""
    out: list[str] = []
    for t in texts:
        for m in _DOTTED.finditer(t or ""):
            ref = f"{m.group(1)}.{m.group(2)}"
            if ref.lower() not in {r.lower() for r in out}:
                out.append(ref)
            if len(out) >= limit:
                return tuple(out)
    return tuple(out)


def _short_key(prefix: str, text: str) -> str:
    """`<prefix>_<slug>_<digest>`, short on purpose: the safety scan reads a long run of
    identifier characters as a possible secret."""
    digest = hashlib.sha256(text.casefold().encode()).hexdigest()[:6]
    return f"{prefix}_{normalize_key(text)[:18].strip('_')}_{digest}"


def _evidence(run_id: str, finding_ids: Sequence[str], artifact_ids: Sequence[str] = ()):
    refs = [EvidenceRef(kind="finding", id=i[:128], run_id=run_id) for i in finding_ids if i]
    refs += [EvidenceRef(kind="artifact", id=i[:128], run_id=run_id) for i in artifact_ids if i]
    return tuple(dict.fromkeys(refs))[:MAX_EVIDENCE]


def _candidate(
    *,
    workspace_id: str,
    run_id: str,
    agent_run_id: str | None,
    name: str,
    kind: MemoryKind,
    key: str,
    content: str,
    confidence: float,
    evidence: tuple[EvidenceRef, ...],
    extra: dict[str, Any] | None = None,
    finding_id: str | None = None,
    step_id: str | None = None,
    dataset_hash: str | None = None,
) -> Candidate | None:
    """The candidate, or None when it has no evidence or its text trips `memory.safety`."""
    if not evidence:
        return None
    key = normalize_key(key)[:MAX_KEY_CHARS].strip("_")
    content = _clip(content, MAX_CONTENT_CHARS)
    structured: dict[str, Any] = {
        "origin": f"signal:{name}",
        "run_id": run_id,
        "agent_run_id": agent_run_id,
        "evidence_ids": [e.id for e in evidence],
        **(extra or {}),
    }
    if not key or not _safe(key, content, *[str(v) for v in structured.values()]):
        return None
    return Candidate(
        workspace_id=workspace_id,
        kind=kind,
        key=key,
        content=content,
        structured=structured,
        evidence=evidence,
        confidence=confidence,
        finding_id=finding_id[:128] if finding_id else None,
        step_id=step_id[:64] if step_id else None,
        dataset_hash=dataset_hash,
    )


# -- extractors ----------------------------------------------------------------------------

Common = dict[str, Any]


def _python_repairs(f: SignalFacts, c: Common) -> list[SignalProposal]:
    out: list[SignalProposal] = []
    for r in f.python_repairs:
        text = _FIX_PATTERNS.get(r.failure_class)
        if text is None or not r.verified_finding_ids or not _NAME.match(r.tool):
            continue
        label, fix = text
        cand = _candidate(
            **c,
            agent_run_id=r.agent_run_id,
            name="python_repair",
            kind=MemoryKind.QUERY_PATTERN,
            key=f"python_repair_{r.failure_class}",
            content=(
                f"A Python analysis step failed with a {label} error and was repaired "
                f"automatically; the repaired run supported a verified finding. Fix pattern: "
                f"{fix}."
            ),
            confidence=0.6,
            evidence=_evidence(c["run_id"], r.verified_finding_ids),
            extra={"failure_class": r.failure_class, "tool": r.tool},
            finding_id=r.verified_finding_ids[0],
            step_id=r.step_id,
        )
        if cand:
            out.append(SignalProposal("signal:python_repair", cand, r.agent_run_id))
    return out


def _stuck(f: SignalFacts, c: Common) -> list[SignalProposal]:
    out: list[SignalProposal] = []
    for s in f.stuck:
        lesson = _STUCK_LESSONS.get(s.detector)
        # rung 3 ended the investigation: that is not an approach that unstuck anything
        if lesson is None or not 1 <= s.rung <= 2 or not s.verified_finding_ids:
            continue
        tool = f" (the repeating tool was {s.tool})" if s.tool and _NAME.match(s.tool) else ""
        narrowed = " The repeating tool was withheld for one turn." if s.rung == 2 else ""
        cand = _candidate(
            **c,
            agent_run_id=s.agent_run_id,
            name="stuck",
            kind=MemoryKind.QUERY_PATTERN,
            key=f"unstuck_{s.detector}",
            content=(
                f"An investigation {lesson}{tool} and then reached a verified finding.{narrowed} "
                "When a similar loop starts, change the table, column, aggregate or tool "
                "instead of repeating the call."
            ),
            confidence=0.55,
            evidence=_evidence(c["run_id"], s.verified_finding_ids),
            extra={"detector": s.detector, "rung": s.rung},
            finding_id=s.verified_finding_ids[0],
            step_id=s.step_id,
        )
        if cand:
            out.append(SignalProposal("signal:stuck", cand, s.agent_run_id))
    return out


def _refuted(f: SignalFacts, c: Common) -> list[SignalProposal]:
    out: list[SignalProposal] = []
    for h in f.refuted:
        stmt = _clip(h.statement, 160)
        if not stmt or not h.refuting_finding_ids or not h.validated_at:
            continue
        ids = ", ".join(h.refuting_finding_ids[:5])
        digest = hashlib.sha256(stmt.casefold().encode()).hexdigest()[:8]
        cand = _candidate(
            **c,
            agent_run_id=None,
            name="refuted_hypothesis",
            kind=MemoryKind.CAVEAT,
            key=f"not_holds_{normalize_key(stmt)[:14].strip('_')}_{digest}",
            content=(
                f"The hypothesis '{stmt}' does not hold for this workspace's dataset "
                f"(refuted by verified findings: {ids}). Treat it as a hint and re-check it if "
                "the data changes."
            ),
            confidence=0.65,
            evidence=_evidence(c["run_id"], h.refuting_finding_ids, h.evidence_artifact_ids),
            extra={LAST_VALIDATED_KEY: h.validated_at, "hypothesis_id": h.hypothesis_id},
            finding_id=h.refuting_finding_ids[0],
        )
        if cand:
            out.append(SignalProposal("signal:refuted_hypothesis", cand))
    return out


def _schema(f: SignalFacts, c: Common) -> list[SignalProposal]:
    out: list[SignalProposal] = []
    for a in f.schema_assumptions:
        refs = tuple(r for r in a.refs if all(_IDENT.match(p) for p in r.split(".")))
        if not a.verified or not refs:
            continue
        cand = _candidate(
            **c,
            agent_run_id=None,
            name="schema_assumption",
            kind=MemoryKind.DATA_QUIRK,
            key=_short_key("schema", refs[0]),
            content=(
                f"A plan assumed a schema detail about {', '.join(refs)} that turned out to be "
                "wrong; check the actual table and column definitions in the profiled schema "
                "before relying on it."
            ),
            confidence=0.5,
            evidence=_evidence(c["run_id"], [a.finding_id]),
            extra={"refs": list(refs)},
            finding_id=a.finding_id,
            step_id=a.step_id,
        )
        if cand:
            out.append(SignalProposal("signal:schema_assumption", cand))
    return out


def _cost(f: SignalFacts, c: Common, evidence_ids: Sequence[str]) -> list[SignalProposal]:
    cost = f.cost
    if cost is None or not evidence_ids:
        return []
    steps = [(i, lbl, t) for i, lbl, t in cost.steps if _ID.match(i) and _NAME.match(lbl)][:3]
    phases = [(p, d) for p, d in cost.phases if _NAME.match(p)][:3]
    limit = f" of {cost.max_usd:.2f}" if cost.max_usd is not None else ""
    parts = [
        f"A run stopped on its dollar budget after spending about {cost.spent_usd:.2f}{limit} USD."
    ]
    if phases:
        parts.append("Costliest phases: " + ", ".join(f"{p} ({d:.2f})" for p, d in phases) + ".")
    if steps:
        parts.append(
            "Costliest steps: " + ", ".join(f"{i} ({lbl}, {t} tokens)" for i, lbl, t in steps) + "."
        )
    parts.append("Plan fewer or narrower steps for a similar objective. This records no result.")
    cand = _candidate(
        **c,
        agent_run_id=None,
        name="cost_exhausted",
        kind=MemoryKind.CAVEAT,
        key="plan_shape_cost_exhausted",
        content=" ".join(parts),
        confidence=0.5,
        evidence=_evidence(c["run_id"], evidence_ids[:3]),
        extra={
            "episodic": True,
            "spent_usd": round(cost.spent_usd, 4),
            "max_usd": cost.max_usd,
            "costly_steps": [i for i, _, _ in steps],
            LAST_VALIDATED_KEY: cost.validated_at,
        },
        finding_id=evidence_ids[0],
    )
    return [SignalProposal("signal:cost_exhausted", cand)] if cand else []


def extract_signal_candidates(
    facts: SignalFacts,
    *,
    workspace_id: str,
    run_id: str,
    dataset_hash: str | None = None,
    evidence_ids: Sequence[str] = (),
    limit: int = MAX_SIGNAL_CANDIDATES,
) -> list[SignalProposal]:
    """The candidates of every signal, deduplicated by (kind, key) and capped at `limit`.

    `evidence_ids` are the ids of this run's findings; a lesson with no evidence of this run is
    dropped (the cost summary cites the first of them). Pure and deterministic. Vetoes are not
    candidates: `Reflector` sends them to the Memory Manager as negative feedback.
    """
    if facts.is_empty():
        return []
    common: Common = {
        "workspace_id": workspace_id,
        "run_id": run_id,
        "dataset_hash": dataset_hash,
    }
    extractors: list[Callable[[], list[SignalProposal]]] = [
        lambda: _python_repairs(facts, common),
        lambda: _stuck(facts, common),
        lambda: _refuted(facts, common),
        lambda: _schema(facts, common),
        lambda: _cost(facts, common, evidence_ids),
    ]
    out: list[SignalProposal] = []
    seen: set[tuple[MemoryKind, str]] = set()
    for run in extractors:
        for p in run():
            ident = (p.candidate.kind, normalize_key(p.candidate.key))
            if ident not in seen and len(out) < limit:
                seen.add(ident)
                out.append(p)
    return out


__all__ = [
    "LAST_VALIDATED_KEY",
    "MAX_SIGNAL_CANDIDATES",
    "MAX_VETOES",
    "CostFact",
    "PythonRepairFact",
    "RefutedHypothesisFact",
    "SchemaAssumptionFact",
    "SignalFacts",
    "SignalProposal",
    "StuckFact",
    "VetoFact",
    "extract_signal_candidates",
    "schema_refs",
]
