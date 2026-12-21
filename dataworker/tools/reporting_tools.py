"""Reporting toolbox: write findings to the ledger and validate evidence ids.

``record_finding`` is the only tool here that writes state (one ledger row, id derived from the
run and call id so a replay writes it once). Both tools accept only artifact ids that exist in
the calling run; nothing is resolved from paths.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dataworker.investigator.ledger import (
    MAX_CAVEAT,
    MAX_EVIDENCE,
    Finding,
    FindingsLedger,
    finding_id,
)
from dataworker.memory.models import MemoryKind
from dataworker.memory.suggestions import (
    MAX_MEMORY_IDS,
    MAX_SUGGESTION_CONTENT,
    MAX_SUGGESTION_KEY,
    MAX_SUGGESTIONS,
    MemoryId,
    MemorySuggestion,
    resolve_finding_memory,
)
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import MAX_CLAIM
from dataworker.tools.artifact_tools import ArtifactAccess
from dataworker.tools.common import (
    ArtifactId,
    StrictArgs,
    fit_list,
    fit_text,
    free_text,
    shorten_text,
)
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec

TOOLBOX = "reporting"
CLAIM_ACCEPT_MAX = 1200  # accepted; the model is told MAX_CLAIM and a longer claim is shortened


def shorten_claim(claim: str, limit: int = MAX_CLAIM) -> str:
    """The claim cut to `limit` characters at a sentence end (else at a word, with an ellipsis)."""
    return shorten_text(claim, limit)


ACCEPT_LIST_MAX = 50  # ids accepted per list; the model is told the real limit, extras are dropped


class SuggestionArg(BaseModel):
    """`MemorySuggestion` as the model may send it: over-long text is shortened, not refused."""

    model_config = ConfigDict(extra="forbid")

    kind: MemoryKind = Field(description="schema_fact, data_quirk, query_pattern or caveat.")
    key: str = free_text(
        MAX_SUGGESTION_KEY,
        "Short snake_case name, e.g. orders_delivered_date_nullable",
        min_length=3,
        accept=400,
    )
    content: str = free_text(
        MAX_SUGGESTION_CONTENT,
        "One sentence in your own words; never paste query output or data values",
        min_length=10,
    )
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)

    def to_suggestion(self) -> MemorySuggestion:
        return MemorySuggestion(
            kind=self.kind,
            key=self.key.strip()[:MAX_SUGGESTION_KEY],
            content=shorten_text(self.content, MAX_SUGGESTION_CONTENT),
            confidence=self.confidence,
        )


class RecordFindingArgs(StrictArgs):
    claim: str = free_text(
        MAX_CLAIM,
        "One self-contained sentence stating the result, with its number and scope",
        min_length=10,
        accept=CLAIM_ACCEPT_MAX,
    )
    evidence_artifact_ids: list[ArtifactId] = Field(
        min_length=1,
        max_length=ACCEPT_LIST_MAX,
        description=f"Artifact ids from this run that show the result (at most {MAX_EVIDENCE}).",
        json_schema_extra={"maxItems": MAX_EVIDENCE},
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="How sure you are; high only for checked, uncapped evidence."
    )
    caveat: str | None = free_text(MAX_CAVEAT, "Main limitation of the claim, if any", default=None)
    memory_ids: list[MemoryId] = Field(
        default_factory=list,
        max_length=ACCEPT_LIST_MAX,
        description="ids of the memories in your brief that the claim rests on (empty if none; "
        f"at most {MAX_MEMORY_IDS}).",
        json_schema_extra={"maxItems": MAX_MEMORY_IDS},
    )
    memory_suggestions: list[SuggestionArg] = Field(
        default_factory=list,
        max_length=ACCEPT_LIST_MAX,
        description="Optional structured notes worth remembering (own words, never pasted data; "
        f"at most {MAX_SUGGESTIONS}).",
        json_schema_extra={"maxItems": MAX_SUGGESTIONS},
    )


class RecordFindingResult(BaseModel):
    finding_id: str
    claim: str = ""  # echoed so the investigator loop can build its FindingRef from the result
    recorded: bool  # False: this call had already been recorded (replay)
    findings_in_run: int
    warnings: list[str] = Field(default_factory=list)


class CiteEvidenceArgs(StrictArgs):
    artifact_ids: list[ArtifactId] = Field(
        min_length=1,
        max_length=ACCEPT_LIST_MAX,
        description=f"Artifact ids you want to cite (at most {MAX_EVIDENCE}).",
        json_schema_extra={"maxItems": MAX_EVIDENCE},
    )
    finding_ids: list[str] = Field(
        default_factory=list,
        max_length=ACCEPT_LIST_MAX,
        description="Optional finding ids (from record_finding) you want to cite "
        f"(at most {MAX_EVIDENCE}).",
        json_schema_extra={"maxItems": MAX_EVIDENCE},
    )


class EvidenceItem(BaseModel):
    id: str
    valid: bool
    reason: str | None = None
    row_count: int | None = None
    truncated: bool | None = None
    produced_by: str | None = None
    sha256: str | None = None  # first 12 hex chars of the data digest


class CiteEvidenceResult(BaseModel):
    all_valid: bool
    artifacts: list[EvidenceItem]
    findings: list[EvidenceItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def register_reporting_tools(
    registry: ToolRegistry,
    access: ArtifactAccess,
    ledger: FindingsLedger,
    *,
    brief_memory_ids: Collection[str] = (),
) -> None:
    def record_finding(args: RecordFindingArgs, ctx: ToolCallContext) -> RecordFindingResult:
        warnings: list[str] = []
        evidence = fit_list(
            args.evidence_artifact_ids, MAX_EVIDENCE, "evidence_artifact_ids", warnings
        )
        capped = [
            aid
            for aid in evidence
            if access.provenance(ctx.run_id, aid).truncated  # raises not_found, repairable
        ]
        claim = fit_text(args.claim, MAX_CLAIM, "claim", warnings)
        caveat = (
            fit_text(args.caveat, MAX_CAVEAT, "caveat", warnings)
            if args.caveat and args.caveat.strip()
            else None
        )
        if capped:
            warnings.append(
                f"{len(capped)} evidence artifact(s) are capped subsets of their query result"
            )
            if args.confidence == "high":
                raise ToolHandlerError(
                    "invalid_arguments",
                    "confidence 'high' is not allowed when evidence is a capped subset: use "
                    "medium or low, or re-run without LIMIT (aggregate in SQL so it fits the cap).",
                    repairable=True,
                    hint="Retry with confidence 'medium' and state the cap in `caveat`.",
                )
        memory_ids, suggestions, mem_warnings = resolve_finding_memory(
            args.memory_ids, [x.to_suggestion() for x in args.memory_suggestions], brief_memory_ids
        )
        warnings.extend(mem_warnings)
        fid = finding_id(ctx.run_id, ctx.call_id)
        added = ledger.add(
            Finding(
                id=fid,
                run_id=ctx.run_id,
                claim=claim,
                evidence_artifact_ids=evidence,
                caveat=caveat,
                confidence=args.confidence,
                memory_ids=memory_ids,
                memory_suggestions=suggestions,
                agent=ctx.agent,
                phase=ctx.phase.value,
            )
        )
        return RecordFindingResult(
            finding_id=fid,
            claim=claim,
            recorded=added,
            findings_in_run=len(ledger.list(ctx.run_id)),
            warnings=warnings,
        )

    def cite_evidence(args: CiteEvidenceArgs, ctx: ToolCallContext) -> CiteEvidenceResult:
        notes: list[str] = []
        artifact_ids = fit_list(args.artifact_ids, MAX_EVIDENCE, "artifact_ids", notes)
        finding_ids = fit_list(args.finding_ids, MAX_EVIDENCE, "finding_ids", notes)
        arts: list[EvidenceItem] = []
        for aid in artifact_ids:
            try:
                prov = access.provenance(ctx.run_id, aid)
            except ToolHandlerError:
                arts.append(EvidenceItem(id=aid, valid=False, reason="not an artifact of this run"))
                continue
            derived = prov.connector_kind == "derived"
            arts.append(
                EvidenceItem(
                    id=aid,
                    valid=True,
                    row_count=prov.row_count,
                    truncated=prov.truncated,
                    produced_by=prov.normalized_sql.split(" ", 1)[0] if derived else "sql",
                    sha256=(prov.parquet_sha256 or "")[:12],
                )
            )
        found: list[EvidenceItem] = []
        for fid in finding_ids:
            ok = ledger.get(ctx.run_id, fid) is not None
            found.append(
                EvidenceItem(id=fid, valid=ok, reason=None if ok else "no such finding in this run")
            )
        return CiteEvidenceResult(
            all_valid=all(i.valid for i in [*arts, *found]),
            artifacts=arts,
            findings=found,
            notes=notes,
        )

    registry.register(
        ToolSpec(
            name="record_finding",
            description="Write one finding (claim, evidence artifacts, confidence, caveat) to the "
            "run's ledger. Use when: a result is established and backed by artifacts; one claim "
            "per call. Not for: scratch notes or unverified guesses. Example: "
            '{"claim": "Delivered orders in 2017 total 7.1M BRL.", "evidence_artifact_ids": '
            '["art-a"], "confidence": "medium", "caveat": "freight excluded"}.',
            args_model=RecordFindingArgs,
            result_model=RecordFindingResult,
            handler=record_finding,
            side_effect=SideEffect.STATE_WRITE,
            phases=frozenset({Phase.EXECUTE}),
            agents=frozenset({Agent.INVESTIGATOR}),
            cost=CostClass.FREE,
            idempotent=True,
            toolbox=TOOLBOX,
        )
    )
    registry.register(
        ToolSpec(
            name="cite_evidence",
            description="Check that artifact ids (and finding ids) exist in this run and get "
            "their size, cap flag and digest for citing. Use when: before writing or checking a "
            "report figure. Not for: reading data (preview_artifact). Example: "
            '{"artifact_ids": ["art-a", "art-b"]}.',
            args_model=CiteEvidenceArgs,
            result_model=CiteEvidenceResult,
            handler=cite_evidence,
            side_effect=SideEffect.READ_ONLY,
            phases=frozenset({Phase.EXECUTE, Phase.VERIFY, Phase.REPORT}),
            agents=frozenset({Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER}),
            cost=CostClass.FREE,
            toolbox=TOOLBOX,
        )
    )
