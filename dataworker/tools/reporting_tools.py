"""Reporting toolbox: write findings to the ledger and validate evidence ids.

``record_finding`` is the only tool here that writes state (one ledger row, id derived from the
run and call id so a replay writes it once). Both tools accept only artifact ids that exist in
the calling run; nothing is resolved from paths.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from pydantic import BaseModel, Field

from dataworker.investigator.ledger import (
    MAX_CAVEAT,
    MAX_EVIDENCE,
    Finding,
    FindingsLedger,
    finding_id,
)
from dataworker.memory.suggestions import (
    MAX_MEMORY_IDS,
    MAX_SUGGESTIONS,
    MemoryId,
    MemorySuggestion,
    resolve_finding_memory,
)
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import MAX_CLAIM
from dataworker.tools.artifact_tools import ArtifactAccess
from dataworker.tools.common import ArtifactId, StrictArgs
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec

TOOLBOX = "reporting"


class RecordFindingArgs(StrictArgs):
    claim: str = Field(
        min_length=10,
        max_length=MAX_CLAIM,
        description="One self-contained sentence stating the result, with its number and scope.",
    )
    evidence_artifact_ids: list[ArtifactId] = Field(
        min_length=1,
        max_length=MAX_EVIDENCE,
        description="Artifact ids from this run that show the result.",
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="How sure you are; high only for checked, uncapped evidence."
    )
    caveat: str | None = Field(
        default=None, max_length=MAX_CAVEAT, description="Main limitation of the claim, if any."
    )
    memory_ids: list[MemoryId] = Field(
        default_factory=list,
        max_length=MAX_MEMORY_IDS,
        description="ids of the memories in your brief that the claim rests on (empty if none).",
    )
    memory_suggestions: list[MemorySuggestion] = Field(
        default_factory=list,
        max_length=MAX_SUGGESTIONS,
        description="Optional structured notes worth remembering (own words, never pasted data).",
    )


class RecordFindingResult(BaseModel):
    finding_id: str
    claim: str = ""  # echoed so the investigator loop can build its FindingRef from the result
    recorded: bool  # False: this call had already been recorded (replay)
    findings_in_run: int
    warnings: list[str] = Field(default_factory=list)


class CiteEvidenceArgs(StrictArgs):
    artifact_ids: list[ArtifactId] = Field(
        min_length=1, max_length=MAX_EVIDENCE, description="Artifact ids you want to cite."
    )
    finding_ids: list[str] = Field(
        default_factory=list,
        max_length=MAX_EVIDENCE,
        description="Optional finding ids (from record_finding) you want to cite.",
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


def register_reporting_tools(
    registry: ToolRegistry,
    access: ArtifactAccess,
    ledger: FindingsLedger,
    *,
    brief_memory_ids: Collection[str] = (),
) -> None:
    def record_finding(args: RecordFindingArgs, ctx: ToolCallContext) -> RecordFindingResult:
        if len(set(args.evidence_artifact_ids)) != len(args.evidence_artifact_ids):
            raise ToolHandlerError(
                "invalid_arguments",
                "evidence_artifact_ids contains duplicates.",
                repairable=True,
                hint="List each artifact id once.",
            )
        capped = [
            aid
            for aid in args.evidence_artifact_ids
            if access.provenance(ctx.run_id, aid).truncated  # raises not_found, repairable
        ]
        warnings = []
        if capped:
            warnings.append(
                f"{len(capped)} evidence artifact(s) are capped subsets of their query result"
            )
            if args.confidence == "high":
                raise ToolHandlerError(
                    "invalid_arguments",
                    "confidence 'high' is not allowed when evidence is a capped subset.",
                    repairable=True,
                    hint="Use 'medium' and state the cap in `caveat`, or re-run the query "
                    "so that it fits the cap (aggregate in SQL).",
                )
        memory_ids, suggestions, mem_warnings = resolve_finding_memory(
            args.memory_ids, args.memory_suggestions, brief_memory_ids
        )
        warnings.extend(mem_warnings)
        fid = finding_id(ctx.run_id, ctx.call_id)
        added = ledger.add(
            Finding(
                id=fid,
                run_id=ctx.run_id,
                claim=args.claim,
                evidence_artifact_ids=args.evidence_artifact_ids,
                caveat=args.caveat,
                confidence=args.confidence,
                memory_ids=memory_ids,
                memory_suggestions=suggestions,
                agent=ctx.agent,
                phase=ctx.phase.value,
            )
        )
        return RecordFindingResult(
            finding_id=fid,
            claim=args.claim,
            recorded=added,
            findings_in_run=len(ledger.list(ctx.run_id)),
            warnings=warnings,
        )

    def cite_evidence(args: CiteEvidenceArgs, ctx: ToolCallContext) -> CiteEvidenceResult:
        arts: list[EvidenceItem] = []
        for aid in dict.fromkeys(args.artifact_ids):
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
        for fid in dict.fromkeys(args.finding_ids):
            ok = ledger.get(ctx.run_id, fid) is not None
            found.append(
                EvidenceItem(id=fid, valid=ok, reason=None if ok else "no such finding in this run")
            )
        return CiteEvidenceResult(
            all_valid=all(i.valid for i in [*arts, *found]), artifacts=arts, findings=found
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
