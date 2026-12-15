"""`record_finding`: the investigator's write path into the findings ledger.

It lives here, not in `dataworker/tools`, because it needs the ledger and the artifact store and
`tools` must not depend on the investigator. It is an ordinary registered tool, so the gateway
validates it, budgets it and logs it like any other.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from dataworker.execution import ArtifactStore
from dataworker.investigator.ledger import (
    MAX_CAVEAT,
    MAX_EVIDENCE,
    ArtifactId,
    Confidence,
    Finding,
    FindingsLedger,
    finding_id,
)
from dataworker.orchestrator.state import MAX_CLAIM
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, Phase, SideEffect, ToolCallContext, ToolSpec

RECORD_FINDING = "record_finding"
TOOLBOX = "findings"


class RecordFindingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        min_length=5,
        max_length=MAX_CLAIM,
        description=f"One self-contained sentence stating the finding (max {MAX_CLAIM} chars).",
    )
    evidence_artifact_ids: list[ArtifactId] = Field(
        min_length=1,
        max_length=MAX_EVIDENCE,
        description="artifact_id values returned by your own queries that support the claim.",
    )
    caveat: str | None = Field(
        default=None,
        max_length=MAX_CAVEAT,
        description="What limits the claim: sampling, truncation, assumptions, missing data.",
    )
    confidence: Confidence = Field(description="low, medium or high.")


class RecordFindingResult(BaseModel):
    finding_id: str
    claim: str
    evidence_artifact_ids: list[str]
    recorded: bool  # False when the same call was replayed and the finding already existed


def _artifact_problem(store: ArtifactStore, run_id: str, artifact_id: str) -> str | None:
    try:
        prov = store.read_provenance(artifact_id)
    except (OSError, ValueError):  # missing file, malformed id or unreadable metadata
        return f"artifact '{artifact_id}' does not exist"
    if not prov.query_id.startswith(f"{run_id}-"):
        return f"artifact '{artifact_id}' belongs to another run"
    return None


def register_finding_tools(
    registry: ToolRegistry, ledger: FindingsLedger, artifacts: ArtifactStore
) -> None:
    def record_finding(args: RecordFindingArgs, ctx: ToolCallContext) -> RecordFindingResult:
        problems = [
            p
            for a in dict.fromkeys(args.evidence_artifact_ids)
            if (p := _artifact_problem(artifacts, ctx.run_id, a))
        ]
        if problems:
            raise ToolHandlerError(
                "unknown_evidence",
                f"Finding not recorded: {'; '.join(problems)}.",
                repairable=True,
                hint="Cite only artifact_id values returned by your own execute_sql or "
                "sample_table calls in this run. Run the query first, then record the finding.",
            )
        finding = Finding(
            id=finding_id(ctx.run_id, ctx.call_id),
            run_id=ctx.run_id,
            claim=args.claim,
            evidence_artifact_ids=list(dict.fromkeys(args.evidence_artifact_ids)),
            caveat=args.caveat,
            confidence=args.confidence,
            agent=ctx.agent,
            phase=ctx.phase.value,
        )
        added = ledger.add(finding)
        return RecordFindingResult(
            finding_id=finding.id,
            claim=finding.claim,
            evidence_artifact_ids=finding.evidence_artifact_ids,
            recorded=added,
        )

    registry.register(
        ToolSpec(
            name=RECORD_FINDING,
            description="Record one conclusion in the findings ledger, with the artifact ids "
            "that prove it, a caveat and your confidence. Only findings recorded here are kept; "
            "your final message is not.",
            args_model=RecordFindingArgs,
            result_model=RecordFindingResult,
            handler=record_finding,
            side_effect=SideEffect.STATE_WRITE,
            phases=frozenset({Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY}),
            agents=frozenset({Agent.INVESTIGATOR}),
            cost=CostClass.FREE,
            toolbox=TOOLBOX,
        )
    )
