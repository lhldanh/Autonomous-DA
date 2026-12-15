"""Three-level verification: L1 deterministic checks, L2 isolated LLM critic, L3 report audit."""

from dataworker.verification.checks import DEFAULT_CHECKS
from dataworker.verification.consistency import ALL_CHECKS, NEW_CHECKS
from dataworker.verification.critic import (
    CriticInput,
    CriticResult,
    CriticVerdict,
    CriticVerdictKind,
    FindingVerification,
    LlmCritic,
    build_critic_input,
    build_preview,
    combine,
)
from dataworker.verification.deterministic import verify_deterministic
from dataworker.verification.models import (
    CheckConfig,
    CheckResult,
    EvidenceArtifact,
    Severity,
    VerificationReport,
    load_artifacts,
)
from dataworker.verification.node import decide_verdict, make_verify_node
from dataworker.verification.prompts import CRITIC_PROMPT_VERSION
from dataworker.verification.report_audit import (
    ClaimMapping,
    ClaimStatus,
    FindingEvidence,
    ReportAudit,
    ReportClaim,
    audit_report,
    map_claims,
    split_claims,
)

__all__ = [
    "ALL_CHECKS",
    "CRITIC_PROMPT_VERSION",
    "DEFAULT_CHECKS",
    "NEW_CHECKS",
    "CheckConfig",
    "CheckResult",
    "ClaimMapping",
    "ClaimStatus",
    "CriticInput",
    "CriticResult",
    "CriticVerdict",
    "CriticVerdictKind",
    "EvidenceArtifact",
    "FindingEvidence",
    "FindingVerification",
    "LlmCritic",
    "ReportAudit",
    "ReportClaim",
    "Severity",
    "VerificationReport",
    "audit_report",
    "build_critic_input",
    "build_preview",
    "combine",
    "decide_verdict",
    "load_artifacts",
    "make_verify_node",
    "map_claims",
    "split_claims",
    "verify_deterministic",
]
