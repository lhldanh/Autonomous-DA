"""The confidence label, computed from verified facts (docs/synthesis.md, "Confidence").

The model's value can only lower the ceiling computed here, never raise it, so the same findings
give the same label whatever the model happens to write.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from dataworker.synthesis.models import Confidence, SynthesisInput, lowest

# A caveat that says the figures are a sample, capped, truncated or not established.
CAVEAT_PATTERN = re.compile(
    r"sampl|\bcap(?:ped)?\b|row cap|truncat|inconclusive|not independently|subset|top[- ]?\d+ only",
    re.IGNORECASE,
)
CAVEAT_SHARE_MAX = 0.5  # more than this share of findings carrying such a caveat -> medium
UNCONFIRMED_SHARE_MAX = 0.5  # more than this share not confirmed by the verifier -> medium
WEAK_SHARE_MAX = 0.5  # more than this share refuted/inconclusive (findings or hypotheses)


@dataclass(frozen=True)
class Ceiling:
    level: Confidence
    inputs: dict[str, object] = field(default_factory=dict)
    rules: tuple[str, ...] = ()  # the rules that lowered it, in table order


def _share(n: int, total: int) -> float:
    return n / total if total else 0.0


def confidence_ceiling(inp: SynthesisInput) -> Ceiling:
    """Start at `high`; every rule that applies lowers the ceiling to its level."""
    findings = inp.findings
    total = len(findings)
    supported = [f for f in findings if f.status == "supported"]
    weak = total - len(supported)
    caveated = sum(bool(f.caveat and CAVEAT_PATTERN.search(f.caveat)) for f in findings)
    truncated = sum(f.truncated for f in findings)
    verifier_ran = any(f.verifier is not None for f in findings)
    confirmed = sum(f.verifier == "confirmed" for f in findings)
    inconclusive = sum(f.verifier == "inconclusive" for f in findings)
    unverified = sum(f.verifier is None for f in findings) if verifier_ran else 0
    hyps = inp.hypotheses
    hyp_weak = sum(h.status != "supported" for h in hyps)
    refuted_hyps = sum(h.status == "refuted" for h in hyps)

    inputs: dict[str, object] = {
        "findings": total,
        "supported": len(supported),
        "caveated": caveated,
        "truncated": truncated,
        "verifier_ran": verifier_ran,
        "verifier_confirmed": confirmed,
        "verifier_inconclusive": inconclusive,
        "verifier_unverified": unverified,
        "hypotheses": len(hyps),
        "hypotheses_refuted": refuted_hyps,
        "partial": inp.partial,
    }
    hits: list[tuple[str, Confidence]] = []
    if inp.partial:
        hits.append(("partial_run", "low"))
    if not supported:
        hits.append(("no_supported_finding", "low"))
    if len(supported) == 1:
        hits.append(("single_supported_finding", "medium"))
    if weak * 2 > total:
        hits.append(("weak_findings_majority", "medium"))
    if _share(caveated, total) > CAVEAT_SHARE_MAX:
        hits.append(("caveated_majority", "medium"))
    if truncated:
        hits.append(("truncated_evidence", "medium"))
    if verifier_ran and confirmed == 0:
        hits.append(("no_finding_confirmed", "medium"))
    elif verifier_ran and _share(inconclusive + unverified, total) > UNCONFIRMED_SHARE_MAX:
        hits.append(("unconfirmed_majority", "medium"))
    if hyps and _share(hyp_weak, len(hyps)) > WEAK_SHARE_MAX:
        hits.append(("hypotheses_not_supported", "medium"))
    levels: list[Confidence] = ["high", *(lv for _, lv in hits)]
    level = lowest(*levels)
    return Ceiling(level, inputs, tuple(name for name, _ in hits))


def final_confidence(model: Confidence | None, ceiling: Ceiling) -> Confidence:
    """The model's label may only lower the ceiling."""
    return ceiling.level if model is None else lowest(model, ceiling.level)
