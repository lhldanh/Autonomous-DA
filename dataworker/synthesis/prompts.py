"""The synthesizer prompt (versioned) and its rendering of findings, hypotheses and gaps."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from dataworker.context.sections import Item
from dataworker.synthesis.models import FindingFacts, HypothesisFacts, SynthesisInput

SYNTHESIS_PROMPT_VERSION = "synthesis-v2"

SYSTEM = """You write the ANSWER section of a data-analysis report. You get the question, the \
verified findings (id, claim, status, confidence, caveat and the key figures of their evidence), \
and the plan's hypotheses with their status. Answer the question in plain words using ONLY these.
Rules:
- Use only information in the findings. Never introduce a number, entity, period or cause that is \
not in them. Quote numbers exactly as the findings write them; do not compute new ones (the \
"trend" lines give changes, peaks and troughs already computed).
- The figures of a finding's evidence are marked "complete table" (every row is listed: you may \
describe the whole series, the busiest/highest period and changes between periods) or "PARTIAL" \
(a digest only: say what is missing and do not claim anything about rows not shown).
- Answer the question directly in 2-5 sentences. If the evidence is inconclusive, or only part of \
the question is answered, say so in the answer itself.
- An association is not a cause: never write "because", "due to", "drives" or "leads to" unless a \
finding itself states a causal result; say "is associated with" or "is higher for".
- Mention refuted hypotheses honestly (what was tested and did not hold). Do not present an \
inconclusive finding as a result.
- key_points: up to 5 short statements, each citing the ids of the findings it rests on \
("finding_ids"); cite only ids that are listed. A key point with no valid id is discarded.
- limits: what is NOT established (causality, coverage, data gaps, steps that failed or were not \
verified, caveats of the findings). Be specific; at least one entry.
- confidence: "high" only when several consistent, supported findings answer the whole question; \
"low" when the evidence is partial, inconclusive, a single finding or the run is incomplete.
Reply with ONE JSON object and nothing else:
{"answer": "...", "key_points": [{"text": "...", "finding_ids": ["..."]}], \
"limits": ["..."], "confidence": "low" | "medium" | "high"}"""

REPAIR = """Your reply was not valid. Errors:
{errors}
Reply again with ONLY the JSON object described above."""


def finding_item(f: FindingFacts, score: float = 0.0) -> Item:
    head = f"- [{f.id}] {f.claim} (status: {f.status}, confidence: {f.confidence})"
    full = head
    if f.caveat:
        full += f"\n  caveat: {f.caveat}"
    if f.figures:
        full += f"\n  figures: {f.figures}"
    variants = [full]
    if f.figures and f.caveat:
        variants.append(f"{head}\n  caveat: {f.caveat}")
    variants.append(head)
    variants.append(f"- [{f.id}] {f.claim}")
    return Item(tuple(dict.fromkeys(variants)), score=score, key=f.id)


def render_hypotheses(hypotheses: Sequence[HypothesisFacts], gaps: Sequence[str]) -> str:
    lines = [f"- {h.statement} -> {h.status}" for h in hypotheses]
    parts: list[str] = []
    if lines:
        parts.append("Hypotheses tested:\n" + "\n".join(lines))
    if gaps:
        parts.append(
            "Not established (steps without a verified result):\n"
            + "\n".join(f"- {g}" for g in gaps)
        )
    return "\n\n".join(parts)


def render_instruction(inp: SynthesisInput) -> str:
    text = (
        "Write the answer to the question as the JSON object described. "
        f"{len(inp.findings)} verified finding(s) are listed."
    )
    if inp.partial:
        why = f" because {inp.stop_reason}" if inp.stop_reason else ""
        text += (
            f"\nThis analysis is INCOMPLETE{why}: say in the answer that it is a partial answer "
            "and what is missing."
        )
    return text


def repair_messages(base: list[BaseMessage], reply: str, errors: list[str]) -> list[BaseMessage]:
    return [
        *base,
        AIMessage(content=reply),
        HumanMessage(content=REPAIR.format(errors="\n".join(f"- {e}" for e in errors))),
    ]
