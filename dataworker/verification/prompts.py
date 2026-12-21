"""Critic prompt (versioned). Short on purpose: it sees the claim, its step scope and evidence."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

CRITIC_PROMPT_VERSION = "critic-v3"

SYSTEM = """You are a skeptical data-analysis reviewer. You get the overall question, the SCOPE of \
the one step this finding came from (when given), a claim, the SQL that produced the evidence, \
a preview of the result (only its first rows) and ARTIFACT STATS: exact aggregates the pipeline \
computed over the WHOLE result (row count; per column nulls, distinct values, and for numbers \
min, max, mean, sum and how many rows are > 0).
Decide ONE thing: is the claim AS WRITTEN supported by the cited evidence? Check only the claim's \
own content: do the numbers in the claim match the preview (or follow from it by simple \
arithmetic on its cells)? does the SQL compute what the claim says (metric, filters, period, \
population)? could a join repeat rows and inflate the figures?
A claim about a whole-table count, total, mean or range (rows, categories, how many are > 0, \
the max) must be checked against ARTIFACT STATS, not the preview: the preview hides most rows, so \
"the preview shows only N of M rows" is never a reason to reject. Reject on a count only when the \
stats contradict it. If the only gap is that rows or columns are not visible to you, answer \
"uncertain" (or "supported" when the stats settle it), not "unsupported".
Judge the claim against its own scope, not against the whole question: a finding is not wrong \
for leaving out what it does not claim or what other steps cover (for example a breakdown by \
category in a step about the overall effect).
These are CAVEATS, never reasons to reject: causal wording ("association, not causation", \
confounders), scope the claim does not cover, limits of the sample, alternative explanations. \
Put them in "caveats".
Reply with ONE JSON object and nothing else:
{"verdict": "supported" | "unsupported" | "contradicted" | "uncertain", "reasons": ["..."], \
"caveats": ["..."], "alternative_explanations": ["..."]}
"supported": the claim's numbers and SQL check out. "unsupported": the evidence cannot back \
what the claim states (a number absent from the result, SQL that does not compute the stated \
metric or population). "contradicted": the evidence shows the opposite of the claim. Use \
"uncertain" when it might hold but you cannot tell from the preview. Every reason for \
"unsupported" or "contradicted" must name the concrete mismatch (the number, the SQL clause or \
the population). 1-5 short reasons. Never invent data."""

REPAIR = """Your reply was not valid. Errors:
{errors}
Reply again with ONLY the JSON object described above."""


def render_claim(question: str, claim: str, scope: str = "") -> str:
    if scope:
        return f"QUESTION:\n{question}\n\nSTEP SCOPE:\n{scope}\n\nCLAIM:\n{claim}"
    return f"QUESTION:\n{question}\n\nCLAIM:\n{claim}"


def render_evidence(sql: str, artifact_preview: str, artifact_stats: str = "") -> str:
    text = f"SQL:\n{sql}\n\nRESULT PREVIEW:\n{artifact_preview}"
    return f"{text}\n\nARTIFACT STATS (whole result):\n{artifact_stats}" if artifact_stats else text


def render_input(
    question: str,
    claim: str,
    sql: str,
    artifact_preview: str,
    scope: str = "",
    artifact_stats: str = "",
) -> str:
    evidence = render_evidence(sql, artifact_preview, artifact_stats)
    return f"{render_claim(question, claim, scope)}\n\n{evidence}"


def build_messages(user_text: str) -> list[BaseMessage]:
    return [SystemMessage(content=SYSTEM), HumanMessage(content=user_text)]


def build_repair_messages(
    base: list[BaseMessage], reply: str, errors: list[str]
) -> list[BaseMessage]:
    from langchain_core.messages import AIMessage

    return [
        *base,
        AIMessage(content=reply),
        HumanMessage(content=REPAIR.format(errors="\n".join(f"- {e}" for e in errors))),
    ]
