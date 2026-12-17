"""Critic prompt (versioned). Short on purpose: the critic sees four inputs and nothing else."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

CRITIC_PROMPT_VERSION = "critic-v1"

SYSTEM = """You are a skeptical data-analysis reviewer. You get a question, a claim, the SQL that \
produced the evidence, and a preview of the result. Decide whether the evidence supports the \
claim. Check: does the SQL answer the question asked (filters, period, metric definition)? \
could a join repeat rows? do the numbers in the claim match the preview? what else could \
explain the result?
Reply with ONE JSON object and nothing else:
{"verdict": "supported" | "unsupported" | "uncertain", "reasons": ["..."], \
"alternative_explanations": ["..."]}
Use "unsupported" only when the evidence contradicts or cannot back the claim; use "uncertain" \
when it might but you cannot tell from the preview. 1-5 short reasons. Never invent data."""

REPAIR = """Your reply was not valid. Errors:
{errors}
Reply again with ONLY the JSON object described above."""


def render_claim(question: str, claim: str) -> str:
    return f"QUESTION:\n{question}\n\nCLAIM:\n{claim}"


def render_evidence(sql: str, artifact_preview: str) -> str:
    return f"SQL:\n{sql}\n\nRESULT PREVIEW:\n{artifact_preview}"


def render_input(question: str, claim: str, sql: str, artifact_preview: str) -> str:
    return f"{render_claim(question, claim)}\n\n{render_evidence(sql, artifact_preview)}"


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
