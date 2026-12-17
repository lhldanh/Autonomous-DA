"""L2: an LLM critic with an isolated context.

Isolation is structural: `CriticInput` has exactly four string fields (question, claim, SQL,
artifact preview), forbids extras, and is the only thing `LlmCritic.review` accepts, so planner
reasoning, the ledger, other findings or chat history cannot reach the prompt.

The critic can only make a finding worse: `combine` takes the worse of the L1 and critic
severities, so an L1 FAIL stays a FAIL whatever the model says.
"""

from __future__ import annotations

import enum
import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.verification.context import OnContext, build_verification_prompt
from dataworker.verification.models import (
    EvidenceArtifact,
    Severity,
    VerificationReport,
    worst,
)
from dataworker.verification.prompts import (
    CRITIC_PROMPT_VERSION,
    SYSTEM,
    build_repair_messages,
    render_claim,
    render_evidence,
)

MAX_QUESTION = 2_000
MAX_CLAIM = 300
MAX_SQL = 4_000
MAX_PREVIEW = 3_000


class CriticInput(BaseModel):
    """Everything the critic is allowed to see. Adding a field here widens its context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    claim: str = Field(min_length=1, max_length=MAX_CLAIM)
    sql: str = Field(max_length=MAX_SQL)
    artifact_preview: str = Field(max_length=MAX_PREVIEW)


def build_preview(
    artifacts: Sequence[EvidenceArtifact],
    *,
    max_rows: int = 8,
    max_cols: int = 12,
    max_chars: int = MAX_PREVIEW,
) -> str:
    """Compact text: shape, truncation flag, column dtypes and the first rows."""
    parts: list[str] = []
    for art in artifacts:
        df = art.table
        cols = df.columns[:max_cols]
        head = df.select(cols).head(max_rows)
        flag = " TRUNCATED" if art.truncated else ""
        lines = [f"[{art.artifact_id}] {df.height} rows x {df.width} cols{flag}"]
        lines.append("columns: " + ", ".join(f"{c}:{df.schema[c]}" for c in cols))
        lines += [" | ".join(_cell(v) for v in row) for row in head.iter_rows()]
        if df.height > max_rows:
            lines.append(f"... {df.height - max_rows} more rows")
        parts.append("\n".join(lines))
    text = "\n\n".join(parts)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _cell(v: Any) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= 40 else s[:37] + "..."


def build_critic_input(
    question: str, claim: str, artifacts: Sequence[EvidenceArtifact]
) -> CriticInput:
    sql = "\n\n".join(a.sql for a in artifacts if a.sql)
    return CriticInput(
        question=question[:MAX_QUESTION] or "(none)",
        claim=claim[:MAX_CLAIM],
        sql=sql[:MAX_SQL],
        artifact_preview=build_preview(artifacts),
    )


class CriticVerdictKind(enum.StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"


class CriticVerdict(BaseModel):
    """What the model may say. Strict: unknown keys or values are errors, not ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["supported", "unsupported", "uncertain"]
    reasons: list[str] = Field(min_length=1, max_length=5)
    alternative_explanations: list[str] = Field(default_factory=list, max_length=3)

    @property
    def kind(self) -> CriticVerdictKind:
        return CriticVerdictKind(self.verdict)


class CriticResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: CriticVerdict
    valid: bool = True  # False: the model never produced a valid reply (verdict is "uncertain")
    attempts: int = 1
    tokens_used: int = 0
    prompt_version: str = CRITIC_PROMPT_VERSION


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_json(text: str) -> Any:
    for cand in [*(m.group(1) for m in _FENCE.finditer(text)), text]:
        start = cand.find("{")
        if start < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand[start:])
        except json.JSONDecodeError:
            continue
        return obj
    raise ValueError("no JSON object found in the reply")


def _text(message: BaseMessage) -> str:
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in c)


def _tokens(response: BaseMessage, prompt: Sequence[BaseMessage]) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    return (sum(len(_text(m)) for m in prompt) + len(_text(response))) // 4 + 1


def _parse(reply: str) -> tuple[CriticVerdict | None, list[str]]:
    try:
        data = _extract_json(reply)
    except ValueError as exc:
        return None, [str(exc)]
    try:
        return CriticVerdict.model_validate(data), []
    except ValidationError as exc:
        errs = [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors(include_url=False, include_input=False)
        ]
        return None, errs[:8]


def critic_messages(
    inp: CriticInput,
    *,
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
    on_context: OnContext | None = None,
) -> list[BaseMessage]:
    """The critic prompt, built through the isolated verifier context (claim + evidence only)."""
    return build_verification_prompt(
        system=SYSTEM,
        claim_text=render_claim(inp.question, inp.claim),
        evidence_text=render_evidence(inp.sql, inp.artifact_preview),
        budgets=budgets,
        counter=counter,
        on_context=on_context,
    )


class LlmCritic:
    def __init__(
        self,
        model: BaseChatModel,
        *,
        budgets: ContextBudgets = DEFAULT_BUDGETS,
        counter: TokenCounter = DEFAULT_COUNTER,
        on_context: OnContext | None = None,
    ) -> None:
        self.model = model
        self.budgets = budgets
        self.counter = counter
        self.on_context = on_context  # receives each built prompt context (`context_built`)

    def review(self, inp: CriticInput) -> CriticResult:
        """Strict parse with ONE repair turn. If that fails too the result is "uncertain"
        (`valid=False`): a broken critic never passes a finding and never fails one."""
        messages = critic_messages(
            inp,
            budgets=self.budgets,
            counter=self.counter,
            on_context=self.on_context,
        )
        response = self.model.invoke(messages)
        tokens = _tokens(response, messages)
        reply = _text(response)
        verdict, errors = _parse(reply)
        if verdict is not None:
            return CriticResult(verdict=verdict, tokens_used=tokens)
        repair = build_repair_messages(messages, reply, errors)
        response2 = self.model.invoke(repair)
        tokens += _tokens(response2, repair)
        verdict2, errors2 = _parse(_text(response2))
        if verdict2 is not None:
            return CriticResult(verdict=verdict2, attempts=2, tokens_used=tokens)
        fallback = CriticVerdict(
            verdict="uncertain",
            reasons=[f"critic reply invalid after one repair: {'; '.join(errors2)[:200]}"],
        )
        return CriticResult(verdict=fallback, valid=False, attempts=2, tokens_used=tokens)


_SEVERITY = {
    CriticVerdictKind.SUPPORTED: Severity.INFO,
    CriticVerdictKind.UNCERTAIN: Severity.WARN,
    CriticVerdictKind.UNSUPPORTED: Severity.FAIL,
}


class FindingVerification(BaseModel):
    """L1 + optional L2 for one finding. `severity` is the worse of the two, by construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    l1: VerificationReport
    critic: CriticResult | None = None

    @property
    def severity(self) -> Severity:
        crit = _SEVERITY[self.critic.verdict.kind] if self.critic else Severity.INFO
        return worst(self.l1.severity, crit)

    @property
    def refuted(self) -> bool:
        return self.critic is not None and self.critic.verdict.kind is CriticVerdictKind.UNSUPPORTED


def combine(l1: VerificationReport, critic: CriticResult | None = None) -> FindingVerification:
    return FindingVerification(finding_id=l1.finding_id, l1=l1, critic=critic)
