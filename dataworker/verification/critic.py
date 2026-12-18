"""L2: an LLM critic with an isolated context.

Isolation is structural: `CriticInput` has exactly six string fields (question, step scope,
claim, SQL, artifact preview, artifact stats), forbids extras, and is the only thing
`LlmCritic.review` accepts, so planner reasoning, the ledger, other findings or chat history
cannot reach the prompt.

The critic can only make a finding worse: `combine` takes the worse of the L1 and critic
severities, so an L1 FAIL stays a FAIL whatever the model says.
"""

from __future__ import annotations

import enum
import json
import re
from collections.abc import Sequence
from typing import Any, Literal

import polars as pl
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
MAX_SCOPE = 600
MAX_CLAIM = 300
MAX_SQL = 4_000
MAX_PREVIEW = 3_000
MAX_STATS = 3_000


class CriticInput(BaseModel):
    """Everything the critic is allowed to see. Adding a field here widens its context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    # What the step this finding came from was meant to answer (its hypothesis and description,
    # from the plan). The claim is judged against this, not against the whole question.
    scope: str = Field(default="", max_length=MAX_SCOPE)
    claim: str = Field(min_length=1, max_length=MAX_CLAIM)
    sql: str = Field(max_length=MAX_SQL)
    artifact_preview: str = Field(max_length=MAX_PREVIEW)
    # Deterministic aggregates over the FULL artifact (the preview shows only a few rows), computed
    # by the pipeline, never by the model.
    artifact_stats: str = Field(default="", max_length=MAX_STATS)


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
        lines.append("columns: " + ", ".join(f"{_name(c)}:{df.schema[c]}" for c in cols))
        lines += [" | ".join(_cell(v) for v in row) for row in head.iter_rows()]
        if df.height > max_rows:
            lines.append(f"... {df.height - max_rows} more rows")
        parts.append("\n".join(lines))
    text = "\n\n".join(parts)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def build_artifact_stats(
    artifacts: Sequence[EvidenceArtifact], *, max_cols: int = 16, max_chars: int = MAX_STATS
) -> str:
    """Compact exact aggregates over each whole artifact: row count, per column null count and
    distinct count, and for numeric columns min / max / mean / sum and the count of values > 0."""
    parts: list[str] = []
    for art in artifacts:
        df = art.table
        flag = " (artifact itself capped at the row limit: counts are lower bounds)"
        head = f"[{art.artifact_id}] rows={df.height}" + (flag if art.truncated else "")
        lines = [head]
        for col in df.columns[:max_cols]:
            s = df[col]
            bits = [f"nulls={s.null_count()}", f"distinct={s.n_unique()}"]
            if s.dtype.is_numeric() and s.len() > s.null_count():
                f = s.cast(pl.Float64, strict=False)
                bits += [
                    f"min={_num(f.min())}",
                    f"max={_num(f.max())}",
                    f"mean={_num(f.mean())}",
                    f"sum={_num(f.sum())}",
                    f"rows>0={int((f > 0).sum())}",
                ]
            lines.append(f"  {_name(col)}: " + ", ".join(bits))
        if df.width > max_cols:
            lines.append(f"  ... {df.width - max_cols} more columns")
        parts.append("\n".join(lines))
    text = "\n".join(parts)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _num(v: Any) -> str:
    return "NULL" if v is None else f"{float(v):.6g}"


def _name(c: object) -> str:
    """A column name as one short line: names can come from data (a pivot), so no newline."""
    t = " ".join(str(c).split())
    return t if len(t) <= 60 else t[:57] + "..."


def _cell(v: Any) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= 40 else s[:37] + "..."


def build_critic_input(
    question: str, claim: str, artifacts: Sequence[EvidenceArtifact], scope: str | None = None
) -> CriticInput:
    sql = "\n\n".join(a.sql for a in artifacts if a.sql)
    return CriticInput(
        question=question[:MAX_QUESTION] or "(none)",
        scope=(scope or "")[:MAX_SCOPE],
        claim=claim[:MAX_CLAIM],
        sql=sql[:MAX_SQL],
        artifact_preview=build_preview(artifacts),
        artifact_stats=build_artifact_stats(artifacts),
    )


class CriticVerdictKind(enum.StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNCERTAIN = "uncertain"


class CriticVerdict(BaseModel):
    """What the model may say. Strict: unknown keys or values are errors, not ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["supported", "unsupported", "contradicted", "uncertain"]
    reasons: list[str] = Field(min_length=1, max_length=5)
    # Causality, scope the claim does not cover, sample limits: noted on the finding, never a
    # reason to reject it.
    caveats: list[str] = Field(default_factory=list, max_length=5)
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
    # Set when the deterministic guard changed the model's verdict or reasons (`apply_guard`).
    guard: str | None = None
    prompt_version: str = CRITIC_PROMPT_VERSION


# -- deterministic guard -----------------------------------------------------------------------
# A rejecting verdict (`unsupported`, `contradicted`) stands only on a reason about the claim's own
# content: a number that does not match, SQL that does not compute the stated metric, a wrong
# population or period. A reason that only says the finding leaves something out (scope), is not
# causal, or even confirms the claim is not such a reason. If none is left, the verdict becomes
# `supported` and the scope / causality reasons become caveats. A reason the guard cannot place
# counts as a defect: the check is never weakened by what it does not understand.
_SCOPE_REASON = re.compile(
    r"caus(?:al|ation|ality)|confound|correlat|associat|observational|spurious|"
    r"generali[sz]|externally valid|representative|sample size|"
    r"(?:does not|doesn't|did not|not)\s+(?:group|break|split|segment|slice|stratif|answer|"
    r"address|cover|show|establish|prove|control|account|adjust)|"
    r"\bby\s+(?:product\s+)?categor|per[- ]categor|\bacross categor|"
    r"other steps?|whole (?:question|objective)|overall (?:question|objective)|"
    r"out of scope|beyond (?:the )?scope|\bscope\b|alternative explanation",
    re.IGNORECASE,
)
_CLAIM_DEFECT = re.compile(
    r"mismatch|(?:does not|doesn't|do not|don't|not)\s+(?:match|appear)|"
    r"not (?:found|present|shown|in) (?:in )?(?:the )?(?:preview|result|artifact|evidence|output)|"
    r"absent from|missing from|wrong|incorrect|miscalculat|contradict|duplicat|double[- ]?count|"
    r"fan[- ]?out|inflat|\bjoin|\bfilter|\bwhere\b|population|time (?:window|range)|period|"
    r"(?:preview|result|data) (?:shows?|says?|gives?|reports?|has)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\bnot\b|n't|\bno\b|\bnever\b|\bdiffers?\b|\bbut\b|however|instead|cannot|fails?\b|missing",
    re.IGNORECASE,
)
_POSITIVE = re.compile(
    r"\bmatch(?:es|ed)?\b|\bcorrect\b|consistent|\bagrees?\b|accurate|\bsupports?\b|\bconfirms?\b",
    re.IGNORECASE,
)


# "the preview shows only 8 of 74 categories, so it cannot verify ...": a limit of what the critic
# was shown, not a mismatch in the claim. The full-artifact stats answer it; unless the reason also
# names a concrete mismatch, it is a caveat.
_PREVIEW_LIMIT = re.compile(
    r"(?:preview|sample|excerpt|first \d+ rows)[^.]{0,60}\bonly\b|\bonly\s+\d+\s+of\s+\d+|"
    r"\bomits?\b[^.]{0,40}\b(?:rows?|categories|states|customers|sellers|products)\b|"
    r"(?:cannot|can't|can not|unable to|not possible to)\s+(?:be\s+)?"
    r"(?:verif|confirm|check|determin)[^.]{0,80}(?:preview|shown|visible|rows? (?:shown|provided))|"
    r"(?:preview|rows shown)[^.]{0,60}(?:truncat|incomplete|limited|too small)",
    re.IGNORECASE,
)
_CONCRETE_MISMATCH = re.compile(
    r"mismatch|(?:does not|doesn't|do not|don't)\s+match|contradict|wrong|incorrect|miscalculat|"
    r"duplicat|double[- ]?count|fan[- ]?out|inflat",
    re.IGNORECASE,
)


# "does not show the claimed 15% (it is 12%)": a scope verb around a concrete number that differs
# is a mismatch in the claim, not a limit of its scope.
_NUMERIC_CONTRAST = re.compile(
    r"\d[\d,.]*\s?%?[^.;]{0,40}?\b(?:but|vs\.?|versus|instead|whereas|actually)\b[^.;]{0,40}?\d|"
    r"\b(?:it is|it was|is actually|was actually|actually)\s+[$\u20ac\u00a3]?\d|"
    r"\(\s*(?:it|actual)[^)]*\d",
    re.IGNORECASE,
)


# "the SQL does not compute a Welch ANOVA or its p-value", "performs no pairwise tests": the critic
# sees only the SQL result, but a test statistic in a claim (p-value, F, adjusted p, "significant")
# is computed by a stats tool from the group summaries that result holds. That the SQL itself runs
# no test is how every such claim looks, not a defect; the verifier agent re-derives the test.
_STAT_TERM = re.compile(
    r"p[-_ ]?values?|\bp[-_ ]?adj\w*|\bp\s*[=<\u2264]|anova|welch|\bt[-\s]?tests?\b|chi[-\s]?squar|"
    r"mann[-\s]?whitney|holm|bonferroni|signific|hypothesis test|statistical(?:ly)? test|"
    r"pairwise (?:test|comparison)s?|confidence interval|effect size",
    re.IGNORECASE,
)
_STAT_GAP = re.compile(
    r"\bnot\b|n't|\bno\b|\bnever\b|\bonly\b|\bwithout\b|\blacks?\b|absent|missing|cannot|"
    r"unsupported",
    re.IGNORECASE,
)


# "the reported counts and means match the result, but they imply an ANOVA F of ~85, not 137.4":
# the critic re-derives a test statistic from the summaries with its own variant of the test
# (classical vs Welch, pooled vs not), so a gap there is a caveat on the test output while every
# descriptive number is confirmed. A gap in a descriptive number stays a defect.
_DESCRIPTIVE_MATCH = re.compile(
    r"\b(?:counts?|means?|averages?|totals?|SDs?|std|values?|figures?|numbers?)\b"
    r"[^.;]{0,60}?\b(?:match(?:es)?|reproduc\w*|agree\w*|consistent)\b",
    re.IGNORECASE,
)
_GAP_WORD = re.compile(
    r"\bnot\b|n't|mismatch|differs?\b|inconsisten|\bimply\b|\bimplies\b|\bgives?\b", re.IGNORECASE
)


def _test_variant_gap_only(reason: str) -> bool:
    """The reason confirms the descriptive numbers and every gap it names is about a test
    statistic (ANOVA, F, p-value)."""
    m = _DESCRIPTIVE_MATCH.search(reason)
    if m is None or _NEGATION_BEFORE.search(reason[: m.end()]):
        return False
    rest = reason[m.end() :]
    gaps = [f for f in re.split(r"[;.]", rest) if _GAP_WORD.search(f)]
    return bool(gaps) and all(_STAT_TERM.search(f) or re.search(r"\bF\b", f) for f in gaps)


_NEGATION_BEFORE = re.compile(r"(?:\bnot\b|\bno\b|n't)\s+(?:\w+\s+){0,3}\w*$", re.IGNORECASE)


def reason_kind(reason: str) -> Literal["defect", "scope", "stat", "positive", "other"]:
    """How a rejecting reason bears on the claim: `defect` (a concrete mismatch), `scope` (what
    the claim leaves out, or causality), `stat` (the SQL result runs no statistical test, so the
    claimed test output is not in it), `positive` (it confirms the claim) or `other`."""
    if _STAT_TERM.search(reason) and _test_variant_gap_only(reason):
        return "stat"
    if (
        _STAT_TERM.search(reason)
        and _STAT_GAP.search(reason)
        and not _CONCRETE_MISMATCH.search(reason)
        and not _NUMERIC_CONTRAST.search(reason)
        and not re.search(r"(?:does not|doesn't|do not|don't|not)\s+(?:match|appear)", reason)
    ):
        return "stat"
    if _PREVIEW_LIMIT.search(reason) and not _CONCRETE_MISMATCH.search(reason):
        return "scope"
    if _CLAIM_DEFECT.search(reason):
        return "defect"
    if _SCOPE_REASON.search(reason):
        return "defect" if _NUMERIC_CONTRAST.search(reason) else "scope"
    if _POSITIVE.search(reason) and not _NEGATION.search(reason):
        return "positive"
    return "other"


def apply_guard(verdict: CriticVerdict) -> tuple[CriticVerdict, str | None]:
    """Never reject for what the claim does not say (see above). Returns the verdict and what the
    guard did (None: nothing)."""
    if verdict.kind not in (CriticVerdictKind.UNSUPPORTED, CriticVerdictKind.CONTRADICTED):
        return verdict, None
    kinds = [(r, reason_kind(r)) for r in verdict.reasons]
    scope = [r for r, k in kinds if k in ("scope", "stat")]
    stat = any(k == "stat" for _, k in kinds)
    standing = [r for r, k in kinds if k in ("defect", "other")]
    if not scope and not any(k == "positive" for _, k in kinds):
        return verdict, None
    caveats = [*verdict.caveats, *scope][:5]
    if standing:
        return (
            verdict.model_copy(update={"reasons": standing, "caveats": caveats}),
            "stat_test_reasons_to_caveats" if stat else "scope_reasons_to_caveats",
        )
    return (
        CriticVerdict(
            verdict="supported",
            reasons=["no defect in the claim's own numbers, SQL or population was found"],
            caveats=caveats,
            alternative_explanations=verdict.alternative_explanations,
        ),
        "stat_test_only_rejection_downgraded" if stat else "scope_only_rejection_downgraded",
    )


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
        claim_text=render_claim(inp.question, inp.claim, inp.scope),
        evidence_text=render_evidence(inp.sql, inp.artifact_preview, inp.artifact_stats),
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
            verdict, guard = apply_guard(verdict)
            return CriticResult(verdict=verdict, tokens_used=tokens, guard=guard)
        repair = build_repair_messages(messages, reply, errors)
        response2 = self.model.invoke(repair)
        tokens += _tokens(response2, repair)
        verdict2, errors2 = _parse(_text(response2))
        if verdict2 is not None:
            verdict2, guard2 = apply_guard(verdict2)
            return CriticResult(verdict=verdict2, attempts=2, tokens_used=tokens, guard=guard2)
        fallback = CriticVerdict(
            verdict="uncertain",
            reasons=[f"critic reply invalid after one repair: {'; '.join(errors2)[:200]}"],
        )
        return CriticResult(verdict=fallback, valid=False, attempts=2, tokens_used=tokens)


_SEVERITY = {
    CriticVerdictKind.SUPPORTED: Severity.INFO,
    CriticVerdictKind.UNCERTAIN: Severity.WARN,
    CriticVerdictKind.UNSUPPORTED: Severity.FAIL,
    CriticVerdictKind.CONTRADICTED: Severity.FAIL,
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
        return self.critic is not None and self.critic.verdict.kind in (
            CriticVerdictKind.UNSUPPORTED,
            CriticVerdictKind.CONTRADICTED,
        )


def combine(l1: VerificationReport, critic: CriticResult | None = None) -> FindingVerification:
    return FindingVerification(finding_id=l1.finding_id, l1=l1, critic=critic)
