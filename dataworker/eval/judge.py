"""Optional LLM judge for report quality. NOT part of execution accuracy.

The judge scores the free-text report against a fixed rubric. Its verdict is stored next to the
run and labelled as such; it never changes ``correct`` and never feeds pass/fail, pass@1 or the
paired comparison. ``calibrate`` measures how often it agrees with the execution-accuracy label,
which is the only evidence about whether its scores mean anything.

Isolation follows the L2 critic: ``JudgeInput`` has exactly three fields (question, final report,
evidence table), forbids extras and is the only thing ``LlmJudge.judge`` accepts, so the gold
answer, reference SQL, task metadata and other runs cannot reach the prompt.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dataworker.eval.stats import cohens_kappa

JUDGE_PROMPT_VERSION = "judge-v1"
JUDGE_LABEL = "llm_judge (report quality; not used for pass/fail)"
CRITERIA = (
    "answers_question",
    "numbers_match_evidence",
    "caveats_stated",
    "no_unsupported_claims",
)
MAX_QUESTION = 2_000
MAX_REPORT = 12_000
MAX_EVIDENCE = 6_000

SYSTEM = """You are a strict reviewer of data-analysis reports. You get a QUESTION, the final \
REPORT written for it and the EVIDENCE table the report was built from. Judge only the report \
against the evidence; you do not know the true answer and must not guess it.
Rubric, each criterion true or false:
- answers_question: the report directly answers the question that was asked.
- numbers_match_evidence: every figure the report states appears in, or follows arithmetically \
from, the evidence table.
- caveats_stated: assumptions, ambiguity in the question, data limits (truncation, empty or null \
results) are stated where they matter.
- no_unsupported_claims: no causal or other claim goes beyond what the evidence shows.
Reply with ONE JSON object and nothing else:
{"answers_question": true|false, "numbers_match_evidence": true|false, \
"caveats_stated": true|false, "no_unsupported_claims": true|false, "rationale": "<=3 sentences"}"""

REPAIR = """Your reply was not valid. Errors:
{errors}
Reply again with ONLY the JSON object described above."""


class JudgeInput(BaseModel):
    """Everything the judge is allowed to see. Adding a field here widens its context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    report: str = Field(min_length=1, max_length=MAX_REPORT)
    evidence: str = Field(max_length=MAX_EVIDENCE)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answers_question: bool
    numbers_match_evidence: bool
    caveats_stated: bool
    no_unsupported_claims: bool
    rationale: str = Field(default="", max_length=1_000)

    @property
    def score(self) -> float:
        return sum(getattr(self, c) for c in CRITERIA) / len(CRITERIA)

    @property
    def good(self) -> bool:
        """All four criteria hold. The only binary view of the judge used for calibration."""
        return all(getattr(self, c) for c in CRITERIA)


class JudgeResult(BaseModel):
    """What is stored on the run record (``RunRecord.judge``)."""

    label: str = JUDGE_LABEL
    prompt_version: str = JUDGE_PROMPT_VERSION
    status: str  # "ok" | "invalid" | "error"
    repaired: bool = False
    verdict: JudgeVerdict | None = None
    score: float | None = None
    good: bool | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def make_input(question: str, report: str, evidence: str) -> JudgeInput:
    return JudgeInput(
        question=clip(question, MAX_QUESTION),
        report=clip(report, MAX_REPORT),
        evidence=clip(evidence, MAX_EVIDENCE),
    )


def render_input(inp: JudgeInput) -> str:
    return f"QUESTION:\n{inp.question}\n\nREPORT:\n{inp.report}\n\nEVIDENCE:\n{inp.evidence}"


def _text(reply: BaseMessage) -> str:
    c = reply.content
    if isinstance(c, str):
        return c
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in c)


_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_verdict(text: str) -> tuple[JudgeVerdict | None, list[str]]:
    """Strict parse: one JSON object (bare or fenced), exactly the rubric keys, real booleans."""
    m = _FENCE.search(text)
    raw = (m.group(1) if m else text).strip()
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"not valid JSON: {exc.msg}"]
    if not isinstance(data, dict):
        return None, ["expected a JSON object"]
    try:
        return JudgeVerdict.model_validate(data, strict=True), []
    except ValidationError as exc:
        return None, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]


class LlmJudge:
    """One judge call, with one repair attempt when the reply does not parse."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def judge(self, inp: JudgeInput) -> JudgeResult:
        base: list[BaseMessage] = [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=render_input(inp)),
        ]
        tin = tout = 0
        messages = base
        errors: list[str] = []
        for attempt in range(2):
            try:
                reply = self._model.invoke(messages)
            except Exception as exc:
                return JudgeResult(
                    status="error",
                    repaired=attempt == 1,
                    error=f"{type(exc).__name__}: {exc}"[:300],
                    input_tokens=tin,
                    output_tokens=tout,
                )
            usage = getattr(reply, "usage_metadata", None) or {}
            tin += int(usage.get("input_tokens", 0))
            tout += int(usage.get("output_tokens", 0))
            text = _text(reply)
            verdict, errors = parse_verdict(text)
            if verdict is not None:
                return JudgeResult(
                    status="ok",
                    repaired=attempt == 1,
                    verdict=verdict,
                    score=verdict.score,
                    good=verdict.good,
                    input_tokens=tin,
                    output_tokens=tout,
                )
            messages = [
                *base,
                AIMessage(content=text),
                HumanMessage(content=REPAIR.format(errors="\n".join(f"- {e}" for e in errors))),
            ]
        return JudgeResult(
            status="invalid",
            repaired=True,
            error="; ".join(errors)[:300],
            input_tokens=tin,
            output_tokens=tout,
        )


def calibrate(pairs: Iterable[tuple[bool, JudgeResult | dict[str, Any] | None]]) -> dict[str, Any]:
    """Agreement between the judge (``good``) and the execution-accuracy label (``correct``).

    ``pairs`` are (correct, judge result). Runs without a usable judge verdict are skipped:
    agreement is only defined where both labels exist.
    """
    tp = fp = fn = tn = skipped = 0
    for correct, res in pairs:
        good = res.get("good") if isinstance(res, dict) else getattr(res, "good", None)
        if good is None:
            skipped += 1
            continue
        if good and correct:
            tp += 1
        elif good:
            fp += 1
        elif correct:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    return {
        "label": JUDGE_LABEL,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "n": n,
        "skipped_without_judge": skipped,
        "agreement": round((tp + tn) / n, 4) if n else None,
        "cohens_kappa": None if (k := cohens_kappa(tp, fp, fn, tn)) is None else round(k, 4),
        "confusion": {
            "judge_good_and_correct": tp,
            "judge_good_but_incorrect": fp,
            "judge_bad_but_correct": fn,
            "judge_bad_and_incorrect": tn,
        },
    }


def calibrate_records(records: Sequence[Any]) -> dict[str, Any]:
    """``calibrate`` over run records that carry a ``judge`` field."""
    return calibrate((r.correct, r.judge) for r in records)
