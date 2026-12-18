from __future__ import annotations

import itertools
import json
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from dataworker.verification import (
    CRITIC_PROMPT_VERSION,
    CheckResult,
    CriticInput,
    CriticResult,
    CriticVerdict,
    LlmCritic,
    Severity,
    VerificationReport,
    build_critic_input,
    build_preview,
    combine,
)
from tests.llm.conftest import ScriptedChatModel
from tests.verification.helpers import art


class Recording(ScriptedChatModel):
    prompts: list[list[BaseMessage]] = []  # noqa: RUF012

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kw)


def model(*script: Any) -> Recording:
    return Recording(script=list(script), calls=[], prompts=[])


def reply(verdict: str = "supported", reasons: list[str] | None = None, **extra: Any) -> str:
    return json.dumps({"verdict": verdict, "reasons": reasons or ["ok"], **extra})


INP = CriticInput(
    question="How many delivered orders?",
    claim="There were 9,406 delivered orders",
    sql="SELECT COUNT(*) FROM orders",
    artifact_preview="[art-1] 1 rows x 1 cols",
)


def test_input_type_is_exactly_five_fields_and_forbids_extras() -> None:
    assert set(CriticInput.model_fields) == {
        "question",
        "scope",
        "claim",
        "sql",
        "artifact_preview",
    }
    with pytest.raises(ValidationError):
        CriticInput(**INP.model_dump(), chain_of_thought="because I planned it")  # type: ignore[arg-type]


def test_prompt_contains_only_the_four_inputs() -> None:
    m = model(reply())
    LlmCritic(m).review(INP)
    (messages,) = m.prompts
    assert [type(x).__name__ for x in messages] == ["SystemMessage", "HumanMessage"]
    user = str(messages[1].content)
    for part in (INP.question, INP.claim, INP.sql, INP.artifact_preview):
        assert part in user
    assert user.count("\n\n") == 3  # four labelled sections, nothing appended
    assert [ln for ln in user.splitlines() if ln.endswith(":")] == [
        "QUESTION:",
        "CLAIM:",
        "SQL:",
        "RESULT PREVIEW:",
    ]


def test_review_accepts_only_critic_input() -> None:
    with pytest.raises(AttributeError):
        LlmCritic(model(reply())).review("planner said the answer is 5")  # type: ignore[arg-type]


def test_build_critic_input_has_no_other_context() -> None:
    inp = build_critic_input(
        "Q?", "claim 5", [art({"n": [5]}, sql="SELECT 5 AS n"), art({"n": [6]}, aid="art-2")]
    )
    assert inp.sql == "SELECT 5 AS n" and "[art-1]" in inp.artifact_preview
    assert "[art-2]" in inp.artifact_preview


def test_preview_is_compact_and_flags_truncation() -> None:
    big = art({"a": list(range(100)), "b": ["x" * 80] * 100}, truncated=True)
    text = build_preview([big], max_rows=3, max_chars=400)
    assert "100 rows x 2 cols TRUNCATED" in text and len(text) <= 400
    assert "97 more rows" in build_preview([big], max_rows=3, max_chars=5000)


@pytest.mark.parametrize("kind", ["supported", "unsupported", "uncertain"])
def test_valid_verdicts(kind: str) -> None:
    res = LlmCritic(model(reply(kind, ["r1", "r2"], alternative_explanations=["dup"]))).review(INP)
    assert res.verdict.verdict == kind and res.valid and res.attempts == 1
    assert res.prompt_version == CRITIC_PROMPT_VERSION == "critic-v2"
    assert res.verdict.alternative_explanations == ["dup"] and res.tokens_used == 15


def test_fenced_json_with_chatter_is_accepted() -> None:
    res = LlmCritic(model("Sure!\n```json\n" + reply("uncertain") + "\n```")).review(INP)
    assert res.verdict.verdict == "uncertain" and res.attempts == 1


@pytest.mark.parametrize(
    "bad",
    [
        "I think it is fine",
        json.dumps({"verdict": "maybe", "reasons": ["x"]}),
        json.dumps({"verdict": "supported"}),
        json.dumps({"verdict": "supported", "reasons": []}),
        json.dumps({"verdict": "supported", "reasons": ["x"], "confidence": 0.9}),
    ],
)
def test_one_repair_attempt_fixes_a_bad_reply(bad: str) -> None:
    m = model(bad, reply("unsupported", ["fan-out"]))
    res = LlmCritic(m).review(INP)
    assert res.verdict.verdict == "unsupported" and res.attempts == 2 and res.valid
    assert res.tokens_used == 30
    repair_msgs = m.prompts[1]
    assert len(repair_msgs) == 4 and "not valid" in str(repair_msgs[-1].content)


def test_invalid_after_repair_degrades_to_uncertain_never_raises() -> None:
    m = model("nope", "still nope")
    res = LlmCritic(m).review(INP)
    assert res.verdict.verdict == "uncertain" and not res.valid and res.attempts == 2
    assert not m.script  # exactly two model calls, no third


def test_verdict_model_is_strict() -> None:
    with pytest.raises(ValidationError):
        CriticVerdict(verdict="supported", reasons=["a"] * 6)
    with pytest.raises(ValidationError):
        CriticVerdict.model_validate({"verdict": "supported", "reasons": ["a"], "extra": 1})


# ---------------------------------------------------------- the critic can never upgrade L1


def l1(sev: Severity) -> VerificationReport:
    return VerificationReport(
        finding_id="f-1", results=[CheckResult(name="x", severity=sev, message="m")]
    )


def crit(kind: str) -> CriticResult:
    return CriticResult(verdict=CriticVerdict(verdict=kind, reasons=["r"]))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("l1_sev", "kind"), list(itertools.product(Severity, ["supported", "uncertain", "unsupported"]))
)
def test_combined_severity_is_never_better_than_l1(l1_sev: Severity, kind: str) -> None:
    fv = combine(l1(l1_sev), crit(kind))
    assert fv.severity.rank >= l1_sev.rank
    expected_critic = {"supported": 0, "uncertain": 1, "unsupported": 2}[kind]
    assert fv.severity.rank == max(l1_sev.rank, expected_critic)


def test_supported_critic_does_not_rescue_an_l1_fail() -> None:
    fv = combine(l1(Severity.FAIL), crit("supported"))
    assert fv.severity is Severity.FAIL and not fv.refuted


def test_unsupported_critic_downgrades_a_clean_finding() -> None:
    fv = combine(l1(Severity.INFO), crit("unsupported"))
    assert fv.severity is Severity.FAIL and fv.refuted


def test_no_critic_means_l1_only() -> None:
    assert combine(l1(Severity.WARN)).severity is Severity.WARN
