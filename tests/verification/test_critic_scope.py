"""The critic judges a finding's claim against its own step scope. Scope omissions and causal
wording are caveats; only a defect in the claim itself rejects it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from dataworker.orchestrator import Verdict
from dataworker.verification import (
    CRITIC_PROMPT_VERSION,
    CriticInput,
    CriticVerdict,
    LlmCritic,
    build_critic_input,
    combine,
)
from dataworker.verification.critic import apply_guard, reason_kind
from dataworker.verification.models import VerificationReport
from tests.llm.conftest import ScriptedChatModel
from tests.verification.helpers import art
from tests.verification.test_node import Env

CLAIM = (
    "Late orders (7,661) average a review score of 2.567 vs 4.294 for on-time orders "
    "(88,163): a difference of 1.728 points."
)
SCOPE = (
    "step r2.s3: compare average review score of late vs on-time orders; "
    "hypothesis under test: late deliveries lower review scores"
)
SCOPE_ONLY = [
    "The SQL does not group by product category so it does not answer whether the difference "
    "varies by category.",
    "This is an association, not causation.",
]


class Recording(ScriptedChatModel):
    prompts: list[list[BaseMessage]] = []  # noqa: RUF012

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kw)


def critic_for(verdict: str, reasons: list[str], **extra: Any) -> LlmCritic:
    reply = json.dumps({"verdict": verdict, "reasons": reasons, **extra})
    return LlmCritic(Recording(script=[reply], calls=[], prompts=[]))


INP = CriticInput(
    question="Do late deliveries lower review scores? Check by category.",
    scope=SCOPE,
    claim=CLAIM,
    sql="SELECT late, COUNT(*), AVG(score) FROM orders GROUP BY late",
    artifact_preview="[art-1] 2 rows x 3 cols",
)


def test_prompt_version_is_v2_and_scope_reaches_the_prompt() -> None:
    assert CRITIC_PROMPT_VERSION == "critic-v2"
    c = critic_for("supported", ["numbers match"])
    res = c.review(INP)
    assert res.prompt_version == "critic-v2"
    messages = c.model.prompts[0]  # type: ignore[attr-defined]
    user = str(messages[1].content)
    assert "STEP SCOPE:\n" + SCOPE in user
    assert user.index("QUESTION:") < user.index("STEP SCOPE:") < user.index("CLAIM:")
    system = str(messages[0].content)
    assert "AS WRITTEN" in system and "caveats" in system and "causal" in system


def test_without_scope_the_prompt_is_the_old_layout() -> None:
    c = critic_for("supported", ["ok"])
    c.review(INP.model_copy(update={"scope": ""}))
    assert "STEP SCOPE" not in str(c.model.prompts[0][1].content)  # type: ignore[attr-defined]


def test_build_critic_input_carries_the_scope() -> None:
    inp = build_critic_input("Q?", "claim 5", [art({"n": [5]}, sql="SELECT 5")], scope=SCOPE)
    assert inp.scope == SCOPE
    assert build_critic_input("Q?", "claim 5", [art({"n": [5]})]).scope == ""


def test_the_real_false_rejection_is_not_a_rejection() -> None:
    """real_04: correct finding, `unsupported` for scope omission + 'association, not causation'."""
    res = critic_for(
        "unsupported",
        [
            "The overall figures match the preview: 2.567 vs 4.294, a difference of about 1.728.",
            *SCOPE_ONLY,
        ],
    ).review(INP)
    v = res.verdict
    assert v.verdict == "supported" and res.guard == "scope_only_rejection_downgraded"
    assert v.caveats == SCOPE_ONLY  # kept, as caveats
    assert not combine(VerificationReport(finding_id="f", results=[]), res).refuted


@pytest.mark.parametrize("kind", ["unsupported", "contradicted"])
def test_scope_and_causality_reasons_alone_cannot_reject(kind: str) -> None:
    res = critic_for(kind, SCOPE_ONLY).review(INP)
    assert res.verdict.verdict == "supported" and res.verdict.caveats == SCOPE_ONLY
    assert combine(VerificationReport(finding_id="f", results=[]), res).severity.value == "info"


@pytest.mark.parametrize("kind", ["unsupported", "contradicted"])
@pytest.mark.parametrize(
    "reason",
    [
        "The claim says 2.567 but the preview shows 3.1 for late orders.",
        "The claimed 7,661 late orders does not appear in the result.",
        "The SQL joins order_items, so rows repeat and the average is inflated.",
        "The SQL has no filter on delivered orders, so the population is wrong.",
        "The numbers are wrong.",
        "The evidence cannot back this.",  # a reason the guard cannot place stays a defect
    ],
)
def test_a_real_defect_still_rejects(kind: str, reason: str) -> None:
    res = critic_for(kind, [reason]).review(INP)
    assert res.verdict.verdict == kind and res.guard is None
    assert combine(VerificationReport(finding_id="f", results=[]), res).refuted


def test_defect_next_to_scope_reasons_still_rejects_and_the_scope_goes_to_caveats() -> None:
    reasons = [*SCOPE_ONLY, "The preview shows 2.9 for late orders, not 2.567."]
    res = critic_for("unsupported", reasons).review(INP)
    assert res.verdict.verdict == "unsupported" and res.guard == "scope_reasons_to_caveats"
    assert res.verdict.reasons == [reasons[2]] and res.verdict.caveats == SCOPE_ONLY
    assert combine(VerificationReport(finding_id="f", results=[]), res).refuted


def test_supported_and_uncertain_are_untouched_and_caveats_pass_through() -> None:
    res = critic_for("supported", ["ok"], caveats=["observational data"]).review(INP)
    assert res.verdict.caveats == ["observational data"] and res.guard is None
    res = critic_for("uncertain", SCOPE_ONLY).review(INP)
    assert res.verdict.verdict == "uncertain" and res.guard is None


def test_contradicted_is_a_refusal_like_unsupported() -> None:
    res = critic_for("contradicted", ["The preview shows 4.3 for late orders, not 2.567."]).review(
        INP
    )
    assert combine(VerificationReport(finding_id="f", results=[]), res).refuted


def test_reason_kinds() -> None:
    assert reason_kind(SCOPE_ONLY[0]) == "scope" and reason_kind(SCOPE_ONLY[1]) == "scope"
    assert reason_kind("The preview shows 3 not 2") == "defect"
    assert reason_kind("The figures match the preview.") == "positive"
    assert reason_kind("hmm") == "other"


def test_guard_keeps_alternatives_and_is_pure() -> None:
    v = CriticVerdict(
        verdict="unsupported", reasons=SCOPE_ONLY, alternative_explanations=["seasonality"]
    )
    out, why = apply_guard(v)
    assert out.alternative_explanations == ["seasonality"] and why is not None
    assert v.verdict == "unsupported"  # frozen: the input is unchanged


# -- through the verify node ---------------------------------------------------------------------


def test_verify_node_passes_the_scope_and_a_scope_only_rejection_does_not_replan(
    tmp_path: Path,
) -> None:
    env = Env(tmp_path)
    env.add(CLAIM, {"late": [0, 1], "n": [88_163, 7_661], "avg": [4.294, 2.567]})
    c = critic_for("unsupported", SCOPE_ONLY)
    seen: list[str] = []

    def scope(f: Any) -> str:
        seen.append(f.id)
        return SCOPE

    res = env.node(critic=c, scope=scope)(env.state())
    assert res.verdict is Verdict.PASS and res.errors == [] and seen == ["f-1"]
    assert "STEP SCOPE:\n" + SCOPE in str(c.model.prompts[0][1].content)  # type: ignore[attr-defined]
    [ev] = env.sink.list_events("run-1")
    crit = ev.payload["critic"]
    assert crit["verdict"] == "supported" and crit["caveats"] == SCOPE_ONLY
    assert crit["guard"] == "scope_only_rejection_downgraded"
    assert crit["prompt_version"] == "critic-v2"


def test_verify_node_still_replans_on_a_real_defect(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.add(CLAIM, {"late": [0, 1], "n": [88_163, 7_661], "avg": [4.294, 2.567]})
    c = critic_for("unsupported", ["The preview shows 3.9 for late orders, not 2.567."])
    res = env.node(critic=c, scope=lambda f: SCOPE)(env.state())
    assert res.verdict is Verdict.REPLAN and "critic" in res.errors[0]


def test_a_scope_callback_that_raises_falls_back_to_the_question(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.add(CLAIM, {"late": [0, 1], "n": [88_163, 7_661], "avg": [4.294, 2.567]})

    def boom(f: Any) -> str:
        raise RuntimeError("no plan")

    c = critic_for("supported", ["ok"])
    assert env.node(critic=c, scope=boom)(env.state()).verdict is Verdict.PASS
    assert "STEP SCOPE" not in str(c.model.prompts[0][1].content)  # type: ignore[attr-defined]
