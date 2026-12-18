"""The Synthesizer and its grounding check, with a scripted model: an invented number, a number
that only a rejected finding has, an uncited key point, and every fallback path."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from dataworker.context.isolation import ALLOWED_SECTIONS, AgentType
from dataworker.context.layout import FINDINGS, HYPOTHESES, INSTRUCTION, OBJECTIVE, SYSTEM_RULES
from dataworker.synthesis import (
    FindingFacts,
    HypothesisFacts,
    SynthesisInput,
    Synthesizer,
    render_answer,
    split_sentences,
)

F1 = FindingFacts(
    "f-1",
    "Canceled orders are 12.3% of all orders (617 of 5,000).",
    caveat="Cancellation reasons are not recorded.",
    figures="art1: status=canceled, n=617, pct=12.34",
    numbers=(617.0, 5000.0, 12.34),
)
F2 = FindingFacts(
    "f-2",
    "Sellers in SP ship in 3.2 days on average.",
    figures="art2: 1 rows",
    numbers=(3.2,),
    confidence="high",
)
REJECTED = FindingFacts("f-bad", "Cancellations doubled to 999 in March.")


def inp(**kw: Any) -> SynthesisInput:
    base: dict[str, Any] = {
        "objective": "What drives order cancellations?",
        "findings": (F1, F2),
        "hypotheses": (
            HypothesisFacts("Late delivery drives cancellations", "refuted"),
            HypothesisFacts("Cancellations cluster by status", "supported"),
        ),
        "rejected_ids": ("f-bad",),
    }
    return SynthesisInput(**{**base, **kw})


def reply(
    answer: str = "About 12.3% of orders are canceled. Sellers in SP ship in 3.2 days.",
    key_points: list[dict[str, Any]] | None = None,
    limits: list[str] | None = None,
    confidence: str = "medium",
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "key_points": key_points
            if key_points is not None
            else [{"text": "617 orders were canceled.", "finding_ids": ["f-1"]}],
            "limits": limits if limits is not None else ["Causes are not established."],
            "confidence": confidence,
        }
    )


class Scripted(BaseChatModel):
    replies: list[Any]
    calls: list[list[BaseMessage]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "scripted-synth"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.calls.append(list(messages))
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        msg = AIMessage(
            content=nxt,
            usage_metadata={"input_tokens": 50, "output_tokens": 30, "total_tokens": 80},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def run(*replies: Any, **kw: Any):
    model = Scripted(replies=list(replies), calls=[])
    return Synthesizer(model).synthesize(inp(**kw)), model


def test_grounded_answer_is_kept_as_written() -> None:
    s, model = run(reply())
    assert not s.fallback and not s.dropped
    assert s.answer == "About 12.3% of orders are canceled. Sellers in SP ship in 3.2 days."
    assert [(k.text, k.finding_ids) for k in s.key_points] == [
        ("617 orders were canceled.", ("f-1",))
    ]
    assert s.confidence == "medium" and s.tokens == 80 and len(model.calls) == 1


def test_rounding_scale_and_percent_forms_match() -> None:
    f = FindingFacts(
        "f-9", "Revenue was 1,234,567 in total, share 0.4567.", numbers=(1234567.0, 0.4567)
    )
    text = "Revenue was about 1.2 million. The share is 46%, or 0.46. Exactly 1,234,567."
    s = Synthesizer(Scripted(replies=[reply(text, key_points=[])], calls=[])).synthesize(
        inp(findings=(f,), hypotheses=())
    )
    assert not s.dropped and s.answer == text


def test_an_invented_number_drops_only_that_sentence() -> None:
    answer = (
        "About 12.3% of orders are canceled. Cancellations rose 45% in March. "
        "Sellers in SP ship in 3.2 days."
    )
    s, _ = run(reply(answer))
    assert s.answer == "About 12.3% of orders are canceled. Sellers in SP ship in 3.2 days."
    assert len(s.dropped) == 1 and "45%" in s.dropped[0]
    assert any("removed" in x for x in s.limits)


def test_a_number_only_a_rejected_finding_has_is_dropped() -> None:
    s, _ = run(
        reply(
            "About 12.3% of orders are canceled. Cancellations doubled to 999 in March.",
            key_points=[
                {"text": "Cancellations reached 999.", "finding_ids": ["f-1"]},
                {"text": "Cancellations doubled.", "finding_ids": ["f-bad"]},
            ],
        ),
        findings=(F1, F2),
    )
    assert "999" not in s.answer and s.answer == "About 12.3% of orders are canceled."
    assert s.key_points == ()
    reasons = " ".join(s.dropped)
    assert "999" in reasons and "rejected finding" in reasons


def test_key_point_must_cite_existing_findings_and_only_their_numbers() -> None:
    s, _ = run(
        reply(
            key_points=[
                {"text": "Orders are canceled sometimes.", "finding_ids": []},
                {"text": "Orders are canceled.", "finding_ids": ["f-404"]},
                {"text": "Shipping takes 3.2 days.", "finding_ids": ["f-1"]},  # 3.2 is f-2's
                {"text": "Shipping takes 3.2 days.", "finding_ids": ["f-2"]},
            ]
        )
    )
    assert [k.finding_ids for k in s.key_points] == [("f-2",)]
    assert len(s.dropped) == 3
    assert "cites no finding" in s.dropped[0] and "unknown findings" in s.dropped[1]


def test_invalid_json_gets_one_repair_turn() -> None:
    s, model = run("not json", reply())
    assert not s.fallback and len(model.calls) == 2 and s.tokens == 160
    assert "Errors" in str(model.calls[1][-1].content)


def test_invalid_after_repair_falls_back_to_the_findings() -> None:
    s, model = run("not json", '{"answer": 3}')
    assert (
        len(model.calls) == 2
        and s.fallback_reason
        and s.fallback_reason.startswith("invalid_reply")
    )
    assert F1.claim in s.answer
    assert [k.finding_ids for k in s.key_points] == [("f-1",), ("f-2",)]
    assert any("No written conclusion" in x for x in s.limits)
    assert any("Late delivery drives cancellations" in x for x in s.limits)  # refuted, said so
    assert s.confidence == "medium"  # the lowest confidence among the findings


def test_model_error_falls_back() -> None:
    s, _ = run(RuntimeError("provider down"))
    assert s.fallback_reason and s.fallback_reason.startswith("model_error: RuntimeError")
    assert s.answer.startswith("The verified findings state:")


def test_answer_with_nothing_grounded_falls_back() -> None:
    s, _ = run(reply("Cancellations are up 45%. Churn is 8 points higher."))
    assert s.fallback_reason and s.fallback_reason.startswith("ungrounded")
    assert F1.claim in s.answer


def test_no_findings_means_no_model_call() -> None:
    s, model = run(findings=(), hypotheses=())
    assert model.calls == [] and s.fallback_reason == "no_findings" and s.confidence == "low"
    assert "could not be answered" in s.answer


def test_partial_run_says_so_and_is_low_confidence() -> None:
    s, model = run(
        reply(confidence="high"), partial=True, stop_reason="the token budget was used up"
    )
    assert s.confidence == "low" and s.partial
    assert not any("incomplete" in x for x in s.limits)  # the Answer's note says it once
    prompt = "\n".join(str(m.content) for m in model.calls[0])
    assert "INCOMPLETE because the token budget was used up" in prompt
    text = "\n".join(render_answer(s))
    assert "This analysis is incomplete" in text


def test_confidence_never_exceeds_the_evidence() -> None:
    weak = FindingFacts("f-3", "Maybe 7 orders.", status="inconclusive", numbers=(7.0,))
    s, _ = run(reply(confidence="high"), findings=(weak,), hypotheses=())
    assert s.confidence == "low"  # no supported finding
    s2, _ = run(
        reply(confidence="high"),
        findings=(F1, weak, weak.__class__("f-4", "Also 7.", status="refuted", numbers=(7.0,))),
    )
    assert s2.confidence == "medium"


def test_the_prompt_is_built_from_the_isolated_sections_only() -> None:
    model = Scripted(replies=[reply()], calls=[])
    Synthesizer(model).synthesize(inp())
    system, user = (str(m.content) for m in model.calls[0])
    assert "ANSWER section" in system
    for needle in ("What drives order cancellations?", "[f-1]", "figures: art1", "Late delivery"):
        assert needle in user
    assert "f-bad" not in user and "999" not in user
    assert ALLOWED_SECTIONS[AgentType.SYNTHESIZER] == {
        SYSTEM_RULES,
        OBJECTIVE,
        HYPOTHESES,
        FINDINGS,
        INSTRUCTION,
    }


def test_context_event_callback_receives_the_built_context() -> None:
    seen: list[Any] = []
    Synthesizer(Scripted(replies=[reply()], calls=[]), on_context=seen.append).synthesize(inp())
    assert len(seen) == 1 and seen[0].agent == "synthesizer" and seen[0].excluded == ()


def test_render_answer_layout() -> None:
    s, _ = run(reply())
    lines = render_answer(s)
    assert lines[:2] == ["## Answer", ""]
    text = "\n".join(lines)
    assert "**Confidence:** medium" in text and "(`f-1`)" in text and "**Limits**" in text
    assert "No written conclusion" not in text


def test_split_sentences_keeps_decimals_together() -> None:
    assert split_sentences("It is 3.2 days. Then 12.5% more! Done?") == [
        "It is 3.2 days.",
        "Then 12.5% more!",
        "Done?",
    ]


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_answer_is_an_invalid_reply(bad: str) -> None:
    s, _ = run(reply(bad), reply(bad))
    assert s.fallback_reason and s.fallback_reason.startswith("invalid_reply")


def test_a_percentage_is_not_backed_by_an_unrelated_count() -> None:
    from dataworker.synthesis import Known, ungrounded

    known = Known.of(
        (FindingFacts("f-c", "There were 3 orders and 1 refund.", numbers=(3.0, 1.0)),)
    )
    assert ungrounded("77% of orders", known) == ["77%"]
    assert ungrounded("100% of orders", known) == ["100%"]
    assert ungrounded("3 orders, 1 refund", known) == []
    share = Known.of((FindingFacts("f-s", "Share is 0.123.", numbers=(0.123,)),))
    assert ungrounded("about 12.3% of orders", share) == []
