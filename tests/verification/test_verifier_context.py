"""The critic and verifier prompts through the isolated verifier context: byte-compatible by
default, claim + evidence only, `context_built` emitted, budgets bite when lowered."""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from dataworker.context import ContextBudgets
from dataworker.context.agent_contexts import build_verifier_context
from dataworker.context.events import emit_context_built
from dataworker.context.tokens import CharTokenCounter
from dataworker.db.models import EventType
from dataworker.events.sink import InMemoryEventSink
from dataworker.verification import CriticInput
from dataworker.verification.agent import (
    SYSTEM as VERIFIER_SYSTEM,
)
from dataworker.verification.agent import (
    VerificationBrief,
    VerifierInput,
    build_verifier_messages,
    render_user_message,
)
from dataworker.verification.critic import critic_messages
from dataworker.verification.prompts import build_messages, render_input

CRITIC_CASES = {
    "plain": CriticInput(
        question="How many delivered orders?",
        claim="There were 9,406 delivered orders",
        sql="SELECT COUNT(*) FROM orders",
        artifact_preview="[art-1] 1 rows x 1 cols",
    ),
    "multiline": CriticInput(
        question="q\n\nwith a blank line",
        claim="c",
        sql="SELECT 1\n\nUNION ALL\nSELECT 2",
        artifact_preview="[a] 2 rows\ncolumns: x:Int64\n1\n2\n... 5 more rows",
    ),
    "trailing_whitespace": CriticInput(
        question="q", claim="c", sql="SELECT 1", artifact_preview="preview\n\n  "
    ),
    "max_size": CriticInput(
        question="q" * 2_000, claim="c" * 300, sql="s" * 4_000, artifact_preview="p" * 3_000
    ),
    "empty_sql": CriticInput(question="q", claim="c", sql="", artifact_preview="p"),
}

VERIFIER_CASES = {
    "minimal": VerifierInput(question="q", claim="c", evidence_artifact_ids=["a1"]),
    "full": VerifierInput(
        question="Why did revenue fall?\nIn which region?",
        claim="Revenue fell 12% in Q2",
        evidence_artifact_ids=["a1", "a2", "a3"],
        brief=VerificationBrief(focus=["check the period", "check the join"], abs_tolerance=2.0),
    ),
}


@pytest.mark.parametrize("name", CRITIC_CASES)
def test_critic_prompt_is_the_legacy_prompt_byte_for_byte(name: str) -> None:
    inp = CRITIC_CASES[name]
    legacy = build_messages(render_input(inp.question, inp.claim, inp.sql, inp.artifact_preview))
    new = critic_messages(inp)
    assert [(type(m), m.content) for m in new] == [(type(m), m.content) for m in legacy]


@pytest.mark.parametrize("name", VERIFIER_CASES)
def test_verifier_prompt_is_the_legacy_prompt_byte_for_byte(name: str) -> None:
    inp = VERIFIER_CASES[name]
    legacy = [
        SystemMessage(content=VERIFIER_SYSTEM),
        HumanMessage(content=render_user_message(inp)),
    ]
    new = build_verifier_messages(inp)
    assert [(type(m), m.content) for m in new] == [(type(m), m.content) for m in legacy]


def test_critic_and_verifier_contexts_are_emitted_as_context_built() -> None:
    seen = []
    critic_messages(CRITIC_CASES["plain"], on_context=seen.append)
    build_verifier_messages(VERIFIER_CASES["full"], on_context=seen.append)
    assert len(seen) == 2
    for built in seen:
        assert built.agent == "verifier" and built.excluded == ()
        assert {s.name for s in built.report.sections} == {"system_rules", "claim", "evidence"}
    sink = InMemoryEventSink()
    emit_context_built(sink, "r1", seen[0], node="verify", agent="critic")
    [ev] = sink.list_events("r1")
    assert ev.event_type is EventType.TOOL_RESULT
    assert ev.payload["kind"] == "context_built" and ev.payload["agent"] == "critic"


def test_a_failing_telemetry_callback_never_breaks_the_prompt() -> None:
    def boom(_built: object) -> None:
        raise RuntimeError("sink down")

    assert critic_messages(CRITIC_CASES["plain"], on_context=boom)


def test_other_agents_sections_cannot_reach_the_verifier_prompt() -> None:
    from dataworker.context.layout import OBJECTIVE, PLAN_OUTLINE
    from dataworker.context.sections import Section

    built = build_verifier_context(system_rules="rules", claim="the claim", evidence_text="rows")
    assert built.excluded == ()
    # whitelist check: an objective/plan section is removed before the builder runs
    from dataworker.context.agent_contexts import ContextBuilder, build_isolated
    from dataworker.context.isolation import AgentType

    out = build_isolated(
        ContextBuilder(40_000),
        AgentType.VERIFIER,
        [
            Section("system_rules", text="r", role="system"),
            Section("claim", text="c"),
            Section(OBJECTIVE, text="SECRET OBJECTIVE"),
            Section(PLAN_OUTLINE, text="SECRET PLAN"),
        ],
    )
    assert set(out.excluded) == {OBJECTIVE, PLAN_OUTLINE}
    assert "SECRET" not in "".join(m.content for m in out.messages)


def test_evidence_observations_and_text_are_exclusive() -> None:
    from dataworker.context import Observation

    with pytest.raises(ValueError):
        build_verifier_context(
            system_rules="r", claim="c", evidence=[Observation(tool="t")], evidence_text="x"
        )


def test_a_lowered_evidence_budget_elides_the_preview() -> None:
    inp = CriticInput(question="q", claim="c", sql="SELECT 1", artifact_preview="p" * 3_000)
    seen = []
    msgs = critic_messages(
        inp,
        budgets=ContextBudgets(tool_results=200),
        counter=CharTokenCounter(1.0),
        on_context=seen.append,
    )
    assert "chars elided" in str(msgs[1].content)
    assert "evidence" in seen[0].report.compacted


def test_verifier_prompt_lists_tables_and_states_the_select_only_rule() -> None:
    from dataworker.verification.agent import VerifierInput

    base = VERIFIER_CASES["full"]
    inp = VerifierInput(
        question=base.question,
        claim=base.claim,
        evidence_artifact_ids=base.evidence_artifact_ids,
        brief=base.brief,
        schema_text="orders(order_id, status)\nproduct_category_name_translation(a, b)",
    )
    sys_msg, human = build_verifier_messages(inp)
    assert "only a single SELECT" in sys_msg.content and "information_schema" in sys_msg.content
    assert "Tables you may query" in human.content
    assert "product_category_name_translation(a, b)" in human.content
    # without a table list the section is simply absent
    _, bare = build_verifier_messages(base)
    assert "Tables you may query" not in bare.content


def test_schema_text_is_bounded_and_cut_on_a_line() -> None:
    from dataworker.verification.agent import MAX_SCHEMA, _bounded_schema

    long = "\n".join(f"t{i}(a, b, c)" for i in range(2_000))
    out = _bounded_schema(lambda: long)
    assert len(out) <= MAX_SCHEMA and out.endswith(")")
    assert _bounded_schema(lambda: (_ for _ in ()).throw(RuntimeError("x"))) == ""
