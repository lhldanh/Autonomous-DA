"""Near a hard cap an investigator that has no finding yet gets a 'wrap up now' hint, so a step
that already ran SQL successfully yields a finding instead of `budget_exhausted` with nothing."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from dataworker.investigator import InvestigatorConfig, StopReason
from dataworker.investigator.state import (
    EVENT_WRAP_UP_HINT,
    WRAP_UP_HINT,
    wrap_up_due,
    wrap_up_reserve,
)
from tests.investigator.conftest import RUN, SQL_ARGS, Env, ai, call, script_model, tool_json


def hints(env: Env) -> list[dict]:
    return [
        e.payload
        for e in env.sink.list_events(RUN)
        if isinstance(e.payload, dict) and e.payload.get("kind") == EVENT_WRAP_UP_HINT
    ]


def record_inconclusive(messages: list[BaseMessage]) -> AIMessage:
    assert isinstance(messages[-1], HumanMessage) and messages[-1].content == WRAP_UP_HINT
    artifact = tool_json(messages)["data"]["artifact_id"]
    return ai(
        call(
            "record_finding",
            {
                "claim": "Partial result: orders are present.",
                "evidence_artifact_ids": [artifact],
                "status": "inconclusive",
                "caveat": "Ran out of budget before the breakdown.",
                "confidence": "low",
            },
            "cw",
        )
    )


def test_wrap_up_due_uses_the_larger_of_fraction_and_floor_but_never_more_than_half() -> None:
    cfg = InvestigatorConfig(max_tokens=15_000, max_steps=50)
    assert not wrap_up_due(steps=4, tokens_used=8_000, config=cfg)  # 7000 left > 6000
    assert wrap_up_due(steps=4, tokens_used=9_000, config=cfg)  # 6000 left
    big = InvestigatorConfig(max_tokens=60_000, max_steps=50)
    assert wrap_up_due(steps=1, tokens_used=45_000, config=big)  # 25% of 60k = 15k left
    tiny = InvestigatorConfig(max_tokens=1_000, max_steps=50)
    assert not wrap_up_due(steps=1, tokens_used=400, config=tiny)  # reserve capped at half
    assert wrap_up_due(steps=1, tokens_used=500, config=tiny)
    assert not wrap_up_due(
        steps=1, tokens_used=14_000, config=InvestigatorConfig(wrap_up_hint=False)
    )


def test_wrap_up_reserve_is_at_least_one_average_model_call_so_far() -> None:
    cfg = InvestigatorConfig(max_tokens=60_000, max_steps=50)
    # 4 calls cost 36k (9k each): 15k fraction reserve is not enough for the 9k wrap-up call
    assert wrap_up_reserve(steps=4, tokens_used=36_000, config=cfg) == 15_000
    big_calls = InvestigatorConfig(max_tokens=60_000, max_steps=50, wrap_up_reserve_fraction=0.05)
    assert wrap_up_reserve(steps=4, tokens_used=36_000, config=big_calls) == 9_000
    assert wrap_up_reserve(steps=0, tokens_used=0, config=big_calls) == 6_000  # the floor
    # never more than half the budget
    half = InvestigatorConfig(max_tokens=20_000)
    assert wrap_up_reserve(steps=1, tokens_used=20_000, config=half) == 10_000
    # real_05: a 20k grant, ~6.5k per call: the hint fires with 6k left after 3 calls, early
    # enough to leave room for the call that records the finding (it was 88-665 left before)
    grant = InvestigatorConfig(max_tokens=20_000, max_steps=50)
    assert not wrap_up_due(steps=2, tokens_used=13_000, config=grant)  # 7k left > 6.5k
    assert wrap_up_due(steps=3, tokens_used=14_000, config=grant)  # 6k left <= 6.5k average call


def test_low_token_reserve_gets_the_hint_and_the_finding_is_recorded_before_the_hard_stop(
    env: Env,
) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        ai(call("execute_sql", SQL_ARGS, "c2")),
        ai(call("execute_sql", SQL_ARGS, "c3")),
        ai(call("execute_sql", SQL_ARGS, "c4")),
        record_inconclusive,  # 80 of 100 tokens spent: the hint is the last message it sees
        ai(text="unused"),
        tin=20,
        tout=0,
    )
    result = env.investigator(
        model, wrap_up_hint=True, max_tokens=100, wrap_up_min_tokens=0, max_steps=40
    ).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.TOKEN_BUDGET  # the cap still ends it ...
    assert len(result.findings) == 1  # ... but a finding exists
    [event] = hints(env)
    assert event["tokens_left"] == 20 and event["agent"] == "investigator"
    # the hint is a user-role message, shown once
    assert sum(1 for m in model.seen[4] if m.content == WRAP_UP_HINT) == 1
    assert [m.type for m in model.seen[4]].count("system") == 1


def test_the_hint_comes_once_and_only_while_no_finding_exists(env: Env) -> None:
    model = script_model(
        *[ai(call("execute_sql", SQL_ARGS, f"c{i}")) for i in range(10)],
        tin=10,
        tout=0,
    )  # the hint comes before call 9 (80 of 100 tokens spent); call 10 ignores it too
    result = env.investigator(
        model, wrap_up_hint=True, max_tokens=100, wrap_up_min_tokens=0, max_steps=40
    ).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.TOKEN_BUDGET and result.findings == []
    assert len(hints(env)) == 1
    assert not any(m.content == WRAP_UP_HINT for m in model.seen[7])  # call 8: not yet
    assert sum(m.content == WRAP_UP_HINT for m in model.seen[9]) == 1  # call 10: still one


def test_no_hint_once_a_finding_is_recorded(env: Env) -> None:
    from tests.investigator.conftest import cite_last_artifact

    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(call("execute_sql", SQL_ARGS, "c3")),
        ai(call("execute_sql", SQL_ARGS, "c4")),
        tin=30,
        tout=0,
    )
    env.investigator(
        model, wrap_up_hint=True, max_tokens=100, wrap_up_min_tokens=0, max_steps=40
    ).run("Why?", run_id=RUN)
    assert hints(env) == []


def test_few_model_calls_left_also_trigger_the_hint(env: Env) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        ai(call("execute_sql", SQL_ARGS, "c2")),
        record_inconclusive,  # call 3 of max_steps=4: two calls left including this one
        ai(text="Done."),
    )
    result = env.investigator(model, wrap_up_hint=True, max_steps=4).run("Why?", run_id=RUN)
    assert len(result.findings) == 1 and len(hints(env)) == 1


def test_hint_off_changes_nothing(env: Env) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        ai(call("execute_sql", SQL_ARGS, "c2")),
        tin=60,
        tout=0,
    )
    result = env.investigator(model, wrap_up_hint=False, max_tokens=100).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.TOKEN_BUDGET and hints(env) == []


def test_result_lists_the_artifacts_of_successful_queries(env: Env) -> None:
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        ai(call("execute_sql", {"sql": "SELEC broken", "purpose": "typo"}, "c2")),
        ai(call("execute_sql", SQL_ARGS, "c3")),
        tin=40,
        tout=0,
    )
    result = env.investigator(model, max_tokens=100).run("Why?", run_id=RUN)
    assert result.stop_reason is StopReason.TOKEN_BUDGET and result.findings == []
    assert len(result.artifact_ids) >= 1
    assert len(set(result.artifact_ids)) == len(result.artifact_ids)
