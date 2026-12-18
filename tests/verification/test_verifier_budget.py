"""Verifier budget policy: sized from the finding, a wrap-up notice before the cap, a verdict
from its own tool results when it still runs out, and per-call token use in the event."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from dataworker.agents.models import AgentBudget
from dataworker.tools import RunContext
from dataworker.verification.agent import (
    VERIFIER_SQL_CEILING,
    VERIFIER_STEPS_CEILING,
    VERIFIER_TOKENS_CEILING,
    VERIFIER_TOKENS_FLOOR,
    VerificationBrief,
    VerifierVerdict,
    _shrink,  # pyright: ignore[reportPrivateUsage]
    brief_for_claim,
    make_verifier_node,
    salvage_from_tool_results,
    size_verifier_budget,
    tool_values,
    wrap_up_due,
)
from tests.investigator.conftest import ai, call, script_model
from tests.verification.test_agent import SQL, StubVerifier, VEnv, reply, vinput
from tests.verification.test_node import RUN
from tests.verification.test_node import Env as NodeEnv


def _t(b: AgentBudget) -> int:
    assert b.max_tokens is not None
    return b.max_tokens


# -- the budget is sized from the finding ----------------------------------------------------


def test_budget_floor_for_a_claim_without_numbers() -> None:
    b = size_verifier_budget("Inconclusive: the data has no product category variable.")
    assert b.max_tokens == VERIFIER_TOKENS_FLOOR == 30_000
    assert (b.max_steps, b.max_sql_calls) == (8, 6)


def test_budget_grows_with_the_numbers_in_the_claim_up_to_a_ceiling() -> None:
    few = size_verifier_budget("Late orders are 7,661 and on-time 88,163.")
    nine = size_verifier_budget(
        "late n=7,661 mean 2.567 SD 1.658; on-time n=88,163 mean 4.294 SD 1.146; diff -1.728; "
        "gap 12.5%; share 8.0%"
    )
    many = size_verifier_budget(", ".join(f"v{i}={i + 10}.5" for i in range(40)))
    assert few.max_tokens == VERIFIER_TOKENS_FLOOR
    assert _t(few) < _t(nine) < _t(many)
    assert many.max_tokens == VERIFIER_TOKENS_CEILING == 60_000
    assert many.max_steps == VERIFIER_STEPS_CEILING and many.max_sql_calls == VERIFIER_SQL_CEILING


def test_a_claim_citing_a_test_result_gets_a_margin() -> None:
    plain = size_verifier_budget("Mean was 4.29 against 2.57 with 100 and 200 orders.")
    stat = size_verifier_budget(
        "Mean was 4.29 against 2.57 (Welch p=0.003) with 100 and 200 orders."
    )
    assert _t(stat) > _t(plain)


def test_parameters_are_not_numbers_to_pay_for() -> None:
    a = size_verifier_budget("Gap -1.7 points (95% CI -1.8 to -1.6) at the 5% level, top 10.")
    b = size_verifier_budget("Gap -1.7 points (CI -1.8 to -1.6).")
    assert a.max_steps == b.max_steps


def test_explicit_budget_is_honoured_and_default_is_sized() -> None:
    claim = ", ".join(f"v{i}={i + 10}.5" for i in range(12))
    explicit = VerificationBrief(budget=AgentBudget(max_tokens=5_000, max_steps=3))
    assert _t(brief_for_claim(explicit, claim).budget) == 5_000
    sized = brief_for_claim(None, claim)
    assert _t(sized.budget) == _t(size_verifier_budget(claim)) > VERIFIER_TOKENS_FLOOR
    # the rest of the caller's brief survives
    kept = brief_for_claim(VerificationBrief(focus=["period"], rel_tolerance=0.05), claim)
    assert kept.focus == ["period"] and kept.rel_tolerance == 0.05
    assert kept.budget.max_tokens == sized.budget.max_tokens


def test_node_sizes_the_budget_of_each_finding(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    env.add("There were 5 orders", {"n": [5]})
    env.add(
        "Revenue was 1,000, 2,000, 3,000, 4,000, 5,000, 6,000 and 7,000 dollars",
        {f"c{i}": [i * 1000] for i in range(1, 8)},
    )
    stub = StubVerifier(VerifierVerdict(verdict="inconclusive", reasons=["x"], stop="budget"))
    make_verifier_node(
        run_id=RUN,
        ledger=env.ledger,
        store=env.store,
        sink=env.sink,
        verifier=stub,
        run_ctx=RunContext(RUN),
    )(env.state())
    budgets = sorted(i.brief.budget.max_tokens or 0 for i in stub.calls)
    assert budgets[0] == VERIFIER_TOKENS_FLOOR and budgets[-1] > budgets[0]


# -- wrap-up notice ----------------------------------------------------------------------------


def test_wrap_up_due_rule() -> None:
    kw: dict[str, Any] = {"max_steps": 8, "max_tokens": 30_000}
    assert not wrap_up_due(steps=0, tokens=0, **kw)  # never before the first result
    assert not wrap_up_due(steps=2, tokens=12_000, **kw)
    assert wrap_up_due(steps=3, tokens=24_100, **kw)  # >= 80% of the tokens used
    assert wrap_up_due(steps=3, tokens=23_000, **kw)  # less than one average turn (7.3k) left
    assert wrap_up_due(steps=7, tokens=10_000, **kw)  # one step left: it is the verdict's
    assert not wrap_up_due(steps=6, tokens=10_000, **kw)
    assert not wrap_up_due(steps=7, tokens=10_000, max_steps=20, max_tokens=None)


def _tools_then_json(n_tools: int, **kw: Any):
    return script_model(
        *[ai(call("execute_sql", SQL, f"c{i}")) for i in range(n_tools)],
        reply(rederived_values={"order_rows": 4}, reasons=["my count is 4"]),
        **kw,
    )


def test_wrap_up_notice_turns_a_budget_stop_into_a_verdict(venv: VEnv) -> None:
    # 10k tokens a turn against a 30k budget: the old loop made 3 tool calls and stopped silently
    budget = AgentBudget(max_steps=8, max_tokens=30_000, max_sql_calls=6)
    model = _tools_then_json(2, tin=9_990, tout=10)
    v = venv.verify(model, vinput(budget=budget))
    assert v.verdict == "confirmed" and v.stop == "completed" and v.wrapped_up
    assert v.steps == 3 and v.call_tokens == [10_000] * 3
    notice = model.seen[-1][-1]
    assert isinstance(notice, HumanMessage) and "BUDGET NOTICE: about" in str(notice.content)
    assert "Call no more tools" in str(notice.content)
    assert not any("BUDGET NOTICE: about" in str(m.content) for m in model.seen[1])


def test_no_notice_when_there_is_budget_to_spare(venv: VEnv) -> None:
    model = _tools_then_json(1)
    v = venv.verify(model, vinput())
    assert v.verdict == "confirmed" and not v.wrapped_up
    assert not any("BUDGET NOTICE: about" in str(m.content) for seen in model.seen for m in seen)


def test_the_wrap_up_call_binds_no_tools(venv: VEnv) -> None:
    budget = AgentBudget(max_steps=8, max_tokens=30_000, max_sql_calls=6)
    model = _tools_then_json(2, tin=9_990, tout=10)
    venv.verify(model, vinput(budget=budget))
    assert len(model.bound_history) == 1  # bound once; the wrap-up call went to the bare model


def test_tool_call_after_the_notice_is_a_budget_stop(venv: VEnv) -> None:
    budget = AgentBudget(max_steps=3, max_tokens=30_000, max_sql_calls=6)
    model = script_model(*[ai(call("execute_sql", SQL, f"c{i}")) for i in range(5)])
    v = venv.verify(model, vinput(budget=budget))
    assert v.stop == "budget" and v.steps == 3 and v.wrapped_up
    assert venv.ctx.calls_by_tool["execute_sql"] == 2  # the notice call's tool call never ran


# -- a budget stop with every claim number reproduced ------------------------------------------

CLAIM = "The first two ids are 101 and 202."


def _stopped(venv: VEnv, claim: str, **model_kw: Any) -> VerifierVerdict:
    budget = AgentBudget(max_steps=2, max_tokens=30_000, max_sql_calls=6)
    model = script_model(*[ai(call("execute_sql", SQL, f"c{i}")) for i in range(3)], **model_kw)
    return venv.verify(model, vinput(claim, budget=budget))


def test_budget_stop_with_every_claim_number_in_tool_results_is_confirmed_with_a_caveat(
    venv: VEnv,
) -> None:
    v = _stopped(venv, CLAIM)
    assert v.stop == "budget" and v.verdict == "confirmed" and v.salvaged
    assert v.reasons[0].startswith("caveat:") and "budget" in v.reasons[0]
    assert v.severity.value == "info"


def test_budget_stop_with_one_claim_number_unbacked_stays_inconclusive(venv: VEnv) -> None:
    v = _stopped(venv, "The first two ids are 101 and 202 and the maximum id is 987.")
    assert v.stop == "budget" and v.verdict == "inconclusive" and not v.salvaged


def test_budget_stop_where_only_trivial_numbers_match_stays_inconclusive(venv: VEnv) -> None:
    v = _stopped(venv, "There are 4 rows and the top 3 ids are listed.")
    assert v.verdict == "inconclusive" and not v.salvaged


def test_budget_stop_without_claim_numbers_stays_inconclusive(venv: VEnv) -> None:
    v = _stopped(venv, "The orders table has some rows.")
    assert v.verdict == "inconclusive" and not v.salvaged


def test_budget_stop_after_only_reading_artifacts_stays_inconclusive(venv: VEnv) -> None:
    # reading back the cited artifact proves nothing: its numbers are the evidence's own
    budget = AgentBudget(max_steps=2, max_tokens=30_000, max_sql_calls=6)
    model = script_model(
        *[ai(call("describe_artifact", {"artifact_id": "x"}, f"c{i}")) for i in range(3)]
    )
    v = venv.verify(model, vinput(CLAIM, budget=budget))
    assert v.verdict == "inconclusive" and not v.salvaged


def test_a_timeout_is_never_salvaged(venv: VEnv) -> None:
    now = [0.0]

    def tick(_: list[BaseMessage]):
        now[0] += 100.0
        return ai(call("execute_sql", SQL, "c1"))

    agent = venv.agent(script_model(tick), clock=lambda: now[0])
    v = agent.verify(vinput(CLAIM, timeout_s=60.0), run_id="run-v", run_ctx=venv.ctx)
    assert v.stop == "timeout" and v.verdict == "inconclusive"


def test_salvage_matches_within_tolerance_and_on_the_right_side_of_a_p_bound() -> None:
    values = {"r.fixed.p_value": 0.0, "r.q": 29.3, "head.0.1": 88163.0, "r.fixed.effect": -1.709}
    ok = salvage_from_tool_results(
        "Effect -1.71 (p<0.001), Q=29.3, n=88,163 (95% CI -1.76 to -1.66).",
        {**values, "ci": -1.76, "ci2": -1.66},
        rel_tol=0.01,
    )
    assert ok
    # the bound is on the wrong side
    assert not salvage_from_tool_results("Effect p<0.001", {"r.p_value": 0.2}, rel_tol=0.01)
    # a p bound is backed by p-values only, not by any small number
    assert not salvage_from_tool_results("Effect p<0.001", {"r.effect": 0.0}, rel_tol=0.01)
    assert not salvage_from_tool_results("Q was 29.3", {"r.q": 31.0}, rel_tol=0.01)
    assert not salvage_from_tool_results("no numbers here", values, rel_tol=0.01)


def test_tool_values_skip_bookkeeping_and_read_cut_previews() -> None:
    vals = tool_values(
        {"row_count": 2, "head": [[7661, 2.5]], "note": "cut", "preview": '{"q": 29.5, "k": 63}'}
    )
    assert 2.0 not in vals.values() and 7661.0 in vals.values()
    assert 29.5 in vals.values() and 63.0 in vals.values()


def test_long_lists_are_cut_for_the_model_but_siblings_survive() -> None:
    shown = _shrink({"groups": [{"n": i} for i in range(63)], "q": 29.3, "fixed": {"p_value": 0.0}})
    assert len(shown["groups"]) == 13 and "51 more items omitted" in shown["groups"][-1]
    assert shown["q"] == 29.3 and shown["fixed"] == {"p_value": 0.0}
    assert len(tool_values({"groups": [{"n": i} for i in range(63)]})) == 63


def test_tool_result_shown_to_the_model_is_shrunk(venv: VEnv) -> None:
    model = _tools_then_json(1)
    venv.verify(model, vinput())
    tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert tool_msgs and json.loads(str(tool_msgs[0].content))["ok"] is True


# -- per-call token use in the event -------------------------------------------------------------


def test_event_records_token_use_per_call(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    env.add("There were 5 orders", {"n": [5]})
    verdict = VerifierVerdict(
        verdict="confirmed",
        reasons=["caveat: out of budget"],
        stop="budget",
        tokens_used=31_000,
        steps=4,
        sql_calls=2,
        call_tokens=[6_900, 7_700, 9_300, 7_100],
        tools_called=["execute_sql", "heterogeneity_test"],
        budget_tokens=30_000,
        budget_steps=8,
        wrapped_up=True,
        salvaged=True,
    )
    make_verifier_node(
        run_id=RUN,
        ledger=env.ledger,
        store=env.store,
        sink=env.sink,
        verifier=StubVerifier(verdict),
        run_ctx=RunContext(RUN),
    )(env.state())
    [ev] = [e for e in env.sink.list_events(RUN) if e.node == "verifier"]
    p = ev.payload
    assert p["call_tokens"] == [6_900, 7_700, 9_300, 7_100] and p["tokens_used"] == 31_000
    assert p["steps"] == 4 and p["sql_calls"] == 2 and p["budget_tokens"] == 30_000
    assert p["tools_called"] == ["execute_sql", "heterogeneity_test"]
    assert p["wrapped_up"] is True and p["salvaged"] is True and p["verdict"] == "confirmed"


def test_real_run_records_call_tokens(venv: VEnv) -> None:
    v = venv.verify(_tools_then_json(1), vinput())
    assert v.call_tokens == [15, 15] and v.tools_called == ["execute_sql"]
    assert v.budget_tokens == 30_000 and v.budget_steps == 8


@pytest.fixture
def venv(tmp_path: Path) -> VEnv:
    return VEnv(tmp_path, rows=[[101, "a"], [202, "b"], [303, "c"], [404, "d"]])
