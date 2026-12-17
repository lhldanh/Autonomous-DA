"""Cooperative checkpoints: the investigator loop checks its cancel token before each LLM call
and between tool calls."""

from __future__ import annotations

import pytest

from dataworker.execution.cancel import Cancelled, CancelReason, CancelToken, cancel_scope
from dataworker.investigator.graph import CANCELLED_CODE, cancel_hook
from tests.investigator.conftest import RUN, SQL_ARGS, Env, ai, call, script_model


def test_no_llm_call_is_made_once_the_token_is_set(env: Env) -> None:
    token = CancelToken()
    model = script_model(ai(call("execute_sql", SQL_ARGS, "c1")), ai(text="never asked"))
    inv = env.investigator(model)

    def cancel_after_the_first_reply(n: int) -> None:
        if n == 1:
            token.cancel(CancelReason.BUDGET)

    model.on_call = cancel_after_the_first_reply
    with cancel_scope(token), pytest.raises(Cancelled) as exc:
        inv.run("look", run_id=RUN)
    assert exc.value.reason is CancelReason.BUDGET
    assert len(model.seen) == 1  # the tools step stopped at its checkpoint


def test_cancelled_before_the_first_call_never_reaches_the_model(env: Env) -> None:
    token = CancelToken()
    token.cancel(CancelReason.USER)
    model = script_model(ai(text="unused"))
    with cancel_scope(token), pytest.raises(Cancelled):
        env.investigator(model).run("look", run_id=RUN)
    assert model.seen == []


def test_calls_of_one_reply_stop_at_the_first_cancelled_one(env: Env) -> None:
    token = CancelToken()
    # The cancel lands while the model replies with two queries; neither may run.
    model = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1"), call("execute_sql", SQL_ARGS, "c2")),
        ai(text="done"),
    )

    def cancel_on_first(n: int) -> None:
        if n == 1:
            token.cancel(CancelReason.REPLAN)

    model.on_call = cancel_on_first
    with cancel_scope(token), pytest.raises(Cancelled):
        env.investigator(model).run("look", run_id=RUN)
    assert not list((env.tmp_path / "artifacts").glob("*.parquet"))


def test_gateway_refuses_tool_calls_with_a_typed_error_once_cancelled(env: Env) -> None:
    token = CancelToken()
    assert cancel_hook(None, None, None) is None  # type: ignore[arg-type]
    with cancel_scope(token):
        assert cancel_hook(None, None, None) is None  # type: ignore[arg-type]
        token.cancel(CancelReason.USER)
        denial = cancel_hook(None, None, None)  # type: ignore[arg-type]
    assert denial is not None and denial.code == CANCELLED_CODE and not denial.repairable
