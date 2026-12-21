"""`PIPELINE_INVESTIGATOR_RESUME`: an investigator compiled with a checkpointer continues from its
last node after a crash, without repeating model calls or spending its budget twice. Offline, with
a scripted model that counts its calls and the in-memory saver."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from dataworker.db.models import EventType
from dataworker.events import run_id_from_config
from dataworker.investigator import (
    InMemoryFindingsLedger,
    InvestigatorConfig,
    StopReason,
    build_investigator,
)
from dataworker.investigator.graph import Investigator, checkpoint_thread
from dataworker.orchestrator.state import FindingRef
from dataworker.runs import memory_checkpointer
from dataworker.tools import Phase
from tests.investigator.conftest import (
    RUN,
    SQL_ARGS,
    Env,
    ScriptedToolModel,
    ai,
    call,
    cite_last_artifact,
    script_model,
)

AGENT = "agent-1"
CALL_TOKENS = 15  # the scripted model reports 10 in + 5 out per reply


class Killed(Exception):
    """Stands for the process dying inside a model call."""


def _investigator(
    env: Env, model: BaseChatModel, saver: Any, ledger: Any = None, **cfg: Any
) -> Investigator:
    return build_investigator(
        model,
        env.gateway,
        lambda config: env.runs.get(run_id_from_config(config)),  # like the pipeline: the run's
        sink=env.sink,
        phase=Phase.EXECUTE,
        config=InvestigatorConfig(**{"finalize_nudge": False, **cfg}),
        checkpointer=saver,
        scratch_ledger=ledger if ledger is not None else env.ledger,
    )


def _script(*, crash_at: int | None = None) -> list[Any]:
    """list_tables, execute_sql, record_finding, final answer; `crash_at` (1-based) dies instead."""
    steps: list[Any] = [
        ai(call("list_tables", {}, "c0")),
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(text="Done: orders are present."),
    ]
    if crash_at is not None:
        steps.insert(crash_at - 1, Killed("process killed"))
    return steps


def _tool_calls(env: Env) -> int:
    return sum(1 for e in env.sink.list_events(RUN) if e.event_type is EventType.TOOL_CALL)


def test_resume_continues_from_the_last_node_and_counts_each_call_once(env: Env) -> None:
    baseline_model = script_model(*_script())
    baseline = _investigator(Env(env.tmp_path / "b"), baseline_model, memory_checkpointer()).run(
        "Why?", run_id=RUN, agent_run_id=AGENT
    )

    saver = memory_checkpointer()
    first = script_model(*_script(crash_at=3))  # dies in the third model call
    with pytest.raises(Killed):
        _investigator(env, first, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
    assert len(first.seen) == 3
    assert _tool_calls(env) == 2  # list_tables and execute_sql ran once

    # a new process: new investigator and model over the same saver and scratch ledger
    second = script_model(cite_last_artifact(), ai(text="Done: orders are present."))
    result = _investigator(env, second, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)

    assert len(second.seen) == 2  # only the calls that were left: nothing is asked twice
    # the model saw the history the dead process had built (system, task, 2 tool rounds)
    assert [m.type for m in second.seen[0]] == ["system", "human", "ai", "tool", "ai", "tool"]
    assert _tool_calls(env) == 3  # the two earlier tool calls were not repeated
    # the counters travel with the checkpoint: the resumed run reports the total of one run
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.steps == baseline.steps == 4
    assert result.tokens_used == baseline.tokens_used == 4 * CALL_TOKENS
    assert result.sql_calls == baseline.sql_calls == 1
    assert [f.claim for f in env.ledger.list(RUN)] == [
        "Orders are all present in the table."
    ] and len(result.findings) == 1


def test_a_resume_cannot_spend_the_budget_again(env: Env) -> None:
    saver = memory_checkpointer()
    script = [
        ai(call("list_tables", {}, "c0")),
        ai(call("list_tables", {}, "c1")),
        Killed("killed"),
    ]
    first = script_model(*script)
    with pytest.raises(Killed):
        _investigator(env, first, saver, max_steps=3).run("t", run_id=RUN, agent_run_id=AGENT)
    second = script_model(*[ai(call("list_tables", {}, f"d{i}")) for i in range(3)])
    result = _investigator(env, second, saver, max_steps=3).run("t", run_id=RUN, agent_run_id=AGENT)
    # 2 steps were done before the kill: one more is all the cap of 3 allows, not 3 more
    assert result.stop_reason is StopReason.STEP_CAP
    assert result.steps == 3 and len(second.seen) == 1
    assert result.tokens_used == 3 * CALL_TOKENS

    token_capped = script_model(*[ai(call("list_tables", {}, f"e{i}")) for i in range(2)])
    cfg = {"max_tokens": 2 * CALL_TOKENS}
    env2 = Env(env.tmp_path / "t")
    saver2 = memory_checkpointer()
    dead = script_model(ai(call("list_tables", {}, "c0")), Killed("killed"))
    with pytest.raises(Killed):
        _investigator(env2, dead, saver2, **cfg).run("t", run_id=RUN, agent_run_id=AGENT)
    done = _investigator(env2, token_capped, saver2, **cfg).run("t", run_id=RUN, agent_run_id=AGENT)
    assert done.stop_reason is StopReason.TOKEN_BUDGET and len(token_capped.seen) == 1
    assert done.tokens_used == 2 * CALL_TOKENS


def test_the_sql_cap_counts_the_queries_made_before_the_kill(env: Env) -> None:
    saver = memory_checkpointer()
    first = script_model(ai(call("execute_sql", SQL_ARGS, "c1")), Killed("killed"))
    with pytest.raises(Killed):
        _investigator(env, first, saver, max_sql_calls=1).run("t", run_id=RUN, agent_run_id=AGENT)
    second = script_model(ai(call("execute_sql", SQL_ARGS, "c2")), ai(text="no more data"))
    result = _investigator(env, second, saver, max_sql_calls=1).run(
        "t", run_id=RUN, agent_run_id=AGENT
    )
    assert result.sql_calls == 1  # the second query was refused by the gateway: cap already used
    refused = [m for m in second.seen[1] if m.type == "tool"][-1]
    assert "sql_call_limit" in str(refused.content)


def test_an_investigation_that_had_finished_returns_its_result_without_a_model_call(
    env: Env,
) -> None:
    saver = memory_checkpointer()
    first = script_model(*_script())
    done = _investigator(env, first, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
    again = script_model()  # any call would fail: the script is empty
    replay = _investigator(env, again, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
    assert again.seen == []
    assert replay.model_dump() == done.model_dump()


def test_other_agent_runs_and_the_run_thread_are_untouched(env: Env) -> None:
    saver = memory_checkpointer()
    a = script_model(ai(text="answer a"))
    b = script_model(ai(text="answer b"))
    ra = _investigator(env, a, saver).run("t", run_id=RUN, agent_run_id="agent-a")
    rb = _investigator(env, b, saver).run("t", run_id=RUN, agent_run_id="agent-b")
    assert (ra.final_answer, rb.final_answer) == ("answer a", "answer b")  # no cross-talk
    threads = {(tup.config.get("configurable") or {})["thread_id"] for tup in saver.list(None)}
    assert threads == {checkpoint_thread(RUN, "agent-a"), checkpoint_thread(RUN, "agent-b")}
    # events carry the run id, not the checkpoint thread
    assert {e.run_id for e in env.sink.list_events(RUN)} == {RUN}


def test_a_checkpoint_whose_findings_are_gone_starts_over(env: Env) -> None:
    saver = memory_checkpointer()
    first = script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        Killed("killed after the finding was recorded"),
    )
    with pytest.raises(Killed):
        _investigator(env, first, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
    assert len(env.ledger.list(RUN)) == 1

    # the new process has an empty scratch ledger: the recorded finding cannot be rebuilt
    fresh_env = Env(env.tmp_path / "again")
    second = script_model(ai(text="Nothing recorded this time."))
    result = _investigator(fresh_env, second, saver, ledger=InMemoryFindingsLedger()).run(
        "Why?", run_id=RUN, agent_run_id=AGENT
    )
    assert result.steps == 1 and result.findings == []  # a clean start, not a half resume
    assert second.seen[0][1].content == "Why?"
    kept: list[FindingRef] = result.findings
    assert kept == []


def test_without_a_checkpointer_nothing_is_stored_and_a_rerun_starts_over(env: Env) -> None:
    first = script_model(ai(call("list_tables", {}, "c0")), Killed("killed"))
    inv = build_investigator(
        first,
        env.gateway,
        env.ctx_for,
        sink=env.sink,
        config=InvestigatorConfig(finalize_nudge=False),
    )
    with pytest.raises(Killed):
        inv.run("t", run_id=RUN, agent_run_id=AGENT)
    second = script_model(ai(text="from scratch"))
    again = build_investigator(
        second,
        env.gateway,
        env.ctx_for,
        sink=env.sink,
        config=InvestigatorConfig(finalize_nudge=False),
    )
    result = again.run("t", run_id=RUN, agent_run_id=AGENT)
    assert result.steps == 1 and [m.type for m in second.seen[0]] == ["system", "human"]
    assert inv.graph.checkpointer in (None, False)


def test_scripted_model_type_is_what_the_tests_assume() -> None:
    assert issubclass(ScriptedToolModel, BaseChatModel)
