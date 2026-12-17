"""Investigator resume on the real Postgres saver: the checkpoint is what a new process reads."""

from __future__ import annotations

import pytest

from dataworker.investigator import InMemoryFindingsLedger
from dataworker.runs import postgres_checkpointer
from tests.investigator.conftest import RUN, Env, ai, cite_last_artifact, script_model
from tests.investigator.test_resume import AGENT, CALL_TOKENS, Killed, _investigator, _script
from tests.runs.conftest import pg_url  # noqa: F401

pytestmark = pytest.mark.integration


def test_resume_across_savers_continues_and_a_lost_scratch_ledger_starts_over(
    pg_url: str,  # noqa: F811
    env: Env,
) -> None:
    first = script_model(*_script(crash_at=3))
    with postgres_checkpointer(pg_url) as saver, pytest.raises(Killed):
        _investigator(env, first, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)

    second = script_model(cite_last_artifact(), ai(text="Done: orders are present."))
    with postgres_checkpointer(pg_url) as saver:  # another connection: another process
        result = _investigator(env, second, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
    assert len(second.seen) == 2 and result.steps == 4
    assert result.tokens_used == 4 * CALL_TOKENS and len(result.findings) == 1

    # the finished checkpoint is served without a model call
    again = script_model()
    with postgres_checkpointer(pg_url) as saver:
        replay = _investigator(env, again, saver).run("Why?", run_id=RUN, agent_run_id=AGENT)
        assert again.seen == [] and replay.model_dump() == result.model_dump()
        # a process that lost its scratch ledger cannot use the checkpoint: it is dropped
        fresh = script_model(ai(text="from scratch"))
        restarted = _investigator(
            Env(env.tmp_path / "x"), fresh, saver, ledger=InMemoryFindingsLedger()
        ).run("Why?", run_id=RUN, agent_run_id=AGENT)
    assert restarted.steps == 1 and restarted.findings == []
