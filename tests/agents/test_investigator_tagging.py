"""An investigator subgraph's events (nodes, LLM calls, gateway tool events) carry its agent run
id; the same run without an id behaves exactly as before."""

from __future__ import annotations

from dataworker.agents import (
    AgentRole,
    AgentStatus,
    InMemoryAgentRunRepository,
    InvestigatorBrief,
    agent_run_id,
    finish_from_result,
)
from dataworker.db import EventType
from tests.investigator.conftest import (
    RUN,
    SQL_ARGS,
    Env,
    ai,
    call,
    cite_last_artifact,
    script_model,
)


def _script():
    return script_model(
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(text="done"),
    )


def test_untagged_run_has_no_agent_ids(env: Env) -> None:
    env.investigator(_script()).run("Why?", run_id=RUN)
    events = env.sink.list_events(RUN)
    assert events and all(e.agent_run_id is None for e in events)


def test_subgraph_events_carry_the_agent_run_id(env: Env) -> None:
    repo = InMemoryAgentRunRepository()
    root = repo.create(RUN, AgentRole.ORCHESTRATOR, id=agent_run_id(RUN, None, "root"))
    env.sink.emit(RUN, EventType.NODE_START)
    kid = repo.create(
        RUN,
        AgentRole.INVESTIGATOR,
        id=agent_run_id(RUN, root.id, "h1"),
        parent_agent_run_id=root.id,
        brief=InvestigatorBrief(question="Why?").to_record(),
    )
    repo.start(kid.id)
    result = env.investigator(_script()).run("Why?", run_id=RUN, agent_run_id=kid.id)
    done = finish_from_result(repo, kid.id, result)

    assert done.status is AgentStatus.SUCCEEDED and done.findings_count == 1
    assert (done.usage.steps, done.usage.tokens) == (result.steps, result.tokens_used)
    tagged = env.sink.list_events(RUN, agent_run_id=kid.id)
    untagged = [e for e in env.sink.list_events(RUN) if e.agent_run_id is None]
    assert len(untagged) == 1  # only the orchestrator's own event above
    kinds = {e.event_type.value for e in tagged}
    assert {"node_start", "node_end", "llm_call", "tool_call", "tool_result"} <= kinds
    assert len(tagged) + len(untagged) == len(env.sink.list_events(RUN))
    assert [e.seq for e in env.sink.list_events(RUN)] == sorted(
        e.seq for e in env.sink.list_events(RUN)
    )
