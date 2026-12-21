"""PIPELINE_PLAN_CRITIQUE through the real graph: scripted planner / critic / Text-to-SQL, an
in-memory sqlite connector. Flag off changes nothing; on, the plan is critiqued between Plan and
Execute, revised at most ROUNDS times, and a critic failure never stops the run."""

from __future__ import annotations

import json

import pytest

from dataworker.db.models import EventType
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning.replan import count_replans
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import RoutedChatModel, new_model, sql_reply

OBJECTIVE = "Which order statuses are most common and what do they bring in?"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
EVIDENCE = "most orders sit in delivered status, otherwise the claim is refuted"


def plan(*descriptions: str) -> str:
    body = {
        "hypotheses": [
            {"id": "h1", "statement": "Orders are concentrated in a few order statuses"}
        ],
        "steps": [
            {
                "id": f"s{i}",
                "hypothesis_id": "h1",
                "description": d,
                "tool_hint": "run_sql",
                "intent": "aggregate",
                "depends_on": [],
                "expected_evidence": EVIDENCE,
            }
            for i, d in enumerate(descriptions, 1)
        ],
    }
    return "```json\n" + json.dumps(body) + "\n```"


GOOD = plan("Count orders per status", "Total order amount per status")
DUPLICATED = plan("Count orders per status", "Count orders per status")
OK = json.dumps({"issues": [], "verdict": "ok"})
REVISE = json.dumps(
    {
        "issues": [
            {"kind": "other", "ref": "r1.s1", "severity": "medium", "suggestion": "use amounts"}
        ],
        "verdict": "revise",
    }
)
OFF = PipelineConfig(llm_max_concurrency=0)
ON = PipelineConfig(plan_critique=True, llm_max_concurrency=0)


def events(pipe, kind: str):
    return [e.payload for e in pipe.sink.list_events(RUN_ID) if e.payload.get("kind") == kind]


def shape(pipe, *, drop_critic: bool = False):
    """What an event stream is made of, without ids, times or token counts."""
    out = []
    for e in pipe.sink.list_events(RUN_ID):
        if drop_critic and (e.payload.get("kind") == "plan_critique" or e.node == "plan_critic"):
            continue
        out.append((e.event_type, e.node, e.payload.get("kind"), e.payload.get("tool")))
    return out


def sqls() -> list[str]:
    return [sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)]


def run(make_pipeline, model: RoutedChatModel, config: PipelineConfig | None = None):
    pipe = make_pipeline(model, **({"config": config} if config else {}))
    return pipe, pipe.run(OBJECTIVE)


def test_flag_is_off_by_default_and_rounds_default_to_one() -> None:
    cfg = PipelineConfig()
    assert cfg.plan_critique is False and cfg.plan_critique_rounds == 1


def test_flag_off_matches_the_unconfigured_pipeline(make_pipeline) -> None:
    base = new_model(plan=[GOOD], generate=sqls())
    p0, r0 = run(make_pipeline, base, OFF)
    off = new_model(plan=[GOOD], generate=sqls(), plan_critic=[OK])
    p1, r1 = run(make_pipeline, off, PipelineConfig(plan_critique=False, llm_max_concurrency=0))
    assert r0.status == r1.status == "succeeded"
    assert shape(p0) == shape(p1)
    assert "plan_critic" not in off.seen and not events(p1, "plan_critique")
    assert len(p1.plan_repo.list_revisions(RUN_ID)) == 1


def test_clean_plan_flag_on_adds_only_the_critique_event_and_call(make_pipeline) -> None:
    p0, _ = run(make_pipeline, new_model(plan=[GOOD], generate=sqls()), OFF)
    model = new_model(plan=[GOOD], generate=sqls(), plan_critic=[OK])
    p1, r1 = run(make_pipeline, model, ON)
    assert r1.status == "succeeded"
    assert model.seen[:2] == ["plan", "plan_critic"]
    ev = events(p1, "plan_critique")
    assert [(e["round"], e["verdict"], e["rev"], e["critic"]) for e in ev] == [(1, "ok", 1, "ok")]
    assert shape(p1, drop_critic=True) == shape(p0)  # same events as today, plus the critique
    assert len(p1.plan_repo.list_revisions(RUN_ID)) == 1


def test_revise_changes_the_plan_revision_and_the_run_executes_the_new_plan(
    make_pipeline,
) -> None:
    model = new_model(plan=[DUPLICATED, GOOD], generate=sqls(), plan_critic=[OK])
    pipe, result = run(make_pipeline, model, ON)
    assert result.status == "succeeded"
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None and tree.rev == 2
    assert [s.status.value for s in tree.steps] == ["done", "done"]
    assert [
        c.payload["step_id"]
        for c in pipe.sink.list_events(RUN_ID)
        if c.event_type is EventType.TOOL_CALL and c.node == "execute"
    ] == ["r2.s1", "r2.s2"]
    trig = events(pipe, "replan_triggered")
    assert [t["trigger"] for t in trig] == ["plan_critique"] and trig[0]["from_rev"] == 1
    assert [e["rev"] for e in events(pipe, "plan_saved")] == [1, 2]
    prompt = [p for r, p in model.prompts if r == "plan"][1]
    assert "Trigger: plan_critique." in prompt and "duplicate_step" in prompt
    revs = pipe.plan_repo.list_revisions(RUN_ID)
    assert revs[1].reason is not None and revs[1].reason.startswith("Trigger: plan_critique")
    # not an execution replan: the replan budget is untouched
    assert count_replans(revs) == 0
    assert not events(pipe, "replan_blocked")


def test_the_llm_critic_can_ask_for_a_revision_of_a_clean_plan(make_pipeline) -> None:
    model = new_model(plan=[GOOD, GOOD], generate=sqls(), plan_critic=[REVISE])
    pipe, result = run(make_pipeline, model, ON)
    assert result.status == "succeeded"
    assert pipe.plan_repo.get_current(RUN_ID).rev == 2  # type: ignore[union-attr]
    assert "use amounts" in [p for r, p in model.prompts if r == "plan"][1]


@pytest.mark.parametrize("rounds", [1, 2])
def test_rounds_cap_holds(make_pipeline, rounds: int) -> None:
    model = new_model(
        plan=[DUPLICATED] * 4, generate=[sql_reply(COUNT_SQL)] * 4, plan_critic=[OK] * 4
    )
    cfg = PipelineConfig(plan_critique=True, plan_critique_rounds=rounds, llm_max_concurrency=0)
    pipe, result = run(make_pipeline, model, cfg)
    assert result.status in ("succeeded", "partial"), result.errors
    assert model.seen.count("plan") == 1 + rounds  # the first plan, then one per round
    assert model.seen.count("plan_critic") == rounds
    assert len(events(pipe, "plan_critique")) == rounds
    assert len(pipe.plan_repo.list_revisions(RUN_ID)) == 1 + rounds


@pytest.mark.parametrize("critic_reply", ["I cannot say.", None])
def test_critic_failure_continues_the_run(make_pipeline, critic_reply: str | None) -> None:
    # None: the script is empty, so the fake raises inside the model call
    replies = [critic_reply] if critic_reply else []
    model = new_model(plan=[GOOD], generate=sqls(), plan_critic=replies)
    pipe, result = run(make_pipeline, model, ON)
    assert result.status == "succeeded" and result.report_kind == "full"
    ev = events(pipe, "plan_critique")
    assert len(ev) == 1 and ev[0]["critic"] == "error" and ev[0]["verdict"] == "ok"
    assert pipe.plan_repo.get_current(RUN_ID).rev == 1  # type: ignore[union-attr]


def test_planner_failure_while_revising_keeps_the_first_plan(make_pipeline) -> None:
    model = new_model(plan=[DUPLICATED, "nope", "still nope"], generate=[sql_reply(COUNT_SQL)] * 2)
    pipe, result = run(make_pipeline, model, ON)
    assert result.status in ("succeeded", "partial"), result.errors
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None and tree.rev == 1
    verdicts = [e["verdict"] for e in events(pipe, "plan_critique")]
    assert verdicts[0] == "revise" and verdicts[-1] == "revise_failed"


def test_critique_tokens_are_counted_by_the_plan_node(make_pipeline) -> None:
    model = new_model(plan=[DUPLICATED, GOOD], generate=sqls(), plan_critic=[OK])
    pipe, _ = run(make_pipeline, model, ON)
    calls = [e for e in pipe.sink.list_events(RUN_ID) if e.event_type is EventType.LLM_CALL]
    assert {e.node for e in calls} >= {"plan", "plan_critic"}


def test_critic_sees_every_table_not_a_clipped_ddl(make_pipeline) -> None:
    """The critic once saw the first 4000 characters of the full DDL and reported a table that
    was cut off as missing: it now gets the one-line-per-table list."""
    model = new_model(plan=[GOOD], generate=sqls(), plan_critic=[OK])
    run(make_pipeline, model, ON)
    [user] = [p for r, p in model.prompts if r == "plan_critic"]
    summary = user.split("<schema_summary>")[1].split("</schema_summary>")[0]
    assert "orders(" in summary and "CREATE TABLE" not in summary
