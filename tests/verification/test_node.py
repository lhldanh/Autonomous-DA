from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore, Provenance
from dataworker.investigator.ledger import Finding, InMemoryFindingsLedger
from dataworker.orchestrator import (
    BudgetConfig,
    FindingRef,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Phase,
    Verdict,
    build_graph,
    get_graph_state,
)
from dataworker.verification import (
    FindingVerification,
    LlmCritic,
    decide_verdict,
    make_verify_node,
)
from dataworker.verification.node import EVENT_KIND_VERIFICATION
from tests.llm.conftest import ScriptedChatModel
from tests.verification.helpers import finding

RUN = "run-1"


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.store = LocalArtifactStore(tmp_path)
        self.ledger = InMemoryFindingsLedger()
        self.sink = InMemoryEventSink()
        self.refs: list[FindingRef] = []
        self.n = 0

    def add(self, claim: str, table: dict[str, list[Any]], sql: str = "SELECT 1") -> str:
        self.n += 1
        prov = Provenance(
            normalized_sql=sql,
            original_sql_sha256="0" * 64,
            connector_kind="files",
            dialect="spark",
            tables=[],
            columns=list(table),
            started_at="2026-01-01T00:00:00+00:00",
            elapsed_ms=1,
            row_count=len(next(iter(table.values()))),
            row_cap=1000,
            truncated=False,
            limit_enforced=None,
            executor_version="1",
            query_id=f"q{self.n}",
        )
        aid = self.store.put(pl.DataFrame(table), prov).artifact_id
        fid = f"f-{self.n}"
        self.ledger.add(
            Finding(
                id=fid,
                run_id=RUN,
                claim=claim,
                evidence_artifact_ids=[aid],
                confidence="medium",
                agent="inv",
                phase="execute",
            )
        )
        self.refs.append(FindingRef(id=fid, claim=claim))
        return fid

    def state(self) -> GraphState:
        return GraphState(objective="How many orders?", findings=list(self.refs))

    def node(self, **kw: Any):
        return make_verify_node(
            run_id=RUN, ledger=self.ledger, store=self.store, sink=self.sink, **kw
        )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_pass_verdict_and_event(env: Env) -> None:
    fid = env.add("There were 5 orders", {"n": [5]})
    res = env.node()(env.state())
    assert res.verdict is Verdict.PASS and res.errors == [] and res.tokens_used == 0
    (ev,) = env.sink.list_events(RUN)
    assert ev.event_type is EventType.TOOL_RESULT and ev.node == "verify"
    assert ev.payload["kind"] == EVENT_KIND_VERIFICATION and ev.payload["finding_id"] == fid
    assert ev.payload["severity"] == "info" and "critic" not in ev.payload


def test_warnings_pass_but_are_in_the_event(env: Env) -> None:
    env.add("Revenue per state was 5", {"n": [5]})
    res = env.node()(env.state())
    assert res.verdict is Verdict.PASS
    (ev,) = env.sink.list_events(RUN)
    assert ev.payload["severity"] == "warn" and ev.payload["l1"][0]["name"] == "row_count"


def test_real_run_per_state_late_share_is_not_rejected(env: Env) -> None:
    # b1_3: a per-state late share summed to 282% and sent the run into retry rounds
    env.add(
        "AL had the highest late share, 23.9% (95 of 397 delivered orders)",
        {
            "state": ["AL", "MA", "PI"],
            "orders": [397, 717, 476],
            "late_orders": [95, 141, 76],
            "late_share": [23.9, 19.7, 16.0],
        },
    )
    assert env.node()(env.state()).verdict is Verdict.PASS


def test_ambiguous_share_sum_is_a_warning_and_never_a_retry(env: Env) -> None:
    env.add(
        "Shares were 70% and 60%",
        {"state": ["SP", "RJ"], "year": ["2017", "2017"], "share": [70.0, 60.0]},
    )
    res = env.node()(env.state())
    assert res.verdict is Verdict.PASS
    (ev,) = env.sink.list_events(RUN)
    assert ev.payload["severity"] == "warn"


def test_fixable_failure_retries_execute(env: Env) -> None:
    env.add("There were 9,500 orders", {"n": [9406]})  # claimed number not in the artifact
    res = env.node()(env.state())
    assert res.verdict is Verdict.RETRY_EXECUTE
    assert "claim_number" in res.errors[0] and res.errors[0].startswith("finding f-1")


def test_empty_result_retries_execute(env: Env) -> None:
    env.add("There were 5 orders", {"n": []})
    assert env.node()(env.state()).verdict is Verdict.RETRY_EXECUTE


def test_fan_out_replans(env: Env) -> None:
    env.add(
        "9,406 delivered orders had a 1-star review",
        {"n_rows": [9406], "n_distinct_orders": [9381]},
    )
    res = env.node()(env.state())
    assert res.verdict is Verdict.REPLAN and "fan-out" in res.errors[0]


def test_replan_dominates_retry(env: Env) -> None:
    env.add("There were 9,500 orders", {"n": [9406]})
    env.add("9,406 orders", {"n_rows": [9406], "n_distinct_orders": [9381]})
    assert env.node()(env.state()).verdict is Verdict.REPLAN


def test_no_findings_retries_execute(env: Env) -> None:
    res = env.node()(GraphState(objective="x"))
    assert res.verdict is Verdict.RETRY_EXECUTE and "no findings" in res.errors[0]


def test_finding_missing_from_ledger(env: Env) -> None:
    state = GraphState(findings=[FindingRef(id="f-nope", claim="x is 5")])
    res = env.node()(state)
    assert res.verdict is Verdict.RETRY_EXECUTE and "not in the ledger" in res.errors[0]


def test_missing_artifact_retries(env: Env) -> None:
    env.ledger.add(finding("x is 5", ["art-gone"], "f-9").model_copy(update={"run_id": RUN}))
    state = GraphState(findings=[FindingRef(id="f-9", claim="x is 5")])
    assert env.node()(state).verdict is Verdict.RETRY_EXECUTE


# ------------------------------------------------------------------------------ with L2


def critic(*script: str) -> LlmCritic:
    return LlmCritic(ScriptedChatModel(script=list(script), calls=[]))


def verdict_json(kind: str) -> str:
    return json.dumps({"verdict": kind, "reasons": [f"{kind} because"]})


def test_critic_supported_passes_and_tokens_are_charged(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    res = env.node(critic=critic(verdict_json("supported")))(env.state())
    assert res.verdict is Verdict.PASS and res.tokens_used == 15
    assert env.sink.list_events(RUN)[0].payload["critic"]["verdict"] == "supported"


def test_critic_unsupported_replans(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    res = env.node(critic=critic(verdict_json("unsupported")))(env.state())
    assert res.verdict is Verdict.REPLAN and "critic" in res.errors[0]


def test_critic_uncertain_passes_with_warning(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    res = env.node(critic=critic(verdict_json("uncertain")))(env.state())
    assert res.verdict is Verdict.PASS
    assert env.sink.list_events(RUN)[0].payload["severity"] == "warn"


def test_critic_is_not_called_when_l1_fails_and_cannot_rescue_it(env: Env) -> None:
    env.add("There were 9,500 orders", {"n": [9406]})
    c = critic()  # empty script: any model call would raise IndexError
    res = env.node(critic=c)(env.state())
    assert res.verdict is Verdict.RETRY_EXECUTE and res.tokens_used == 0


def test_critic_outage_does_not_sink_the_run(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    res = env.node(critic=critic())(env.state())  # model raises
    assert res.verdict is Verdict.PASS and "critic failed" in res.errors[0]


def test_findings_are_judged_once_and_rejected_ones_are_superseded(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    env.add("There were 9,500 orders", {"n": [9406]})
    seen: list[FindingVerification] = []
    node = env.node(on_result=seen.append)
    assert node(env.state()).verdict is Verdict.RETRY_EXECUTE
    assert [v.finding_id for v in seen] == ["f-1", "f-2"]
    seen.clear()
    # the retry produced nothing new: the rejection still stands
    res = node(env.state())
    assert res.verdict is Verdict.RETRY_EXECUTE and "no new findings" in res.errors[0]
    assert seen == []
    # a corrected finding arrives; the rejected f-2 stays in state but no longer blocks
    env.add("There were 9,406 orders", {"n": [9406]})
    assert node(env.state()).verdict is Verdict.PASS
    assert [v.finding_id for v in seen] == ["f-3"]


def test_decide_verdict_empty() -> None:
    assert decide_verdict([]) is Verdict.RETRY_EXECUTE


def test_question_override(env: Env) -> None:
    env.add("There were 5 orders", {"n": [5]})
    m = ScriptedChatModel(script=[verdict_json("supported")], calls=[])
    seen: list[str] = []

    def q(state: GraphState) -> str:
        seen.append(state.objective)
        return "custom question"

    env.node(critic=LlmCritic(m), question=q)(env.state())
    assert seen == ["How many orders?"]


# ------------------------------------------------------------------ inside the real graph


def test_verify_node_drives_the_orchestrator_graph(env: Env) -> None:
    """A failing first execute loops back to execute, the second passes, then report."""
    calls = {"execute": 0}

    def execute(state: GraphState, /) -> NodeResult:
        calls["execute"] += 1
        if calls["execute"] == 1:
            env.add("There were 9,500 orders", {"n": [9406]}, sql="SELECT 1")
        else:
            env.add("There were 9,406 orders", {"n": [9406]}, sql="SELECT 2")
        return NodeResult(findings=[env.refs[-1]])

    nodes = OrchestratorNodes(
        execute=execute,
        verify=make_verify_node(run_id=RUN, ledger=env.ledger, store=env.store, sink=env.sink),
    )
    graph = build_graph(nodes, BudgetConfig())
    cfg: Any = {"configurable": {"thread_id": RUN}}
    graph.invoke({"objective": "How many orders?"}, cfg)
    final = get_graph_state(graph, RUN)
    phases = final.completed_phases
    assert calls["execute"] == 2 and Phase.REPORT in phases and Phase.PARTIAL not in phases
    assert phases.count(Phase.VERIFY) == 2 and final.verdict is Verdict.PASS
