"""The verifier's memory veto: a claim resting on a memory must be reproduced by a fresh check."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from dataworker.agents import InMemoryAgentRunRepository
from dataworker.db.models import AgentRole, AgentStatus
from dataworker.events import InMemoryEventSink
from dataworker.memory import (
    InMemoryMemoryStore,
    MemoryKind,
    MemoryManager,
    MemoryStatus,
    StaticEvidenceChecker,
)
from dataworker.orchestrator import FindingRef, Verdict
from dataworker.verification.agent import ValueDifference, VerifierVerdict
from dataworker.verification.memory_veto import (
    EVENT_KIND_DEPRECATION,
    MEMORY_VETO,
    apply_memory_veto,
    propose_deprecation,
    should_veto,
)
from tests.memory.helpers import cand, ctx, known
from tests.verification.test_agent import StubVerifier, _node_with, _verdict
from tests.verification.test_node import RUN
from tests.verification.test_node import Env as NodeEnv

WS = "ws-veto"


def _add_memory_finding(env: NodeEnv, memory_ids: list[str]) -> str:
    base = env.add("There were 5 orders", {"n": [5]})
    src = env.ledger.get(RUN, base)
    assert src is not None
    fid = "f-mem"
    env.ledger.add(src.model_copy(update={"id": fid, "memory_ids": memory_ids}))
    env.refs.append(FindingRef(id=fid, claim=src.claim))
    return fid


def _contradiction(stop: str = "completed") -> VerifierVerdict:
    diff = ValueDifference(claimed_text="12", claimed=12.0, nearest_label="n", rederived=5.0)
    return VerifierVerdict(
        verdict="contradicted",
        reasons=["r"],
        stop=stop,  # type: ignore[arg-type]
        differences=[diff],
    )


@pytest.mark.parametrize(
    ("kind", "stop", "veto"),
    [
        ("confirmed", "completed", False),
        ("contradicted", "completed", True),
        ("inconclusive", "completed", False),  # not reproduced in part is no evidence against it
        ("inconclusive", "timeout", False),
        ("inconclusive", "budget", False),
        ("inconclusive", "error", False),
        ("contradicted", "timeout", False),
    ],
)
def test_veto_needs_a_completed_clean_contradiction(kind: str, stop: str, veto: bool) -> None:
    v = (
        _contradiction(stop)
        if kind == "contradicted"
        else VerifierVerdict(
            verdict=kind,  # type: ignore[arg-type]
            reasons=["r"],
            stop=stop,  # type: ignore[arg-type]
        )
    )
    assert should_veto(["m1"], v) is veto
    assert should_veto([], v) is False  # no memory behind the claim: not this rule's business
    out = apply_memory_veto(["m1"], v)
    if veto:
        assert out.verdict == "contradicted" and out.memory_veto
        assert out.reasons[0].startswith(MEMORY_VETO) and "m1" in out.reasons[0]
        assert out.reasons[1:] == ["r"]
    else:
        assert out is v


def test_a_contradiction_without_any_difference_is_not_clean() -> None:
    assert should_veto(["m1"], _verdict("contradicted")) is False
    no_value = ValueDifference(claimed_text="12", claimed=12.0)
    v = VerifierVerdict(verdict="contradicted", reasons=["r"], differences=[no_value])
    assert should_veto(["m1"], v) is False


def test_veto_never_upgrades() -> None:
    v = _contradiction()
    assert apply_memory_veto(["m1"], v).verdict == "contradicted"
    c = _verdict("confirmed")
    assert apply_memory_veto(["m1"], c) is c


def test_finding_without_memory_is_untouched(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    env.add("There were 5 orders", {"n": [5]})
    res = _node_with(env, StubVerifier(_verdict("inconclusive")))(env.state())
    assert res.verdict is Verdict.PASS
    assert not [e for e in env.sink.list_events(RUN) if e.node == "verifier.memory"]


def test_memory_derived_claim_cleanly_contradicted_gets_a_veto_event(
    tmp_path: Path,
) -> None:
    env = NodeEnv(tmp_path)
    fid = _add_memory_finding(env, ["mem_1", "mem_2"])
    seen: list[Any] = []
    repo = InMemoryAgentRunRepository()
    res = _node_with(env, StubVerifier(_contradiction()), agents=repo, on_verified=seen.append)(
        env.state()
    )
    mem = next(s for s in seen if s.finding_id == fid)
    assert mem.contradicted and mem.verifier is not None and mem.verifier.memory_veto
    assert res.verdict is Verdict.REPLAN
    assert any("memory_veto" in e for e in res.errors)
    [ver] = [
        e
        for e in env.sink.list_events(RUN)
        if e.node == "verifier" and e.payload["finding_id"] == fid
    ]
    assert ver.payload["verdict"] == "contradicted" and ver.payload["memory_veto"] is True
    deps = [e for e in env.sink.list_events(RUN) if e.node == "verifier.memory"]
    assert {e.payload["memory_id"] for e in deps} == {"mem_1", "mem_2"}
    assert all(
        e.payload["kind"] == EVENT_KIND_DEPRECATION
        and e.payload["finding_id"] == fid
        and e.payload["reason"] == MEMORY_VETO
        for e in deps
    )
    vetoed = [
        r
        for r in repo.list(RUN)
        if r.role is AgentRole.VERIFIER and "memory_veto" in (r.result_summary or "")
    ]
    assert len(vetoed) == 1 and vetoed[0].status is AgentStatus.SUCCEEDED  # the row says why


def test_an_inconclusive_verifier_never_records_feedback_or_a_deprecation(
    tmp_path: Path,
) -> None:
    env = NodeEnv(tmp_path)
    _add_memory_finding(env, ["mem_1"])
    mgr = MagicMock()
    seen: list[Any] = []
    v = VerifierVerdict(
        verdict="inconclusive", reasons=["some claimed numbers were not reproduced"]
    )
    res = _node_with(
        env, StubVerifier(v), on_verified=seen.append, memory=mgr, memory_workspace_id=WS
    )(env.state())
    assert res.verdict is Verdict.PASS
    assert not any(s.contradicted for s in seen)
    assert not [e for e in env.sink.list_events(RUN) if e.node == "verifier.memory"]
    mgr.record_negative_feedback.assert_not_called()


def test_a_confirmed_memory_claim_passes_without_a_deprecation(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    _add_memory_finding(env, ["mem_1"])
    res = _node_with(env, StubVerifier(_verdict("confirmed")))(env.state())
    assert res.verdict is Verdict.PASS
    assert not [e for e in env.sink.list_events(RUN) if e.node == "verifier.memory"]


def test_a_verifier_that_did_not_finish_does_not_veto(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    _add_memory_finding(env, ["mem_1"])
    timed_out = VerifierVerdict(verdict="inconclusive", reasons=["slow"], stop="timeout")
    res = _node_with(env, StubVerifier(timed_out))(env.state())
    assert res.verdict is Verdict.PASS


def test_deprecation_goes_through_the_manager_which_decides_when_to_retire(
    tmp_path: Path,
) -> None:
    evidence = StaticEvidenceChecker()
    known(evidence)
    sink = InMemoryEventSink()
    mgr = MemoryManager(InMemoryMemoryStore(), evidence=evidence, sink=sink)
    d = mgr.propose(cand(WS, kind=MemoryKind.DATA_QUIRK, key="quirk_a"), ctx(WS))
    assert d.memory_id is not None
    mgr.approve(WS, d.memory_id, actor="alice")
    done = propose_deprecation(
        [d.memory_id, d.memory_id],
        run_id="run_9",
        finding_id="f-1",
        sink=sink,
        manager=mgr,
        workspace_id=WS,
    )
    assert done == [d.memory_id]  # once per memory
    row = mgr.get(WS, d.memory_id, actor="alice")
    assert row.structured.get("negative_feedback") == 1
    assert row.status is MemoryStatus.APPROVED  # one rejection is not enough to retire it
    [ev] = [e for e in sink.list_events("run_9") if e.payload.get("kind") == EVENT_KIND_DEPRECATION]
    assert ev.payload["memory_id"] == d.memory_id and "content" not in ev.payload
    assert ev.payload["feedback_recorded"] is True  # Reflect must not count this veto again
    # repeated vetoes reach the manager's threshold and it retires the memory itself
    for i in range(5):
        propose_deprecation(
            [d.memory_id], run_id="run_9", finding_id=f"f-{i}", manager=mgr, workspace_id=WS
        )
    assert mgr.get(WS, d.memory_id, actor="alice").status is MemoryStatus.STALE


def test_one_run_casts_one_negative_vote_per_memory() -> None:
    """Findings of one run share their data: three of them must not retire an approved memory."""
    evidence = StaticEvidenceChecker()
    known(evidence)
    sink = InMemoryEventSink()
    mgr = MemoryManager(InMemoryMemoryStore(), evidence=evidence, sink=sink)
    d = mgr.propose(cand(WS, kind=MemoryKind.DATA_QUIRK, key="quirk_one_vote"), ctx(WS))
    assert d.memory_id is not None
    mgr.approve(WS, d.memory_id, actor="alice")
    for i in range(5):
        propose_deprecation(
            [d.memory_id],
            run_id="run_votes",
            finding_id=f"f-{i}",
            sink=sink,
            manager=mgr,
            workspace_id=WS,
        )
    row = mgr.get(WS, d.memory_id, actor="alice")
    assert row.structured.get("negative_feedback") == 1
    assert row.status is MemoryStatus.APPROVED
    evs = [
        e for e in sink.list_events("run_votes") if e.payload.get("kind") == EVENT_KIND_DEPRECATION
    ]
    assert len(evs) == 5  # every veto stays on record
    assert sum(bool(e.payload.get("feedback_recorded")) for e in evs) == 1
    # a second run is a second vote
    propose_deprecation(
        [d.memory_id], run_id="run_other", finding_id="f-0", sink=sink, manager=mgr, workspace_id=WS
    )
    assert mgr.get(WS, d.memory_id, actor="alice").structured.get("negative_feedback") == 2


def test_veto_event_without_a_manager_does_not_claim_feedback() -> None:
    sink = InMemoryEventSink()
    propose_deprecation(["m1"], run_id="r", finding_id="f", sink=sink)
    [ev] = [e for e in sink.list_events("r") if e.payload.get("kind") == EVENT_KIND_DEPRECATION]
    assert "feedback_recorded" not in ev.payload


def test_deprecation_never_raises_for_unknown_memories() -> None:
    mgr = MemoryManager(InMemoryMemoryStore())
    assert propose_deprecation(
        ["ghost"], run_id="r", finding_id="f", manager=mgr, workspace_id=WS
    ) == ["ghost"]


def test_verifier_prompt_still_has_no_path_for_memory() -> None:
    from dataworker.verification.agent import VerifierInput

    assert "memory" not in " ".join(VerifierInput.model_fields)
