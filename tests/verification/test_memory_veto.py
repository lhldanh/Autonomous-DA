"""The verifier's memory veto: a claim resting on a memory must be reproduced by a fresh check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from dataworker.verification.agent import VerifierVerdict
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


@pytest.mark.parametrize(
    ("kind", "stop", "veto"),
    [
        ("confirmed", "completed", False),
        ("contradicted", "completed", True),
        ("inconclusive", "completed", True),
        ("inconclusive", "timeout", False),  # no fresh check happened: no evidence either way
        ("inconclusive", "budget", False),
        ("inconclusive", "error", False),
    ],
)
def test_veto_needs_a_completed_fresh_check_that_did_not_confirm(
    kind: str, stop: str, veto: bool
) -> None:
    v = VerifierVerdict(verdict=kind, reasons=["r"], stop=stop)  # type: ignore[arg-type]
    assert should_veto(["m1"], v) is veto
    assert should_veto([], v) is False  # no memory behind the claim: not this rule's business
    out = apply_memory_veto(["m1"], v)
    if veto:
        assert out.verdict == "contradicted" and out.memory_veto
        assert out.reasons[0].startswith(MEMORY_VETO) and "m1" in out.reasons[0]
        assert out.reasons[1:] == ["r"]
    else:
        assert out is v


def test_veto_never_upgrades() -> None:
    v = _verdict("contradicted")
    assert apply_memory_veto(["m1"], v).verdict == "contradicted"
    c = _verdict("confirmed")
    assert apply_memory_veto(["m1"], c) is c


def test_finding_without_memory_is_untouched(tmp_path: Path) -> None:
    env = NodeEnv(tmp_path)
    env.add("There were 5 orders", {"n": [5]})
    res = _node_with(env, StubVerifier(_verdict("inconclusive")))(env.state())
    assert res.verdict is Verdict.PASS
    assert not [e for e in env.sink.list_events(RUN) if e.node == "verifier.memory"]


def test_memory_derived_claim_not_reproduced_is_contradicted_with_a_veto_event(
    tmp_path: Path,
) -> None:
    env = NodeEnv(tmp_path)
    fid = _add_memory_finding(env, ["mem_1", "mem_2"])
    seen: list[Any] = []
    repo = InMemoryAgentRunRepository()
    res = _node_with(
        env, StubVerifier(_verdict("inconclusive")), agents=repo, on_verified=seen.append
    )(env.state())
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
