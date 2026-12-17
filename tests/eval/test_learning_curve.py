"""Learning-curve harness on fake tasks and a fake (rule-based) solver: no model, no network.

The fake solver's behaviour per memory kind served to it:
- no memory shown: 2 failed repair attempts, 100 tokens
- any memory shown: 0 repairs, 60 tokens
- b1 is correct only when a query_pattern memory was shown
- b2 is correct only when no caveat was shown (a harmful memory)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from dataworker.connectors import ColumnInfo, QueryResult
from dataworker.db.models import EventType
from dataworker.eval.learning_curve import (
    RUNG_KINDS,
    KindScopedManager,
    MemoryRung,
    RungRuntime,
    learning_curve,
    render_markdown,
    run_learning_curve,
    run_rung,
)
from dataworker.eval.solvers import DirectAnswer, Solver, SolverOutput
from dataworker.eval.tasks import GoldTask, load_tasks
from dataworker.events import InMemoryEventSink
from dataworker.memory import InMemoryMemoryStore, MemoryManager, MemoryStatus
from dataworker.memory.models import MemoryKind
from tests.connectors.fake import FakeConnector
from tests.memory.fakes import approved

WS = "ws_eval"
BASE = next(t for t in load_tasks() if t.id == "t01_delivered_order_count")  # scalar 96478
Q = "How many delivered orders per month?"


def task(id_: str) -> GoldTask:
    return BASE.model_copy(update={"id": id_, "question": Q})


TRAIN = [task("a1"), task("a2")]
HELD = [task("b1"), task("b2")]


class _Connector(FakeConnector):
    def execute_query(self, sql: str, **kw: Any) -> QueryResult:  # never reached: direct answers
        return QueryResult(
            columns=[ColumnInfo(name="n", data_type="x")],
            rows=[],
            row_count=0,
            truncated=False,
            elapsed_ms=1,
            query_id="q",
        )


@dataclass
class FakeSolver:
    env: FakeEnv
    learn: bool
    name: str = "fake"

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput:
        e = self.env
        shown = []
        if e.manager is not None:
            shown = e.manager.retrieve(WS, task.question, run_id=run_id, k=10)
        kinds = {r.memory.kind for r in shown}
        for _ in range(0 if shown else 2):
            e.sink.emit(
                run_id,
                EventType.TOOL_RESULT,
                node="repair",
                payload={"kind": "repair_attempt", "outcome": "failed"},
            )
        e.sink.emit(
            run_id,
            EventType.TOOL_RESULT,
            node="repair",
            payload={"kind": "repair_attempt", "outcome": "success"},
        )
        if task.id == "b1":
            ok = MemoryKind.QUERY_PATTERN in kinds
        elif task.id == "b2":
            ok = MemoryKind.CAVEAT not in kinds
        else:
            ok = True
        if (self.learn or e.leak) and e.store is not None:
            e.write_candidates(run_id)
        value = 96478 if ok else 1
        return SolverOutput(
            answer=DirectAnswer(columns=["n"], rows=[[value]]),
            llm_calls=1,
            input_tokens=60 if shown else 100,
            output_tokens=0,
        )


@dataclass
class FakeEnv:
    with_caveat: bool = True
    leak: bool = False  # the held-out solver writes memory (a bug the harness must report)
    sink: InMemoryEventSink = field(default_factory=InMemoryEventSink)
    store: InMemoryMemoryStore | None = None
    manager: MemoryManager | None = None
    opened: list[MemoryRung] = field(default_factory=list)
    _n: int = 0

    def write_candidates(self, run_id: str) -> None:
        assert self.store is not None
        kinds = [MemoryKind.DATA_QUIRK, MemoryKind.QUERY_PATTERN]
        if self.with_caveat:
            kinds.append(MemoryKind.CAVEAT)
        for kind in kinds:
            self._n += 1
            m = approved(
                f"mem_{self._n}",
                f"k{self._n}",
                "delivered orders per month use order_status delivered",
                kind=kind,
                status=MemoryStatus.CANDIDATE,
            ).model_copy(update={"workspace_id": WS, "source_run_id": run_id})
            self.store.insert(m)

    def promote(self, run_id: str) -> int:
        assert self.store is not None and self.manager is not None
        rows = self.store.list(WS, statuses=[MemoryStatus.CANDIDATE])
        mine = [m for m in rows if m.source_run_id == run_id]
        for m in mine:
            self.manager.approve(WS, m.id, actor="reviewer")
        return len(mine)

    def open(self, rung: MemoryRung) -> RungRuntime:
        self.opened.append(rung)
        env = FakeEnv(with_caveat=self.with_caveat, leak=self.leak, sink=InMemoryEventSink())
        if rung is not MemoryRung.NONE:
            env.store = InMemoryMemoryStore()
            inner = MemoryManager(env.store, sink=env.sink)
            env.manager = KindScopedManager(inner, RUNG_KINDS[rung])
        solvers: dict[bool, Solver] = {
            True: FakeSolver(env, True),
            False: FakeSolver(env, False),
        }
        return RungRuntime(
            solver_for=lambda learn: solvers[learn],
            sink=env.sink,
            connector=_Connector(),
            manager=env.manager,
            workspace_id=WS,
            promote=env.promote if env.manager else None,
        )


def by_rung(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["rung"]: m for m in summary["rungs"]}


def test_rungs_serve_nested_kinds() -> None:
    k = RUNG_KINDS
    assert k[MemoryRung.NONE] == frozenset()
    assert k[MemoryRung.SEMANTIC] < k[MemoryRung.LESSONS] < k[MemoryRung.EPISODIC]
    assert MemoryKind.CAVEAT in k[MemoryRung.LESSONS]
    assert MemoryKind.QUERY_PATTERN not in k[MemoryRung.LESSONS]
    assert MemoryKind.QUERY_PATTERN in k[MemoryRung.EPISODIC]


def test_kind_scoped_manager_narrows_retrieval_only() -> None:
    store = InMemoryMemoryStore()
    inner = MemoryManager(store)
    for i, kind in enumerate((MemoryKind.DATA_QUIRK, MemoryKind.QUERY_PATTERN)):
        store.insert(approved(f"m{i}", f"k{i}", "delivered orders status", kind=kind))
    scoped = KindScopedManager(inner, {MemoryKind.DATA_QUIRK})
    got = scoped.retrieve("ws_test", "delivered orders")
    assert {r.memory.kind for r in got} == {MemoryKind.DATA_QUIRK}
    assert scoped.retrieve("ws_test", "delivered orders", kinds={MemoryKind.QUERY_PATTERN}) == []
    assert len(inner.retrieve("ws_test", "delivered orders")) == 2  # the inner one is untouched


def test_full_ablation_metrics_and_paired_comparison() -> None:
    s = run_learning_curve(FakeEnv(), TRAIN, HELD)
    m = by_rung(s)
    assert list(m) == ["none", "semantic", "semantic+lessons", "semantic+lessons+episodic"]
    none, sem, les, epi = (m[k] for k in m)

    assert none["accuracy"] == 0.5 and none["success_lift"] is None
    assert none["mean_repair_attempts"] == 2.0 and none["memory_hit_rate"] == 0.0
    assert none["mean_tokens"] == 100

    assert sem["memory_hit_rate"] == 1.0 and sem["success_lift"] == 0.0
    assert sem["repair_attempts_saved"] == 4 and sem["token_delta"] == -40
    assert sem["harmful_memory_rate"] == 0.0

    assert les["accuracy"] == 0.0 and les["success_lift"] == -0.5  # the caveat breaks b2
    assert les["harmful_runs"] == 1 and les["harmful_memory_rate"] == 0.5

    assert epi["accuracy"] == 0.5 and epi["harmful_runs"] == 1  # b1 fixed, b2 still broken
    # every approved train memory (3 per run x 2 runs) and no held-out writes
    assert sem["memories_approved"] == 6 and none["memories_approved"] == 0
    assert all(r["held_out_memory_writes"] == 0 for r in m.values())


def test_positive_lift_without_the_harmful_memory() -> None:
    s = run_learning_curve(
        FakeEnv(with_caveat=False),
        TRAIN,
        HELD,
        rungs=[MemoryRung.SEMANTIC, MemoryRung.EPISODIC],
    )
    m = by_rung(s)
    assert list(m) == ["none", "semantic", "semantic+lessons+episodic"]
    epi = m["semantic+lessons+episodic"]
    assert epi["accuracy"] == 1.0 and epi["success_lift"] == 0.5
    assert epi["harmful_memory_rate"] == 0.0


def test_train_runs_sequentially_so_memory_accumulates() -> None:
    env = FakeEnv(with_caveat=False)
    res = run_rung(MemoryRung.EPISODIC, env, TRAIN, HELD)
    first, second = res.train
    assert not first.used_memory  # nothing learned yet
    assert second.used_memory  # a1's approved memories reached a2
    curve = learning_curve(res.train)
    assert [c["task_id"] for c in curve] == ["a1", "a2"]
    assert [c["memories_used"] > 0 for c in curve] == [False, True]
    assert curve[1]["repair_attempts"] == 0 and curve[0]["repair_attempts"] == 2


def test_none_rung_skips_training() -> None:
    res = run_rung(MemoryRung.NONE, FakeEnv(), TRAIN, HELD)
    assert res.train == [] and len(res.held_out) == 2


def test_held_out_writes_are_reported() -> None:
    res = run_rung(MemoryRung.SEMANTIC, FakeEnv(leak=True), TRAIN, HELD)
    assert res.held_out_memory_writes > 0


def test_overlapping_train_and_held_out_is_refused() -> None:
    with pytest.raises(ValueError, match="overlap"):
        run_rung(MemoryRung.NONE, FakeEnv(), TRAIN, [TRAIN[0]])


def test_markdown_lists_every_rung() -> None:
    md = render_markdown(run_learning_curve(FakeEnv(), TRAIN, HELD))
    for r in MemoryRung:
        assert f"| {r.value} |" in md
    assert "success lift" in md
