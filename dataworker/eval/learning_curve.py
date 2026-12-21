"""Learning-curve eval: memory-train tasks vs held-out tasks, with a memory ablation (ADA-316).

Per ablation rung (`none`, `semantic`, `semantic+lessons`, `semantic+lessons+episodic`):

1. TRAIN (ADA-317): the memory-train tasks run one after another through the normal eval runner
   (`run_eval`, one run each, file order) with a solver that may write memory. After every run the
   environment's candidates from that run are approved (this stands in for the human review step),
   so memory accumulates and later train tasks can already use it. Skipped for `none`.
2. HELD-OUT (ADA-318): the held-out tasks run with a solver that must not write memory. The store
   is snapshotted before and after; any difference is reported as `held_out_memory_writes` (hit
   counters are not content and are ignored).
3. METRICS (ADA-319), per rung on the held-out tasks and paired against the `none` rung: success
   lift, tokens, repair attempts saved, memory hit rate, harmful-memory rate.
4. ABLATION (ADA-320): which memory kinds each rung serves (`RUNG_KINDS`).

Rungs map to memory kinds: semantic = metric definitions, schema facts, data quirks, user
preferences; lessons add caveats; episodic adds query patterns (what worked or was repaired
before). The environment applies the filter, `KindScopedManager` is the helper for that.

Everything is injected (`RungEnvironment`), so the harness runs offline on fakes; nothing here
calls a model. A repair attempt is a `repair_attempt` event with outcome other than `success`; a
memory is "used" when the run emitted `memory_used` (ADA-324).
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from dataworker.connectors import Connector
from dataworker.eval.runner import RunRecord, run_eval
from dataworker.eval.solvers import Solver, SolverOutput
from dataworker.eval.tasks import GoldTask
from dataworker.events import EventSink
from dataworker.memory import MemoryManager
from dataworker.memory.models import Memory, MemoryKind
from dataworker.memory.retrieval import RetrievedMemory

USED_KIND = "memory_used"
ATTEMPT_KIND = "repair_attempt"
SUCCESS_OUTCOME = "success"
EVAL_ACTOR = "eval_harness"


class MemoryRung(enum.StrEnum):
    NONE = "none"
    SEMANTIC = "semantic"
    LESSONS = "semantic+lessons"
    EPISODIC = "semantic+lessons+episodic"


_SEMANTIC = frozenset(
    {
        MemoryKind.METRIC_DEFINITION,
        MemoryKind.SCHEMA_FACT,
        MemoryKind.DATA_QUIRK,
        MemoryKind.USER_PREFERENCE,
    }
)
_LESSONS = _SEMANTIC | {MemoryKind.CAVEAT}
RUNG_KINDS: dict[MemoryRung, frozenset[MemoryKind]] = {
    MemoryRung.NONE: frozenset(),
    MemoryRung.SEMANTIC: _SEMANTIC,
    MemoryRung.LESSONS: frozenset(_LESSONS),
    MemoryRung.EPISODIC: frozenset(_LESSONS | {MemoryKind.QUERY_PATTERN}),
}
ALL_RUNGS: tuple[MemoryRung, ...] = tuple(MemoryRung)


class KindScopedManager(MemoryManager):
    """A `MemoryManager` that only ever serves `kinds` (what an ablation rung allows).

    It shares the inner manager's state (store, lock, sink, policy), so writes and reviews hit
    the same store; only `retrieve` is narrowed."""

    def __init__(self, inner: MemoryManager, kinds: Collection[MemoryKind]) -> None:
        self.__dict__.update(inner.__dict__)
        self._scoped_kinds = frozenset(kinds)

    def retrieve(
        self,
        workspace_id: str,
        query: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        **kw: Any,
    ) -> list[RetrievedMemory]:
        wanted = self._scoped_kinds if kinds is None else self._scoped_kinds & set(kinds)
        if not wanted:
            return []
        return super().retrieve(workspace_id, query, kinds=wanted, **kw)


@dataclass(slots=True)
class RungRuntime:
    """What the harness needs of one rung. `manager`/`workspace_id` are None for `none`."""

    solver_for: Callable[[bool], Solver]  # learn -> solver (False: must not write memory)
    sink: EventSink
    connector: Connector
    manager: MemoryManager | None = None
    workspace_id: str = ""
    # approve what the run just proposed (the human review stand-in); returns how many
    promote: Callable[[str], int] | None = None


class RungEnvironment(Protocol):
    def open(self, rung: MemoryRung) -> RungRuntime: ...


@dataclass(frozen=True, slots=True)
class RunTrace:
    record: RunRecord
    run_id: str
    memory_ids: tuple[str, ...]
    repair_attempts: int

    @property
    def used_memory(self) -> bool:
        return bool(self.memory_ids)

    @property
    def tokens(self) -> int:
        return self.record.input_tokens + self.record.output_tokens


@dataclass(slots=True)
class RungResult:
    rung: MemoryRung
    train: list[RunTrace] = field(default_factory=list)
    held_out: list[RunTrace] = field(default_factory=list)
    memories_approved: int = 0
    held_out_memory_writes: int = 0


class _Tap:
    """Wraps a solver and remembers the run id of each call (`run_one` makes the ids)."""

    def __init__(self, inner: Solver) -> None:
        self._inner = inner
        self.name = inner.name
        self.run_ids: list[str] = []

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput:
        self.run_ids.append(run_id)
        return self._inner.solve(task, run_id=run_id)


def _events_for(sink: EventSink, run_id: str) -> tuple[tuple[str, ...], int]:
    ids: list[str] = []
    repairs = 0
    for e in sink.list_events(run_id):
        kind = e.payload.get("kind")
        if kind == USED_KIND:
            ids.extend(str(m["id"]) for m in e.payload.get("memories", []))
        elif kind == ATTEMPT_KIND and e.payload.get("outcome") != SUCCESS_OUTCOME:
            repairs += 1
    return tuple(dict.fromkeys(ids)), repairs


def _snapshot(rt: RungRuntime) -> frozenset[tuple[str, int, str, str]]:
    if rt.manager is None:
        return frozenset()
    rows: Iterable[Memory] = rt.manager.list(rt.workspace_id, limit=100_000)
    return frozenset((m.id, m.version, m.status.value, m.content_sha256) for m in rows)


def _traces(rt: RungRuntime, tap: _Tap, records: Sequence[RunRecord]) -> list[RunTrace]:
    out = []
    for rec, run_id in zip(records, tap.run_ids, strict=True):
        ids, repairs = _events_for(rt.sink, run_id)
        out.append(RunTrace(rec, run_id, ids, repairs))
    return out


def run_rung(
    rung: MemoryRung,
    env: RungEnvironment,
    train: Sequence[GoldTask],
    held_out: Sequence[GoldTask],
    *,
    held_out_runs: int = 1,
    seed: int | None = None,
) -> RungResult:
    overlap = {t.id for t in train} & {t.id for t in held_out}
    if overlap:
        raise ValueError(f"train and held-out tasks overlap: {sorted(overlap)}")
    rt = env.open(rung)
    result = RungResult(rung)

    if rung is not MemoryRung.NONE and train:
        tap = _Tap(rt.solver_for(True))
        approved = 0

        def learn(_rec: RunRecord) -> None:
            nonlocal approved
            if rt.promote is not None and tap.run_ids:
                approved += rt.promote(tap.run_ids[-1])

        records = run_eval(list(train), tap, rt.connector, runs=1, on_record=learn)
        result.train = _traces(rt, tap, records)
        result.memories_approved = approved

    before = _snapshot(rt)
    tap = _Tap(rt.solver_for(False))
    records = run_eval(list(held_out), tap, rt.connector, runs=held_out_runs, seed=seed)
    result.held_out = _traces(rt, tap, records)
    result.held_out_memory_writes = len(_snapshot(rt) ^ before)
    return result


def _mean(xs: Sequence[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _accuracy(traces: Sequence[RunTrace]) -> float | None:
    return _mean([float(t.record.correct) for t in traces])


def _key(t: RunTrace) -> tuple[str, int]:
    return (t.record.task_id, t.record.run_idx)


def rung_metrics(result: RungResult, baseline: RungResult | None) -> dict[str, Any]:
    """Held-out metrics of one rung; `baseline` (the `none` rung) enables the paired ones."""
    h = result.held_out
    metrics: dict[str, Any] = {
        "rung": result.rung.value,
        "kinds": sorted(k.value for k in RUNG_KINDS[result.rung]),
        "n_train": len(result.train),
        "n_held_out_runs": len(h),
        "memories_approved": result.memories_approved,
        "held_out_memory_writes": result.held_out_memory_writes,
        "accuracy": _accuracy(h),
        "train_accuracy": _accuracy(result.train),
        "mean_tokens": _mean([t.tokens for t in h]),
        "mean_repair_attempts": _mean([t.repair_attempts for t in h]),
        "memory_hit_rate": _mean([float(t.used_memory) for t in h]),
        "memories_used_per_run": _mean([len(t.memory_ids) for t in h]),
        "success_lift": None,
        "token_delta": None,
        "repair_attempts_saved": None,
        "harmful_memory_rate": None,
        "harmful_runs": None,
    }
    if baseline is None or not baseline.held_out:
        return metrics
    base = {_key(t): t for t in baseline.held_out}
    paired = [(t, base[_key(t)]) for t in h if _key(t) in base]
    if not paired:
        return metrics
    acc, base_acc = _accuracy([p[0] for p in paired]), _accuracy([p[1] for p in paired])
    if acc is not None and base_acc is not None:
        metrics["success_lift"] = round(acc - base_acc, 4)
    metrics["token_delta"] = round(
        sum(a.tokens - b.tokens for a, b in paired) / len(paired), 2
    )  # negative: memory saved tokens
    metrics["repair_attempts_saved"] = sum(b.repair_attempts - a.repair_attempts for a, b in paired)
    # harmful: memory was shown, the run failed, and the same task passed without memory
    harmful = [t for t, b in paired if t.used_memory and not t.record.correct and b.record.correct]
    n_used = sum(1 for t, _ in paired if t.used_memory)
    metrics["harmful_runs"] = len(harmful)
    metrics["harmful_memory_rate"] = round(len(harmful) / n_used, 4) if n_used else None
    return metrics


def learning_curve(train: Sequence[RunTrace]) -> list[dict[str, Any]]:
    """Cumulative train accuracy, tokens and repairs after each task (the accumulation curve)."""
    out = []
    ok = 0
    for i, t in enumerate(train, start=1):
        ok += t.record.correct
        out.append(
            {
                "n": i,
                "task_id": t.record.task_id,
                "correct": t.record.correct,
                "cumulative_accuracy": round(ok / i, 4),
                "tokens": t.tokens,
                "repair_attempts": t.repair_attempts,
                "memories_used": len(t.memory_ids),
            }
        )
    return out


def run_learning_curve(
    env: RungEnvironment,
    train: Sequence[GoldTask],
    held_out: Sequence[GoldTask],
    *,
    rungs: Sequence[MemoryRung] = ALL_RUNGS,
    held_out_runs: int = 1,
    seed: int | None = None,
) -> dict[str, Any]:
    """The full ablation: every rung trains on its own fresh memory, then is scored held-out."""
    ordered = [MemoryRung.NONE, *(r for r in rungs if r is not MemoryRung.NONE)]
    results = {
        r: run_rung(r, env, train, held_out, held_out_runs=held_out_runs, seed=seed)
        for r in ordered
    }
    baseline = results[MemoryRung.NONE]
    return {
        "n_train_tasks": len(train),
        "n_held_out_tasks": len(held_out),
        "held_out_runs": held_out_runs,
        "rungs": [
            rung_metrics(results[r], None if r is MemoryRung.NONE else baseline) for r in ordered
        ],
        "curves": {r.value: learning_curve(results[r].train) for r in ordered if results[r].train},
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:g}"


def render_markdown(summary: dict[str, Any], title: str = "Learning curve") -> str:
    lines = [
        f"# {title}",
        "",
        f"{summary['n_train_tasks']} memory-train tasks (sequential), "
        f"{summary['n_held_out_tasks']} held-out tasks x {summary['held_out_runs']} runs.",
        "",
        "| rung | accuracy | success lift | mean tokens | token delta | repairs saved | "
        "memory hit rate | harmful rate | held-out writes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in summary["rungs"]:
        lines.append(
            f"| {m['rung']} | {_pct(m['accuracy'])} | {_pct(m['success_lift'])} | "
            f"{_num(m['mean_tokens'])} | {_num(m['token_delta'])} | "
            f"{_num(m['repair_attempts_saved'])} | {_pct(m['memory_hit_rate'])} | "
            f"{_pct(m['harmful_memory_rate'])} | {m['held_out_memory_writes']} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ALL_RUNGS",
    "RUNG_KINDS",
    "KindScopedManager",
    "MemoryRung",
    "RunTrace",
    "RungEnvironment",
    "RungResult",
    "RungRuntime",
    "learning_curve",
    "render_markdown",
    "run_learning_curve",
    "run_rung",
    "rung_metrics",
]
