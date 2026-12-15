"""``python -m dataworker.eval.compare_modes``: single-agent vs fan-out, side by side (ADA-202).

Runs the SAME tasks through the default pipeline twice (`PipelineConfig(fanout=False)` and
`fanout=True`) and prints accuracy, LLM calls, tokens, wall time and cost next to each other,
plus whether the two modes returned the same answers.

  offline (default)  scripted fake model and sqlite connector with simulated latency:
                       python -m dataworker.eval.compare_modes --llm-latency-ms 50 \\
                           --query-latency-ms 100 --runs 2
                     No network, no Spark, no key. The numbers show the pipeline's concurrency
                     and bookkeeping, NOT how a real model performs.
  --real             the Olist gold tasks through the real model and Spark JDBC (needs the
                     environment of docs/pipeline.md "First real run": LLM_MODEL, LLM_API_KEY,
                     Postgres with Olist, Java). Costs tokens: pass --tasks to keep it small.

Fan-out spends MORE tokens (every investigator re-reads its brief and the tool schemas) and is
faster only when steps are independent and queries are slow; the table is there to measure that
trade-off on your tasks.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dataworker.eval.runner import Pricing, RunRecord, run_eval
from dataworker.eval.solvers import Solver
from dataworker.eval.tasks import GoldTask
from dataworker.pipeline.config import PipelineConfig

SINGLE = "single"
FANOUT = "fanout"
OFFLINE_PRICING = Pricing(input_per_m=0.15, output_per_m=0.60)  # illustrative, not a real model


@dataclass(frozen=True)
class ModeSpec:
    name: str
    config: PipelineConfig


def default_modes(max_parallel: int = 3) -> list[ModeSpec]:
    """The two compared modes. Everything but `fanout` is the same so the difference is the
    fan-out; the LLM queue is off (a fake model needs none, a real run sets it via the env)."""
    common: dict[str, Any] = {"llm_max_concurrency": 0}
    return [
        ModeSpec(SINGLE, PipelineConfig(fanout=False, **common)),
        ModeSpec(
            FANOUT,
            PipelineConfig(fanout=True, max_parallel_investigators=max_parallel, **common),
        ),
    ]


@dataclass
class ModeStats:
    mode: str
    runs: int
    correct: int
    accuracy: float
    llm_calls: float  # mean per run
    input_tokens: float
    output_tokens: float
    wall_s_mean: float  # mean per run (what a user waits for)
    wall_s_total: float
    cost_usd: float | None  # total over all runs; None without pricing
    statuses: dict[str, int] = field(default_factory=dict)
    sql_executed: int | None = None  # statements that reached the connector (offline only)


@dataclass
class Agreement:
    compared: int
    same: int
    differing: list[str] = field(default_factory=list)  # "task#run" keys


@dataclass
class CompareReport:
    modes: list[ModeStats]
    agreement: Agreement
    tasks: list[str]
    runs: int
    note: str = ""

    def by_mode(self, name: str) -> ModeStats:
        return next(m for m in self.modes if m.mode == name)

    @property
    def speedup(self) -> float | None:
        """single wall time / fan-out wall time (> 1: fan-out is faster)."""
        try:
            single, fan = self.by_mode(SINGLE), self.by_mode(FANOUT)
        except StopIteration:
            return None
        return single.wall_s_total / fan.wall_s_total if fan.wall_s_total > 0 else None


def mode_stats(
    mode: str,
    records: Sequence[RunRecord],
    *,
    wall_total: float | None = None,
    sql_executed: int | None = None,
) -> ModeStats:
    n = len(records)
    costs = [r.cost_usd for r in records if r.cost_usd is not None]
    statuses: dict[str, int] = {}
    for r in records:
        key = r.pipeline_status or "unknown"
        statuses[key] = statuses.get(key, 0) + 1
    total = wall_total if wall_total is not None else sum(r.latency_s for r in records)
    return ModeStats(
        mode=mode,
        runs=n,
        correct=sum(r.correct for r in records),
        accuracy=sum(r.correct for r in records) / n if n else 0.0,
        llm_calls=sum(r.llm_calls for r in records) / n if n else 0.0,
        input_tokens=sum(r.input_tokens for r in records) / n if n else 0.0,
        output_tokens=sum(r.output_tokens for r in records) / n if n else 0.0,
        wall_s_mean=total / n if n else 0.0,
        wall_s_total=total,
        cost_usd=sum(costs) if costs else None,
        statuses=statuses,
        sql_executed=sql_executed,
    )


def _answer_key(r: RunRecord) -> str:
    return json.dumps([r.result_columns, r.result_preview], default=str, sort_keys=True)


def agreement(a: Sequence[RunRecord], b: Sequence[RunRecord]) -> Agreement:
    """Did both modes return the same result table for each (task, run)?"""
    other = {(r.task_id, r.run_idx): r for r in b}
    out = Agreement(0, 0)
    for r in a:
        twin = other.get((r.task_id, r.run_idx))
        if twin is None:
            continue
        out.compared += 1
        if _answer_key(r) == _answer_key(twin):
            out.same += 1
        else:
            out.differing.append(f"{r.task_id}#{r.run_idx}")
    return out


SolverFactory = Callable[[ModeSpec], tuple[Solver, Any]]  # -> (solver, connector)


def compare(
    tasks: list[GoldTask],
    modes: Sequence[ModeSpec],
    make_solver: SolverFactory,
    *,
    runs: int = 1,
    pricing: Pricing | None = None,
    sql_counter: Callable[[Any], int | None] | None = None,
    on_record: Callable[[str, RunRecord], None] | None = None,
) -> CompareReport:
    """Run every task `runs` times in every mode (one mode after the other, tasks in order)."""
    records: dict[str, list[RunRecord]] = {}
    stats: list[ModeStats] = []
    for mode in modes:
        solver, connector = make_solver(mode)
        t0 = time.monotonic()
        recs = run_eval(
            tasks,
            solver,
            connector,
            runs=runs,
            pricing=pricing,
            on_record=(lambda r, m=mode.name: on_record(m, r)) if on_record else None,
        )
        wall = time.monotonic() - t0
        records[mode.name] = recs
        stats.append(
            mode_stats(
                mode.name,
                recs,
                wall_total=wall,
                sql_executed=sql_counter(connector) if sql_counter else None,
            )
        )
    names = [m.name for m in modes]
    agree = agreement(records[names[0]], records[names[1]]) if len(names) >= 2 else Agreement(0, 0)
    return CompareReport(stats, agree, [t.id for t in tasks], runs)


def render_markdown(report: CompareReport) -> str:
    def fmt(v: float | None, spec: str = ".2f", prefix: str = "") -> str:
        return "n/a" if v is None else f"{prefix}{v:{spec}}"

    cols = report.modes
    rows: list[tuple[str, list[str]]] = [
        ("runs (tasks x repeats)", [str(m.runs) for m in cols]),
        ("accuracy", [f"{m.accuracy:.1%} ({m.correct}/{m.runs})" for m in cols]),
        (
            "pipeline status",
            [", ".join(f"{k} {v}" for k, v in sorted(m.statuses.items())) for m in cols],
        ),
        ("LLM calls / run", [fmt(m.llm_calls, ".1f") for m in cols]),
        ("input tokens / run", [fmt(m.input_tokens, ",.0f") for m in cols]),
        ("output tokens / run", [fmt(m.output_tokens, ",.0f") for m in cols]),
        ("wall time / run (s)", [fmt(m.wall_s_mean, ".3f") for m in cols]),
        ("wall time total (s)", [fmt(m.wall_s_total, ".2f") for m in cols]),
        ("cost total (USD)", [fmt(m.cost_usd, ".6f", "$") for m in cols]),
    ]
    if any(m.sql_executed is not None for m in cols):
        rows.append(("SQL statements executed", [str(m.sql_executed) for m in cols]))
    out = [
        f"# Single vs fan-out ({len(report.tasks)} task(s), {report.runs} run(s) each)",
        "",
        "| metric | " + " | ".join(m.mode for m in cols) + " |",
        "|---|" + "---|" * len(cols),
        *[f"| {label} | " + " | ".join(vals) + " |" for label, vals in rows],
        "",
    ]
    a = report.agreement
    if a.compared:
        diff = f"; differing: {', '.join(a.differing)}" if a.differing else ""
        out.append(f"Same answer in both modes: {a.same}/{a.compared}{diff}.")
    if report.speedup is not None:
        out.append(f"Wall-time speedup of fan-out: {report.speedup:.2f}x.")
    if report.note:
        out += ["", report.note]
    return "\n".join(out) + "\n"


# -- offline and real solver factories -------------------------------------------------------
def offline_solver_factory(
    *, llm_latency_s: float, query_latency_s: float, artifacts_dir: Path
) -> SolverFactory:
    from dataworker.eval.offline import SimConnector, SimModel
    from dataworker.eval.pipeline_solver import PipelineSolver

    def make(mode: ModeSpec) -> tuple[Solver, Any]:
        connector = SimConnector(query_latency_s=query_latency_s)
        model = SimModel(latency_s=llm_latency_s)
        solver = PipelineSolver(
            connector,
            lambda _run_id: lambda _caller: model,
            artifacts_dir=artifacts_dir / mode.name,
            clarification="off",
            pipeline_kwargs={"config": mode.config},
        )
        return solver, connector

    return make


def real_solver_factory(tasks: list[GoldTask]) -> tuple[SolverFactory, Callable[[], None]]:
    """Olist connector + the configured model; returns the factory and a closer."""
    from dataworker.config import Settings
    from dataworker.eval.cli import build_olist_connector, build_solver

    settings = Settings()
    connector, _desc = build_olist_connector()

    def make(mode: ModeSpec) -> tuple[Solver, Any]:
        solver, _recorder = build_solver(
            "pipeline",
            connector,
            settings,
            tasks=tasks,
            clarification="assume",
            pipeline_config=PipelineConfig.from_settings(
                settings, **mode.config.model_dump(exclude={"llm_max_concurrency"})
            ),
        )
        return solver, connector

    return make, connector.close


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m dataworker.eval.compare_modes", description=__doc__)
    p.add_argument("--real", action="store_true", help="real model and Spark (default: offline)")
    p.add_argument("--tasks", nargs="*", metavar="GLOB", help="only task ids matching these globs")
    p.add_argument("--runs", type=int, default=1, help="runs per task and mode (default 1)")
    p.add_argument("--max-parallel", type=int, default=3, help="fan-out thread pool size")
    p.add_argument("--llm-latency-ms", type=float, default=50.0, help="offline: per LLM call")
    p.add_argument("--query-latency-ms", type=float, default=100.0, help="offline: per SQL query")
    p.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    p.add_argument("--json", type=Path, dest="json_path", help="also write the report as JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.runs < 1 or args.max_parallel < 1:
        print("error: --runs and --max-parallel must be at least 1", file=sys.stderr)
        return 2
    pricing = (
        Pricing(args.price_in, args.price_out)
        if args.price_in is not None and args.price_out is not None
        else None
    )
    modes = default_modes(args.max_parallel)
    close: Callable[[], None] = lambda: None  # noqa: E731
    counter: Callable[[Any], int | None] | None = None
    if args.real:
        from dataworker.eval.cli import select_tasks
        from dataworker.eval.tasks import load_tasks

        tasks = select_tasks(load_tasks(), args.tasks)
        factory, close = real_solver_factory(tasks)
        note = "Real model and data: results vary between runs; use --runs >= 3 for a trend."
    else:
        from dataworker.eval.cli import select_tasks
        from dataworker.eval.offline import offline_tasks

        tasks = select_tasks(offline_tasks(), args.tasks)
        pricing = pricing or OFFLINE_PRICING
        factory = offline_solver_factory(
            llm_latency_s=args.llm_latency_ms / 1000,
            query_latency_s=args.query_latency_ms / 1000,
            artifacts_dir=Path(tempfile.mkdtemp(prefix="dataworker-compare-")),
        )
        counter = lambda conn: len(conn.sqls)  # noqa: E731
        note = (
            "Offline: scripted fake model and sqlite with simulated latency "
            f"({args.llm_latency_ms:g} ms per LLM call, {args.query_latency_ms:g} ms per query); "
            "prices are illustrative. This measures the pipeline, not a model."
        )

    def progress(mode: str, r: RunRecord) -> None:
        print(
            f"[{mode}] {'ok  ' if r.correct else 'FAIL'} {r.task_id}#{r.run_idx} ({r.latency_s}s)",
            file=sys.stderr,
        )

    try:
        report = compare(
            tasks,
            modes,
            factory,
            runs=args.runs,
            pricing=pricing,
            sql_counter=counter,
            on_record=progress,
        )
    finally:
        close()
    report.note = note
    print(render_markdown(report))
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**asdict(report), "speedup": report.speedup}
        args.json_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
