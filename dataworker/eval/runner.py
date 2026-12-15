"""Eval runner: each gold task is run N times through a Solver and scored by execution."""

from __future__ import annotations

import json
import random
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dataworker.connectors import Connector, ConnectorError
from dataworker.eval.compare import comparable_rows, compare_to_task
from dataworker.eval.judge import JudgeResult, LlmJudge, make_input
from dataworker.eval.multirun import (
    clarification_block,
    judge_block,
    pipeline_block,
    statistics_block,
    task_row_stats,
)
from dataworker.eval.results import SCHEMA_VERSION
from dataworker.eval.solvers import Solver, SolverOutput
from dataworker.eval.tasks import GoldTask

PREVIEW_ROWS = 20
MAX_STORED_REPORT = 20_000


class RunRecord(BaseModel):
    """One line of the per-run JSONL dump."""

    task_id: str
    run_idx: int
    solver: str
    sql: str | None
    result_columns: list[str] | None
    result_preview: list[list[Any]] | None  # first PREVIEW_ROWS rows
    result_row_count: int | None
    correct: bool
    matched: str | None  # "primary" / alternative label
    reason: str
    error_kind: str | None  # connector ErrorKind value, "no_sql_found", "llm_error", ...
    error_message: str | None
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    solve_latency_s: float
    exec_latency_s: float
    latency_s: float
    model_versions: list[str]
    started_at: str
    # Added in schema 2; defaults keep older dumps loadable.
    steps: int | None = None
    clarified: bool = False  # asked (or, non-interactive, would have asked) a clarification
    assumptions: list[str] = []
    answer_source: str | None = None
    pipeline_status: str | None = None
    report: str | None = None
    evidence: str | None = None
    judge: dict[str, Any] | None = None  # optional LLM judge; never used for `correct`


@dataclass(frozen=True, slots=True)
class Pricing:
    """USD per 1M tokens; optional, cost is null when not supplied."""

    input_per_m: float
    output_per_m: float

    def cost(self, tin: int, tout: int) -> float:
        return (tin * self.input_per_m + tout * self.output_per_m) / 1_000_000


def _classify_solver_error(error: str) -> str:
    return "llm_error" if error.startswith("llm_error") else error.split(":")[0]


def run_one(
    task: GoldTask,
    run_idx: int,
    solver: Solver,
    connector: Connector,
    *,
    max_rows: int = 1000,
    timeout_s: float = 120.0,
    pricing: Pricing | None = None,
    clock: Callable[[], float] = time.monotonic,
    judge: LlmJudge | None = None,
) -> RunRecord:
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    run_id = f"{task.id}#{run_idx}-{uuid.uuid4().hex[:6]}"
    t0 = clock()
    try:
        out = solver.solve(task, run_id=run_id)
    except Exception as exc:  # a crashing solver is a failed run, not a crashed eval
        out = SolverOutput(error=f"solver_exception: {type(exc).__name__}: {exc}"[:500])
    solve_s = clock() - t0

    columns: list[str] | None = None
    rows: list[list[Any]] | None = None
    truncated = False
    error_kind: str | None = None
    error_message: str | None = None
    exec_s = 0.0
    if out.answer is not None:
        columns, rows, truncated = out.answer.columns, out.answer.rows, out.answer.truncated
    elif out.sql is not None:
        t1 = clock()
        try:
            res = connector.execute_query(out.sql, max_rows=max_rows, timeout_s=timeout_s)
            columns = [c.name for c in res.columns]
            rows, truncated = comparable_rows(res.columns, res.rows), res.truncated
        except ConnectorError as exc:
            error_kind, error_message = exc.kind.value, exc.info.message[:500]
        exec_s = clock() - t1
    if out.error and error_kind is None and rows is None:
        error_kind, error_message = _classify_solver_error(out.error), out.error

    if rows is not None and columns is not None:
        verdict = compare_to_task(task, columns, rows, truncated=truncated)
        correct, matched, reason = verdict.correct, verdict.matched, verdict.reason
    else:
        correct, matched, reason = False, None, error_message or "no result"

    judged: JudgeResult | None = None
    if judge is not None and out.report:
        try:
            judged = judge.judge(make_input(task.question, out.report, out.evidence or ""))
        except Exception as exc:  # the judge can never fail a run
            judged = JudgeResult(status="error", error=f"{type(exc).__name__}: {exc}"[:300])

    return RunRecord(
        task_id=task.id,
        run_idx=run_idx,
        solver=solver.name,
        sql=out.sql,
        result_columns=columns,
        result_preview=[list(r) for r in rows[:PREVIEW_ROWS]] if rows is not None else None,
        result_row_count=len(rows) if rows is not None else None,
        correct=correct,
        matched=matched,
        reason=reason,
        error_kind=error_kind,
        error_message=error_message,
        llm_calls=out.llm_calls,
        input_tokens=out.input_tokens,
        output_tokens=out.output_tokens,
        cost_usd=pricing.cost(out.input_tokens, out.output_tokens) if pricing else None,
        solve_latency_s=round(solve_s, 3),
        exec_latency_s=round(exec_s, 3),
        latency_s=round(solve_s + exec_s, 3),
        model_versions=out.model_versions,
        started_at=started_at,
        steps=out.steps,
        clarified=out.clarified,
        assumptions=out.assumptions,
        answer_source=out.answer_source,
        pipeline_status=out.pipeline_status,
        report=out.report[:MAX_STORED_REPORT] if out.report else None,
        evidence=out.evidence,
        judge=judged.model_dump(mode="json") if judged is not None else None,
    )


def run_eval(
    tasks: list[GoldTask],
    solver: Solver,
    connector: Connector,
    *,
    runs: int = 3,
    dump_path: Path | None = None,
    max_rows: int = 1000,
    timeout_s: float = 120.0,
    pricing: Pricing | None = None,
    on_record: Callable[[RunRecord], None] | None = None,
    judge: LlmJudge | None = None,
    seed: int | None = None,
) -> list[RunRecord]:
    """``seed`` shuffles the task order within each run (reproducibly); None keeps file order."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    records: list[RunRecord] = []
    sink = None
    if dump_path is not None:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        sink = dump_path.open("w")
    try:
        for run_idx in range(runs):
            order = list(tasks)
            if seed is not None:
                random.Random(f"{seed}:{run_idx}").shuffle(order)
            for task in order:
                rec = run_one(
                    task,
                    run_idx,
                    solver,
                    connector,
                    max_rows=max_rows,
                    timeout_s=timeout_s,
                    pricing=pricing,
                    judge=judge,
                )
                records.append(rec)
                if sink is not None:
                    sink.write(rec.model_dump_json() + "\n")
                    sink.flush()
                if on_record is not None:
                    on_record(rec)
    finally:
        if sink is not None:
            sink.close()
    return records


def load_records(path: Path) -> list[RunRecord]:
    return [RunRecord.model_validate_json(line) for line in path.read_text().splitlines() if line]


def summarize(
    records: list[RunRecord], tasks: list[GoldTask], metadata: dict[str, Any]
) -> dict[str, Any]:
    by_task: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        by_task[r.task_id].append(r)
    per_task = []
    for t in tasks:
        rs = by_task.get(t.id, [])
        if not rs:
            continue
        errors: dict[str, int] = defaultdict(int)
        for r in rs:
            if r.error_kind:
                errors[r.error_kind] += 1
        per_task.append(
            {
                "task_id": t.id,
                "categories": t.categories,
                "difficulty": t.difficulty,
                "ambiguous_metric": t.ambiguous_metric,
                "trap": t.trap,
                "runs": len(rs),
                "passes": sum(r.correct for r in rs),
                "pass_rate": round(sum(r.correct for r in rs) / len(rs), 4),
                "error_kinds": dict(errors),
                **task_row_stats([r.correct for r in sorted(rs, key=lambda r: r.run_idx)]),
                "clarified_runs": sum(r.clarified for r in rs),
            }
        )
    n = len(records)
    correct = sum(r.correct for r in records)
    errors_total: dict[str, int] = defaultdict(int)
    for r in records:
        if r.error_kind:
            errors_total[r.error_kind] += 1
    costs = [r.cost_usd for r in records if r.cost_usd is not None]
    runs = max((r.run_idx for r in records), default=-1) + 1
    per_run_scores = [
        round(sum(r.correct for r in records if r.run_idx == i) / max(1, len(tasks)), 4)
        for i in range(runs)
    ]
    summary: dict[str, Any] = {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "n_tasks": len(per_task),
        "runs_per_task": runs,
        "n_runs_total": n,
        "execution_accuracy": round(correct / n, 4) if n else 0.0,
        "per_run_accuracy": per_run_scores,
        "tasks_always_passed": sum(1 for p in per_task if p["passes"] == p["runs"]),
        "tasks_never_passed": sum(1 for p in per_task if p["passes"] == 0),
        "error_kinds": dict(errors_total),
        "tokens": {
            "input": sum(r.input_tokens for r in records),
            "output": sum(r.output_tokens for r in records),
            "llm_calls": sum(r.llm_calls for r in records),
            "cost_usd": round(sum(costs), 6) if costs else None,
        },
        "latency_s": {
            "mean_total": round(sum(r.latency_s for r in records) / n, 3) if n else 0.0,
            "mean_solve": round(sum(r.solve_latency_s for r in records) / n, 3) if n else 0.0,
            "mean_exec": round(sum(r.exec_latency_s for r in records) / n, 3) if n else 0.0,
        },
        "per_task": per_task,
        "statistics": statistics_block(records, per_task, per_run_scores),
    }
    ambiguity = clarification_block(records, {t.id for t in tasks if t.ambiguous_metric})
    if ambiguity is not None:
        summary["clarification"] = ambiguity
    if (pipe := pipeline_block(records)) is not None:
        summary["pipeline"] = pipe
    if (judged := judge_block(records)) is not None:
        summary["judge"] = judged
    return summary


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _ci(ci: list[float] | None) -> str:
    return "n/a" if not ci else f"[{ci[0]:.1%}, {ci[1]:.1%}]"


def _extra_sections(s: dict[str, Any]) -> list[str]:
    """Schema-2 sections; empty for a summary that has none of them (e.g. baseline_v0)."""
    out: list[str] = []
    st = s.get("statistics")
    if st:
        flaky = ", ".join(f"`{t}`" for t in st["flaky_tasks"]) or "none"
        cpc = st["cost_per_correct_usd"]
        out += [
            "## Statistics",
            "",
            f"- pass@1 (mean of per-task pass rates): {_pct(st['pass_at_1_mean'])}",
            f"- Wilson 95% CI of accuracy over runs: {_ci(st['accuracy_ci95_runs'])}",
            f"- Per-run accuracy: mean {_pct(st['per_run_accuracy_mean'])}, "
            f"stdev {_pct(st['per_run_accuracy_stdev'])}",
            f"- Tasks passed by majority: {_pct(st['task_majority_accuracy'])} "
            f"(95% CI {_ci(st['task_majority_ci95'])})",
            f"- Flaky tasks (pass some runs, not all): {flaky}",
            f"- Cost per correct answer: {'n/a (no pricing)' if cpc is None else f'${cpc}'}; "
            f"tokens per correct answer: {st['tokens_per_correct']}",
            f"- Caveat: {st['caveat']}",
            "",
        ]
    pipe = s.get("pipeline")
    if pipe:
        out += [
            "## Pipeline",
            "",
            f"- Mean executed steps per run: {pipe['mean_steps']}; "
            f"status counts: {json.dumps(pipe['status_counts'], sort_keys=True)}; "
            f"answer source: {', '.join(pipe['answer_source']) or 'n/a'}",
            "",
        ]
    cl = s.get("clarification")
    if cl:
        defaults = json.dumps(cl["assumed_defaults"], sort_keys=True) or "{}"
        out += [
            "## Clarification (ambiguous-metric tasks)",
            "",
            "Clarified and correct are separate: asking a question is not a pass.",
            "",
            f"- Runs: {cl['n_runs']} over {cl['ambiguous_tasks']} tasks; clarified "
            f"{cl['clarified_runs']} ({_pct(cl['clarified_rate'])}), correct "
            f"{cl['correct_runs']} ({_pct(cl['correct_rate'])})",
            f"- Clarified and correct: {cl['clarified_and_correct']}; clarified but not correct: "
            f"{cl['clarified_not_correct']}; correct without clarifying: "
            f"{cl['not_clarified_correct']}",
            f"- Defaults assumed instead of asking: {defaults}",
            "",
        ]
    j = s.get("judge")
    if j:
        cal = j["calibration_vs_execution_accuracy"]
        out += [
            f"## LLM judge ({j['prompt_version']}) - report quality, NOT execution accuracy",
            "",
            "Never used for pass/fail; every number above this section is from execution only.",
            "",
            f"- Judged runs: {j['n_judged']} (invalid or error: {j['n_invalid_or_error']}); "
            f"mean rubric score {_pct(j['mean_score'])}; all-criteria-good rate "
            f"{_pct(j['good_rate'])}",
            f"- Calibration vs execution accuracy: agreement {_pct(cal['agreement'])} on "
            f"n={cal['n']}, Cohen's kappa {cal['cohens_kappa']}",
            "",
        ]
    return out


def render_markdown(summary: dict[str, Any], title: str) -> str:
    s = summary
    acc = s["execution_accuracy"]
    lines = [
        f"# {title}",
        "",
        f"**Execution accuracy: {acc:.1%}** "
        f"({round(acc * s['n_runs_total'])}/{s['n_runs_total']} runs correct; "
        f"{s['n_tasks']} tasks x {s['runs_per_task']} runs). "
        f"Per-run accuracy: {', '.join(f'{x:.1%}' for x in s['per_run_accuracy'])}.",
        "",
        "## Setup",
        "",
        f"- Solver: `{s['solver']}`",
        f"- Model: `{s['model']}`; versions reported by the API: "
        f"{', '.join(f'`{v}`' for v in s['model_versions_seen']) or 'n/a'}",
        f"- LLM settings: {json.dumps(s['llm_settings'], sort_keys=True)}",
        f"- Connector: {s['connector']}",
        f"- Dataset: {s['dataset']['name']}, counts sha256 `{s['dataset']['counts_sha256'][:16]}`",
        f"- Task set sha256: `{s['task_set_sha256'][:16]}`",
        f"- Code revision: `{s.get('git_commit', 'unknown')}`",
        f"- Date: {s['date']}",
        "",
        "## Usage",
        "",
        f"- LLM calls: {s['tokens']['llm_calls']}, input tokens: {s['tokens']['input']}, "
        f"output tokens: {s['tokens']['output']}"
        + (f", cost: ${s['tokens']['cost_usd']}" if s["tokens"]["cost_usd"] is not None else ""),
        f"- Mean latency per run: {s['latency_s']['mean_total']}s "
        f"(LLM {s['latency_s']['mean_solve']}s, execution {s['latency_s']['mean_exec']}s)",
        f"- Error kinds across runs: {json.dumps(s['error_kinds'], sort_keys=True) or '{}'}",
        f"- Tasks always passed: {s['tasks_always_passed']}, never passed: "
        f"{s['tasks_never_passed']}",
        "",
        *_extra_sections(s),
        "## Per-task pass rate",
        "",
        "| task | difficulty | categories | flags | pass rate | errors |",
        "|---|---|---|---|---|---|",
    ]
    for p in s["per_task"]:
        flags = ", ".join(f for f in ("ambiguous_metric", "trap") if p[f])
        if p.get("flaky"):
            flags = f"{flags}, flaky" if flags else "flaky"
        errs = json.dumps(p["error_kinds"], sort_keys=True) if p["error_kinds"] else ""
        lines.append(
            f"| {p['task_id']} | {p['difficulty']} | {', '.join(p['categories'])} | {flags} | "
            f"{p['passes']}/{p['runs']} | {errs} |"
        )
    lines.append("")
    return "\n".join(lines)
