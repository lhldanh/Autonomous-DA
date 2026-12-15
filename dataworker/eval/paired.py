"""Paired comparison of two result files: ``python -m dataworker.eval compare a.json b.json``.

Works on the per-task pass counts every summary has (``baseline_v0.json`` included). Tasks are
paired by id. Two views of the same difference are reported:

* McNemar exact test on the per-task majority outcome (a task is passed when more than half of
  its runs pass), which is robust to run-to-run noise but throws away the run counts;
* a paired bootstrap CI (fixed seed, tasks resampled with replacement) of the difference in mean
  per-task pass rate, which keeps them.

Both treat tasks as the unit of replication. They say nothing about tasks outside the set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dataworker.eval.results import load_summary
from dataworker.eval.stats import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_SEED,
    majority_outcome,
    mcnemar_exact,
    mean,
    paired_bootstrap_diff,
    wilson_interval,
)


def _by_task(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {t["task_id"]: t for t in summary["per_task"] if t["runs"]}


def _side(summary: dict[str, Any], path: str) -> dict[str, Any]:
    tasks = [t for t in summary["per_task"] if t["runs"]]
    passes = sum(t["passes"] for t in tasks)
    runs = sum(t["runs"] for t in tasks)
    lo, hi = wilson_interval(passes, runs)
    return {
        "path": path,
        "name": summary.get("name", Path(path).stem),
        "solver": summary.get("solver"),
        "model": summary.get("model"),
        "schema_version": summary.get("schema_version", 1),
        "tasks": len(tasks),
        "runs": runs,
        "passes": passes,
        "accuracy": passes / runs if runs else 0.0,
        "ci95": [lo, hi],
        "tokens": summary.get("tokens"),
        "latency_s": (summary.get("latency_s") or {}).get("mean_total"),
    }


def compare_summaries(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    paths: tuple[str, str] = ("a", "b"),
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    ta, tb = _by_task(a), _by_task(b)
    common = sorted(ta.keys() & tb.keys())
    if not common:
        raise ValueError("the two result files share no task ids")
    rate_a = [ta[t]["passes"] / ta[t]["runs"] for t in common]
    rate_b = [tb[t]["passes"] / tb[t]["runs"] for t in common]
    maj_a = [majority_outcome(ta[t]["passes"], ta[t]["runs"]) for t in common]
    maj_b = [majority_outcome(tb[t]["passes"], tb[t]["runs"]) for t in common]
    only_a = sum(x and not y for x, y in zip(maj_a, maj_b, strict=True))
    only_b = sum(y and not x for x, y in zip(maj_a, maj_b, strict=True))
    boot = paired_bootstrap_diff(rate_a, rate_b, n_boot=n_boot, seed=seed)
    warnings: list[str] = []
    if a.get("task_set_sha256") != b.get("task_set_sha256"):
        warnings.append("task_set_sha256 differs: the task definitions are not identical")
    if set(ta) != set(tb):
        warnings.append(
            f"only {len(common)} of {len(ta)} / {len(tb)} tasks are shared; others are ignored"
        )
    if a.get("runs_per_task") != b.get("runs_per_task"):
        warnings.append("runs per task differ; pass rates rest on different numbers of runs")
    if min(a.get("runs_per_task") or 0, b.get("runs_per_task") or 0) < 3:
        warnings.append("fewer than 3 runs per task: pass rates are very coarse")
    if len(common) < 30:
        warnings.append(f"only {len(common)} paired tasks: intervals and p-values are fragile")
    changed = [
        {
            "task_id": t,
            "a": f"{ta[t]['passes']}/{ta[t]['runs']}",
            "b": f"{tb[t]['passes']}/{tb[t]['runs']}",
            "delta": round(r_b - r_a, 4),
        }
        for t, r_a, r_b in zip(common, rate_a, rate_b, strict=True)
        if r_a != r_b
    ]
    return {
        "a": _side(a, paths[0]),
        "b": _side(b, paths[1]),
        "n_paired_tasks": len(common),
        "mean_pass_rate_a": mean(rate_a),
        "mean_pass_rate_b": mean(rate_b),
        "diff": {
            "b_minus_a": boot.diff,
            "ci95": [boot.low, boot.high],
            "method": "paired bootstrap over tasks, percentile",
            "n_boot": boot.n_boot,
            "seed": boot.seed,
        },
        "mcnemar": {
            "basis": "per-task majority outcome",
            "only_a_passes": only_a,
            "only_b_passes": only_b,
            "both_pass": sum(x and y for x, y in zip(maj_a, maj_b, strict=True)),
            "both_fail": sum(not x and not y for x, y in zip(maj_a, maj_b, strict=True)),
            "p_value": mcnemar_exact(only_a, only_b),
        },
        "changed_tasks": changed,
        "warnings": warnings,
    }


def compare_files(
    path_a: Path | str,
    path_b: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    return compare_summaries(
        load_summary(path_a),
        load_summary(path_b),
        paths=(str(path_a), str(path_b)),
        seed=seed,
        n_boot=n_boot,
    )


def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_comparison(c: dict[str, Any]) -> str:
    a, b = c["a"], c["b"]
    d, m = c["diff"], c["mcnemar"]

    def row(label: str, fa: Any, fb: Any) -> str:
        return f"| {label} | {fa} | {fb} |"

    def tok(side: dict[str, Any]) -> str:
        t = side["tokens"]
        return "n/a" if not t else str(t["input"] + t["output"])

    lines = [
        f"# Eval comparison: {a['name']} vs {b['name']}",
        "",
        "Execution accuracy only; the optional LLM judge is never part of this comparison.",
        "",
        "| | A | B |",
        "|---|---|---|",
        row("file", f"`{a['path']}`", f"`{b['path']}`"),
        row("solver / model", f"{a['solver']} / {a['model']}", f"{b['solver']} / {b['model']}"),
        row("schema_version", a["schema_version"], b["schema_version"]),
        row("tasks x runs", f"{a['tasks']} ({a['runs']} runs)", f"{b['tasks']} ({b['runs']} runs)"),
        row("accuracy", _pct(a["accuracy"]), _pct(b["accuracy"])),
        row(
            "Wilson 95% CI (runs)",
            f"[{_pct(a['ci95'][0])}, {_pct(a['ci95'][1])}]",
            f"[{_pct(b['ci95'][0])}, {_pct(b['ci95'][1])}]",
        ),
        row("total tokens", tok(a), tok(b)),
        row("mean latency / run (s)", a["latency_s"], b["latency_s"]),
        "",
        "| paired statistic (B vs A) | value |",
        "|---|---|",
        f"| paired tasks | {c['n_paired_tasks']} |",
        f"| mean pass-rate difference (B - A) | {d['b_minus_a']:+.1%} |",
        f"| paired bootstrap 95% CI | [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}] "
        f"({d['n_boot']} resamples, seed {d['seed']}) |",
        f"| tasks only A passes / only B passes (majority) | {m['only_a_passes']} / "
        f"{m['only_b_passes']} |",
        f"| tasks both pass / both fail (majority) | {m['both_pass']} / {m['both_fail']} |",
        f"| McNemar exact p (two-sided) | {m['p_value']:.4f} |",
        "",
    ]
    if c["changed_tasks"]:
        lines += ["| changed task | A | B | delta |", "|---|---|---|---|"]
        lines += [
            f"| {t['task_id']} | {t['a']} | {t['b']} | {t['delta']:+.0%} |"
            for t in c["changed_tasks"]
        ]
        lines.append("")
    if c["warnings"]:
        lines += ["Warnings:", "", *[f"- {w}" for w in c["warnings"]], ""]
    return "\n".join(lines)
