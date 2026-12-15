"""``python -m dataworker.eval --solver naive --runs 3``"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from dataworker.config import Settings
from dataworker.connectors import Connector
from dataworker.eval.runner import Pricing, RunRecord, render_markdown, run_eval, summarize
from dataworker.eval.solvers import NaiveText2SqlSolver, Solver, render_schema
from dataworker.eval.tasks import REPO_ROOT, dataset_counts_sha256, load_tasks, task_set_sha256
from dataworker.llm import InMemoryUsageRecorder, get_chat_model

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
OLIST_TABLES = [
    "customers",
    "geolocation",
    "order_items",
    "order_payments",
    "order_reviews",
    "orders",
    "product_category_translation",
    "products",
    "sellers",
]


def build_olist_connector() -> tuple[Connector, str]:
    """Read-only JDBC connector (role analyst_ro) over the Olist schema; returns a description.

    Override the dev defaults with EVAL_JDBC_URL / EVAL_JDBC_USER / EVAL_JDBC_PASSWORD.
    """
    from dataworker.connectors.jdbc import JdbcSource, SparkJdbcConnector
    from dataworker.connectors.spark_session import init_spark_session

    url = os.environ.get("EVAL_JDBC_URL", "jdbc:postgresql://localhost:5433/dataworker")
    user = os.environ.get("EVAL_JDBC_USER", "analyst_ro")
    password = os.environ.get("EVAL_JDBC_PASSWORD", "analyst_ro")  # local-dev role, SELECT only
    init_spark_session()
    connector = SparkJdbcConnector(
        JdbcSource(
            url=url,
            user=user,
            password=SecretStr(password),
            schema_name="olist",
            tables=OLIST_TABLES,
        )
    )
    return connector, f"SparkJdbcConnector (Spark SQL over JDBC, role {user}, schema olist)"


def _git_commit() -> str:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _llm_settings(settings: Settings) -> dict[str, Any]:
    return {
        "temperature": settings.llm_temperature
        if settings.llm_temperature is not None
        else "provider default",
        "timeout_s": settings.llm_timeout_s,
        "max_attempts": settings.llm_max_attempts,
        "custom_base_url": bool(settings.llm_base_url),
    }


def build_solver(name: str, connector: Connector, settings: Settings) -> tuple[Solver, Any]:
    if name != "naive":
        raise SystemExit(f"unknown solver {name!r}; available: naive")
    recorder = InMemoryUsageRecorder()
    model = get_chat_model(settings, recorder=recorder, caller="naive_text2sql")
    return NaiveText2SqlSolver(model, recorder, render_schema(connector)), recorder


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dataworker.eval", description=__doc__)
    p.add_argument("--solver", default="naive")
    p.add_argument("--runs", type=int, default=3, help="runs per task (default 3)")
    p.add_argument("--tasks", nargs="*", help="only these task ids")
    p.add_argument("--name", help="result name; default <solver>_<UTC timestamp>")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--price-in", type=float, help="USD per 1M input tokens (optional)")
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens (optional)")
    args = p.parse_args(argv)

    tasks = load_tasks(ids=args.tasks)
    settings = Settings()
    connector, connector_desc = build_olist_connector()
    pricing = (
        Pricing(args.price_in, args.price_out)
        if args.price_in is not None and args.price_out is not None
        else None
    )
    try:
        solver, _ = build_solver(args.solver, connector, settings)
        name = args.name or f"{args.solver}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        args.out_dir.mkdir(parents=True, exist_ok=True)

        def progress(r: RunRecord) -> None:
            mark = "ok " if r.correct else "FAIL"
            print(f"[{mark}] run {r.run_idx} {r.task_id} ({r.latency_s}s)", file=sys.stderr)

        records = run_eval(
            tasks,
            solver,
            connector,
            runs=args.runs,
            dump_path=args.out_dir / f"{name}.jsonl",
            pricing=pricing,
            on_record=progress,
        )
    finally:
        connector.close()

    versions = sorted({v for r in records for v in r.model_versions})
    metadata = {
        "name": name,
        "solver": args.solver,
        "model": settings.llm_model,
        "model_versions_seen": versions,
        "llm_settings": _llm_settings(settings),
        "connector": connector_desc,
        "dataset": {"name": "olist", "counts_sha256": dataset_counts_sha256()},
        "task_set_sha256": task_set_sha256(tasks),
        "git_commit": _git_commit(),
        "date": datetime.now(UTC).date().isoformat(),
    }
    summary = summarize(records, tasks, metadata)
    (args.out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / f"{name}.md").write_text(render_markdown(summary, f"Eval: {name}"))
    print(
        f"execution accuracy {summary['execution_accuracy']:.1%} over "
        f"{summary['n_runs_total']} runs; wrote {args.out_dir / name}.{{json,md}}"
    )
    return 0
