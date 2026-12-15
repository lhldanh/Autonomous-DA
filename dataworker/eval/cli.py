"""``python -m dataworker.eval --solver naive --runs 3``"""

from __future__ import annotations

import argparse
import fnmatch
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
from dataworker.eval.judge import LlmJudge, calibrate_records
from dataworker.eval.paired import compare_files, render_comparison
from dataworker.eval.pipeline_solver import PipelineSolver
from dataworker.eval.results import ResultFileError
from dataworker.eval.runner import (
    Pricing,
    RunRecord,
    load_records,
    render_markdown,
    run_eval,
    summarize,
)
from dataworker.eval.solvers import NaiveText2SqlSolver, Solver, render_schema
from dataworker.eval.stats import DEFAULT_BOOTSTRAP, DEFAULT_SEED
from dataworker.eval.tasks import (
    REPO_ROOT,
    GoldTask,
    dataset_counts_sha256,
    load_tasks,
    task_set_sha256,
)
from dataworker.llm import InMemoryUsageRecorder, get_chat_model
from dataworker.pipeline.config import PipelineConfig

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


def _held_out_fewshot(tasks: list[GoldTask]) -> Any:
    """The few-shot store minus any example whose question is a gold task's question."""
    from dataworker.text2sql import FewShotStore

    gold = {" ".join(t.question.lower().split()) for t in tasks}
    store = FewShotStore.load()
    return FewShotStore(
        e for e in store.examples if " ".join(e.question.lower().split()) not in gold
    )


def build_solver(
    name: str,
    connector: Connector,
    settings: Settings,
    *,
    tasks: list[GoldTask] | None = None,
    answer_source: str = "artifact",
    clarification: str = "assume",
    pipeline_config: PipelineConfig | None = None,
) -> tuple[Solver, Any]:
    if name not in ("naive", "pipeline"):
        raise SystemExit(f"unknown solver {name!r}; available: naive, pipeline")
    recorder = InMemoryUsageRecorder()
    if name == "naive":
        model = get_chat_model(settings, recorder=recorder, caller="naive_text2sql")
        return NaiveText2SqlSolver(model, recorder, render_schema(connector)), recorder

    from dataworker.sql import SchemaCatalog
    from dataworker.text2sql import CatalogDescriptions, SchemaIndex, SchemaLinker
    from dataworker.text2sql.semantic import default_layer

    def model_factory(run_id: str):
        return lambda caller: get_chat_model(
            settings, recorder=recorder, run_id=run_id, caller=caller
        )

    model_factory("probe")("probe")  # fail on missing LLM settings before the first run
    solver = PipelineSolver(
        connector,
        model_factory,
        answer_source="report" if answer_source == "report" else "artifact",
        clarification="ask"
        if clarification == "ask"
        else "off"
        if clarification == "off"
        else "assume",
        usage_recorder=recorder,
        pipeline_kwargs={
            "linker": SchemaLinker(
                SchemaIndex(CatalogDescriptions.olist(), SchemaCatalog.from_connector(connector))
            ),
            "semantic": default_layer(),
            "fewshot": _held_out_fewshot(tasks or []),
            **({"config": pipeline_config} if pipeline_config is not None else {}),
        },
    )
    return solver, recorder


def compare_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dataworker.eval compare",
        description="Paired comparison of two result summaries (markdown table on stdout).",
    )
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="bootstrap seed (default 0)")
    p.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP, help="bootstrap resamples")
    args = p.parse_args(argv)
    try:
        result = compare_files(args.a, args.b, seed=args.seed, n_boot=args.bootstrap)
    except (ResultFileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render_comparison(result))
    return 0


def calibrate_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dataworker.eval calibrate",
        description="Agreement of the optional LLM judge with execution accuracy (JSONL dump).",
    )
    p.add_argument("jsonl", type=Path)
    args = p.parse_args(argv)
    print(json.dumps(calibrate_records(load_records(args.jsonl)), indent=2))
    return 0


def select_tasks(tasks: list[GoldTask], patterns: list[str] | None) -> list[GoldTask]:
    """Tasks whose id matches any glob pattern (a plain id is a pattern that matches itself)."""
    if not patterns:
        return tasks
    chosen = [t for t in tasks if any(fnmatch.fnmatchcase(t.id, pat) for pat in patterns)]
    unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(t.id, p) for t in tasks)]
    if unmatched:
        raise SystemExit(f"no task matches: {', '.join(unmatched)}")
    return chosen


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare":
        return compare_main(argv[1:])
    if argv and argv[0] == "calibrate":
        return calibrate_main(argv[1:])
    p = argparse.ArgumentParser(prog="python -m dataworker.eval", description=__doc__)
    p.add_argument("--solver", default="naive")
    p.add_argument("--runs", type=int, default=3, help="runs per task (default 3)")
    p.add_argument(
        "--tasks", nargs="*", metavar="GLOB", help="only task ids matching these globs (t0*, t12_*)"
    )
    p.add_argument("--seed", type=int, help="shuffle task order per run and seed the CIs")
    p.add_argument(
        "--judge",
        action="store_true",
        help="also score report quality with an LLM judge (pipeline solver only; never pass/fail)",
    )
    p.add_argument(
        "--answer-source",
        choices=["artifact", "report"],
        default="artifact",
        help="pipeline solver: take the answer from the result table (default) or the report",
    )
    p.add_argument(
        "--clarification",
        choices=["assume", "ask", "off"],
        default="assume",
        help="pipeline solver: non-interactive; assume defaults and record it (default)",
    )
    p.add_argument("--name", help="result name; default <solver>_<UTC timestamp>")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--price-in", type=float, help="USD per 1M input tokens (optional)")
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens (optional)")
    args = p.parse_args(argv)

    tasks = select_tasks(load_tasks(), args.tasks)
    if args.judge and args.solver != "pipeline":
        raise SystemExit("--judge needs --solver pipeline (the judge reads the final report)")
    settings = Settings()
    connector, connector_desc = build_olist_connector()
    pricing = (
        Pricing(args.price_in, args.price_out)
        if args.price_in is not None and args.price_out is not None
        else None
    )
    try:
        solver, _ = build_solver(
            args.solver,
            connector,
            settings,
            tasks=tasks,
            answer_source=args.answer_source,
            clarification=args.clarification,
        )
        judge = (
            LlmJudge(
                get_chat_model(
                    settings, recorder=InMemoryUsageRecorder(), run_id="judge", caller="eval_judge"
                )
            )
            if args.judge
            else None
        )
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
            judge=judge,
            seed=args.seed,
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
        "runs_requested": args.runs,
        "seed": args.seed,
        "answer_source": args.answer_source if args.solver == "pipeline" else None,
        "clarification_mode": args.clarification if args.solver == "pipeline" else None,
        "llm_judge": "on (report quality only; not used for pass/fail)" if args.judge else "off",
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
