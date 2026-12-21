"""``python -m dataworker.cli run | trace | export-fixture`` (stdlib argparse, no new dependency).

The commands are written against a small `Runtime` protocol so the whole CLI runs offline in
tests with fakes; `dataworker.cli.runtime.PostgresRuntime` is the real one (Postgres + Spark JDBC
+ an OpenAI-compatible model) and is only imported when a command needs it.

Exit codes: 0 done, 1 run failed, 2 usage error or not confirmed, 3 a clarification is pending
(answer it with ``answer RUN_ID TEXT``), 4 finished with a partial report.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, TextIO

from dataworker.cli.datasets import (
    DATASETS,
    data_root_default,
    dataset_default,
    dataset_spec,
    validate,
)
from dataworker.cli.fixture import FixtureError, build_fixture, load_fixture, write_fixture
from dataworker.cli.trace import events_as_json, render_trace
from dataworker.events import EventRecord, default_redact
from dataworker.orchestrator.state import MAX_OBJECTIVE
from dataworker.pipeline import Pipeline, PipelineResult
from dataworker.pipeline.config import PipelineConfig
from dataworker.runs import RunManager, derive_run_id

OK, FAILED, USAGE, NEEDS_INPUT, PARTIAL = 0, 1, 2, 3, 4
Ask = Callable[[str], str | None]  # clarification question -> answer (None: cannot ask)


class Runtime(Protocol):
    """What the CLI needs from the outside world."""

    def describe(self) -> str:
        """One line shown before a run (model, data source); never contains secrets."""
        ...

    def run(self, objective: str, *, run_id: str, ask: Ask) -> PipelineResult: ...

    def answer(self, run_id: str, text: str, *, ask: Ask) -> PipelineResult:
        """Reply to the clarification a paused run is waiting for, then continue it."""
        ...

    def events(self, run_id: str) -> list[EventRecord]: ...


RuntimeFactory = Callable[[argparse.Namespace], Runtime]


def drive(
    pipeline: Pipeline,
    objective: str,
    ask: Ask,
    *,
    manager: RunManager | None = None,
    params: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> PipelineResult:
    """Run to completion, relaying clarification questions to `ask` until it declines."""
    result = pipeline.run(objective, manager=manager, params=params, run_config=run_config)
    return relay(pipeline, result, ask, manager=manager)


def relay(
    pipeline: Pipeline, result: PipelineResult, ask: Ask, *, manager: RunManager | None = None
) -> PipelineResult:
    """While `result` is a pending clarification, ask and resume; stop when `ask` declines."""
    while result.status == "paused" and result.question is not None:
        answer = ask(result.question)
        if answer is None:
            break
        result = pipeline.answer(answer, manager=manager)
    return result


def new_run_id(objective: str) -> str:
    return derive_run_id(objective, idempotency_key=uuid.uuid4().hex)


def _add_pipeline_flags(p: argparse.ArgumentParser) -> None:
    """Pipeline switches (`PipelineConfig`). Unset flags leave the PIPELINE_* environment and the
    documented defaults alone; `--no-X` switches an enabled default (or env value) off."""
    g = p.add_argument_group("pipeline (docs/pipeline.md)")
    flag = argparse.BooleanOptionalAction
    g.add_argument("--fanout", action=flag, default=None, help="parallel investigators (off)")
    g.add_argument("--max-parallel", type=int, metavar="N", help="investigators at once (3)")
    g.add_argument("--max-sql-calls", type=int, metavar="N", help="queries per investigator (12)")
    g.add_argument("--cache", action=flag, default=None, help="share identical SQL results (on)")
    g.add_argument("--toolset", action=flag, default=None, help="27-tool registry (on)")
    g.add_argument(
        "--scan-budget-gib", type=float, metavar="GIB", help="estimated scan, 0 = off (50)"
    )
    g.add_argument(
        "--llm-concurrency", type=int, metavar="N", help="in-flight LLM calls, 0 = off (4)"
    )
    g.add_argument(
        "--max-cost-usd", type=float, metavar="USD", help="dollar budget for the run (off)"
    )
    g.add_argument("--memory", action=flag, default=None, help="workspace memory in prompts (off)")
    g.add_argument("--reflect", action=flag, default=None, help="Reflect phase (off)")
    g.add_argument(
        "--synthesis", action=flag, default=None, help="grounded Answer section in the report (off)"
    )
    g.add_argument(
        "--verifier-agent", action=flag, default=None, help="isolated verifier agent (off)"
    )
    g.add_argument("--critic", action=flag, default=None, help="L2 LLM critic (off)")
    g.add_argument("--verify-step", action=flag, default=None, help="L1 step checks (on)")
    g.add_argument("--verify-finding", action=flag, default=None, help="L2 finding checks (on)")
    g.add_argument("--verify-report", action=flag, default=None, help="L3 report audit (on)")


def _add_dataset_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data source")
    g.add_argument(
        "--dataset",
        default=dataset_default(),
        metavar="{" + ",".join(DATASETS) + "}",
        help="data to analyse (olist; env DATAWORKER_DATASET); nyc_taxi lowers the scan budget",
    )
    g.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default(),
        help="nyc_taxi Parquet table (data/nyc_taxi/trips; env NYC_TAXI_ROOT)",
    )


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """`PipelineConfig` from the environment and settings, overridden by the flags given."""
    overrides: dict[str, Any] = {}
    for dest, field in (
        ("fanout", "fanout"),
        ("max_parallel", "max_parallel_investigators"),
        ("max_sql_calls", "max_sql_calls"),
        ("cache", "shared_cache"),
        ("toolset", "toolset"),
        ("llm_concurrency", "llm_max_concurrency"),
        ("memory", "memory"),
        ("reflect", "reflect"),
        ("synthesis", "synthesis"),
        ("verifier_agent", "verifier_agent"),
        ("critic", "critic"),
        ("verify_step", "verify_step"),
        ("verify_finding", "verify_finding"),
        ("verify_report", "verify_report"),
    ):
        value = getattr(args, dest, None)
        if value is not None:
            overrides[field] = value
    usd = getattr(args, "max_cost_usd", None)
    if usd is not None:
        overrides["max_cost_usd"] = usd
    gib = getattr(args, "scan_budget_gib", None)
    if gib is not None:
        overrides["scan_budget_bytes"] = int(gib * 1024**3)
    else:  # the dataset's own default, unless PIPELINE_SCAN_BUDGET_BYTES is set
        default = dataset_spec(getattr(args, "dataset", None) or "olist").scan_budget_bytes
        if default is not None and "scan_budget_bytes" not in PipelineConfig().model_fields_set:
            overrides["scan_budget_bytes"] = default
    return PipelineConfig.from_settings(**overrides)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m dataworker.cli", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an analysis objective end to end")
    run.add_argument("objective", help="the question or analysis to perform")
    run.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    run.add_argument("--run-id", help="use this run id (default: a fresh one)")
    run.add_argument("--json", action="store_true", help="print one JSON object, not markdown")
    run.add_argument("--trace", action="store_true", help="print the event timeline afterwards")
    run.add_argument(
        "--artifacts-dir", type=Path, default=Path(".dataworker/artifacts"), help="result store"
    )

    _add_dataset_flags(run)
    _add_pipeline_flags(run)

    answer = sub.add_parser("answer", help="answer the clarification a paused run is waiting for")
    answer.add_argument("run_id")
    answer.add_argument("text", help='the reply, e.g. an option id such as "b" or free text')
    answer.add_argument("--json", action="store_true", help="print one JSON object, not markdown")
    answer.add_argument("--trace", action="store_true", help="print the event timeline afterwards")
    answer.add_argument(
        "--artifacts-dir", type=Path, default=Path(".dataworker/artifacts"), help="result store"
    )
    _add_dataset_flags(answer)

    trace = sub.add_parser("trace", help="print the event timeline of a run")
    trace.add_argument("run_id", nargs="?", help="run id (omit with --fixture)")
    trace.add_argument("--fixture", type=Path, help="render an exported fixture instead")
    trace.add_argument("--json", action="store_true", help="events as JSON")
    trace.add_argument("-v", "--verbose", action="store_true", help="show redacted payloads")

    export = sub.add_parser("export-fixture", help="save a run as a replay demo fixture")
    export.add_argument("run_id")
    export.add_argument("--out", type=Path, required=True, help="output .json path")
    return p


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _ask_user(stdin: TextIO, stdout: TextIO) -> Ask:
    def ask(question: str) -> str | None:
        stdout.write(f"\nThe analyst needs a clarification: {question}\n> ")
        stdout.flush()
        line = stdin.readline()
        return line.strip() or None if line else None

    return ask


def _confirm(runtime: Runtime, objective: str, stdin: TextIO, stdout: TextIO) -> bool:
    stdout.write(f"{runtime.describe()}\nObjective: {objective}\nRun now? [y/N] ")
    stdout.flush()
    return stdin.readline().strip().lower() in ("y", "yes")


def cmd_run(args: argparse.Namespace, runtime: Runtime, stdin: TextIO, stdout: TextIO) -> int:
    objective = " ".join(args.objective.split())
    if not objective:
        _err("error: the objective is empty")
        return USAGE
    if len(objective) > MAX_OBJECTIVE:
        _err(f"error: the objective is {len(objective)} characters; the limit is {MAX_OBJECTIVE}")
        return USAGE
    interactive = stdin.isatty() and not args.yes
    if not args.yes:
        if not stdin.isatty():
            _err("error: not a terminal; pass --yes to run without confirmation")
            return USAGE
        if not _confirm(runtime, objective, stdin, stdout):
            _err("aborted")
            return USAGE
    run_id = args.run_id or new_run_id(objective)
    ask: Ask = _ask_user(stdin, stdout) if interactive else (lambda _q: None)
    try:
        result = runtime.run(objective, run_id=run_id, ask=ask)
    except Exception as exc:
        message = str(default_redact(f"{type(exc).__name__}: {exc}"))
        _err(f"error: run {run_id} failed: {message}")
        _err(f"see what happened: python -m dataworker.cli trace {run_id}")
        return FAILED

    return _finish(args, runtime, run_id, result, stdout)


def _finish(
    args: argparse.Namespace, runtime: Runtime, run_id: str, result: PipelineResult, stdout: TextIO
) -> int:
    if args.json:
        stdout.write(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "status": result.status,
                    "report_kind": result.report_kind,
                    "report": result.report,
                    "question": result.question,
                    "errors": list(result.errors),
                },
                indent=2,
            )
            + "\n"
        )
    elif result.status == "paused":
        _err(f"run {run_id} needs a clarification: {result.question}")
    else:
        stdout.write((result.report or "") + "\n")
        _err(f"run {run_id}: {result.status}")
    if args.trace:
        out = sys.stderr if args.json else stdout
        out.write("\n" + render_trace(runtime.events(run_id)) + "\n")
    return {"succeeded": OK, "partial": PARTIAL, "paused": NEEDS_INPUT}.get(result.status, FAILED)


def cmd_answer(args: argparse.Namespace, runtime: Runtime, stdin: TextIO, stdout: TextIO) -> int:
    text = " ".join(args.text.split())
    if not text:
        _err("error: the answer is empty")
        return USAGE
    ask: Ask = _ask_user(stdin, stdout) if stdin.isatty() else (lambda _q: None)
    try:
        result = runtime.answer(args.run_id, text, ask=ask)
    except Exception as exc:
        message = str(default_redact(f"{type(exc).__name__}: {exc}"))
        _err(f"error: run {args.run_id} failed: {message}")
        _err(f"see what happened: python -m dataworker.cli trace {args.run_id}")
        return FAILED
    return _finish(args, runtime, args.run_id, result, stdout)


def cmd_trace(args: argparse.Namespace, get_runtime: Callable[[], Runtime], out: TextIO) -> int:
    if args.fixture is not None:
        try:
            events = load_fixture(args.fixture).events
        except (OSError, FixtureError) as exc:
            _err(f"error: {exc}")
            return USAGE
    elif args.run_id:
        events = get_runtime().events(args.run_id)
        if not events:
            _err(f"error: no events recorded for run {args.run_id!r}")
            return FAILED
    else:
        _err("error: give a run id or --fixture")
        return USAGE
    if args.json:
        out.write(json.dumps(events_as_json(events), indent=2) + "\n")
    else:
        out.write(render_trace(events, verbose=args.verbose) + "\n")
    return OK


def cmd_export(args: argparse.Namespace, get_runtime: Callable[[], Runtime]) -> int:
    events = get_runtime().events(args.run_id)
    if not events:
        _err(f"error: no events recorded for run {args.run_id!r}")
        return FAILED
    try:
        fixture = build_fixture(events)
        write_fixture(args.out, fixture)
    except (OSError, FixtureError) as exc:
        _err(f"error: {exc}")
        return FAILED
    run = fixture["run"]
    _err(f"wrote {args.out}: {len(fixture['events'])} events, outcome {run['outcome']}")
    return OK


def default_runtime_factory(args: argparse.Namespace) -> Runtime:
    from dataworker.cli.runtime import PostgresRuntime

    return PostgresRuntime(
        artifacts_dir=getattr(args, "artifacts_dir", Path(".dataworker/artifacts")),
        pipeline_config=config_from_args(args),
        dataset=getattr(args, "dataset", "olist"),
        data_root=getattr(args, "data_root", None),
        # --yes: never pause, apply each question's default and say so in the report
        interactive=not getattr(args, "yes", False),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime_factory: RuntimeFactory = default_runtime_factory,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    in_stream: TextIO = stdin if stdin is not None else sys.stdin
    out_stream: TextIO = stdout if stdout is not None else sys.stdout
    cache: list[Runtime] = []
    if args.command in ("run", "answer"):
        try:
            validate(args.dataset)
        except ValueError as exc:
            _err(f"error: {exc}")
            return USAGE

    def get_runtime() -> Runtime:
        if not cache:
            cache.append(runtime_factory(args))
        return cache[0]

    if args.command == "run":
        return cmd_run(args, get_runtime(), in_stream, out_stream)
    if args.command == "answer":
        return cmd_answer(args, get_runtime(), in_stream, out_stream)
    if args.command == "trace":
        return cmd_trace(args, get_runtime, out_stream)
    return cmd_export(args, get_runtime)
