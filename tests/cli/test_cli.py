from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from dataworker.cli import FIXTURE_SCHEMA, FIXTURE_VERSION, main
from dataworker.cli.app import NEEDS_INPUT, PARTIAL, USAGE
from dataworker.events import InMemoryEventSink
from dataworker.orchestrator import BudgetConfig, GraphState, NodeResult
from tests.cli.conftest import FakeTty, OfflineRuntime
from tests.pipeline.fakes import new_model, plan_reply, sql_reply

COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
OBJECTIVE = "Which order statuses are most common?"


def good_model():
    return new_model(
        plan=[plan_reply(("s1", "Count orders per status", []))], generate=[sql_reply(COUNT_SQL)]
    )


def cli(runtime: OfflineRuntime, *argv: str, stdin: io.StringIO | None = None) -> int:
    return main(list(argv), runtime_factory=lambda _args: runtime, stdin=stdin or io.StringIO())


def test_run_prints_the_report(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())

    code = cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_cli_1")

    out, err = capsys.readouterr()
    assert code == 0
    assert out.startswith(f"# Report: {OBJECTIVE}")
    assert COUNT_SQL in out and "```sql" in out
    assert "run run_cli_1: succeeded" in err
    assert rt.described == 0  # --yes: no confirmation text


def test_run_json_output(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())

    code = cli(rt, "run", OBJECTIVE, "--yes", "--json")

    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["status"] == "succeeded" and data["report_kind"] == "full"
    assert data["run_id"].startswith("run_") and COUNT_SQL in data["report"]


def test_fresh_run_id_each_time(tmp_runtime, capsys):
    rt = tmp_runtime(
        new_model(
            plan=[plan_reply(("s1", "Count orders per status", []))] * 2,
            generate=[sql_reply(COUNT_SQL)] * 2,
        )
    )
    ids = set()
    for _ in range(2):
        cli(rt, "run", OBJECTIVE, "--yes", "--json")
        ids.add(json.loads(capsys.readouterr().out)["run_id"])
    assert len(ids) == 2


def test_run_needs_confirmation_without_a_terminal(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())

    code = cli(rt, "run", OBJECTIVE)

    assert code == USAGE and "pass --yes" in capsys.readouterr().err
    assert rt.model.seen == []


@pytest.mark.parametrize(("answer", "ran"), [("y\n", True), ("n\n", False), ("\n", False)])
def test_run_interactive_confirmation(tmp_runtime, capsys, answer, ran):
    rt = tmp_runtime(good_model())

    code = cli(rt, "run", OBJECTIVE, stdin=FakeTty(answer))

    out = capsys.readouterr().out
    assert "offline fakes (no network)" in out and f"Objective: {OBJECTIVE}" in out
    assert (code == 0) is ran
    assert bool(rt.model.seen) is ran


def test_run_rejects_empty_and_oversized_objectives(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())
    assert cli(rt, "run", "   ", "--yes") == USAGE
    assert cli(rt, "run", "x" * 2001, "--yes") == USAGE
    assert rt.model.seen == []


def test_partial_run_exit_code(tmp_runtime, capsys):
    model = new_model(
        plan=[plan_reply(("s1", "Count orders", []))],
        generate=[sql_reply("SELECT nope FROM orders")],
        repair=[sql_reply("SELECT nada FROM orders"), sql_reply("SELECT zip FROM orders")],
    )
    rt = tmp_runtime(model, budgets=BudgetConfig(max_retries_total=0))

    code = cli(rt, "run", OBJECTIVE, "--yes")

    out, err = capsys.readouterr()
    assert code == PARTIAL
    assert "Partial report" in out and ": partial" in err


def test_failed_run_reports_a_redacted_error(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())

    def boom(*_a, **_k):
        raise RuntimeError("connect failed password=hunter2 key sk-abcdefghijklmnop1234")

    rt.run = boom  # type: ignore[method-assign]

    code = cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_x")

    err = capsys.readouterr().err
    assert code == 1
    assert "sk-abcdefghijklmnop1234" not in err
    assert "trace run_x" in err


def test_clarification_without_a_terminal_exits_3(tmp_runtime, capsys):
    def understand(state: GraphState, /) -> NodeResult:
        return NodeResult(needs_clarification=True, clarification_question="Which period?")

    rt = tmp_runtime(good_model(), understand=understand)

    code = cli(rt, "run", OBJECTIVE, "--yes")

    assert code == NEEDS_INPUT and "Which period?" in capsys.readouterr().err
    assert rt.model.seen == []


def test_clarification_is_asked_on_a_terminal(tmp_runtime, capsys):
    def understand(state: GraphState, /) -> NodeResult:
        asked = state.clarification_answer is not None
        return NodeResult(needs_clarification=not asked, clarification_question="Which period?")

    rt = tmp_runtime(good_model(), understand=understand)

    code = cli(rt, "run", OBJECTIVE, stdin=FakeTty("y\n2017\n"))

    out = capsys.readouterr().out
    assert code == 0 and "Which period?" in out and "# Report" in out


def test_answer_command_resumes_a_paused_run(tmp_runtime, capsys):
    def understand(state: GraphState, /) -> NodeResult:
        asked = state.clarification_answer is not None
        return NodeResult(needs_clarification=not asked, clarification_question="Which period?")

    rt = tmp_runtime(good_model(), understand=understand)
    assert cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_a") == NEEDS_INPUT
    capsys.readouterr()

    code = cli(rt, "answer", "run_a", "2017")

    assert code == 0 and "# Report" in capsys.readouterr().out
    assert cli(rt, "answer", "run_a", "  ") == USAGE


def test_run_with_trace_flag(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())

    cli(rt, "run", OBJECTIVE, "--yes", "--trace", "--run-id", "run_t")

    out = capsys.readouterr().out
    assert "Run run_t: complete" in out and "run_sql" in out


def test_trace_command(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())
    cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_tr")
    capsys.readouterr()

    code = cli(rt, "trace", "run_tr")

    out = capsys.readouterr().out
    assert code == 0
    assert out.splitlines()[0].startswith("Run run_tr: complete")
    for phase in ("understand", "explore", "plan", "execute", "verify", "report"):
        assert phase in out
    assert f"run_sql r1.s1 try 1: {COUNT_SQL}" in out
    assert "3 rows" in out and "plan rev 1: 1 steps" in out


def test_trace_json_and_unknown_run(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())
    cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_j")
    capsys.readouterr()

    assert cli(rt, "trace", "run_j", "--json") == 0
    events = json.loads(capsys.readouterr().out)
    assert events[0]["seq"] == 1 and {"type", "node", "payload", "duration_ms"} <= set(events[0])

    assert cli(rt, "trace", "run_missing") == 1
    assert cli(rt, "trace") == USAGE


def test_export_fixture_roundtrip(tmp_runtime, tmp_path: Path, capsys):
    rt = tmp_runtime(good_model())
    cli(rt, "run", OBJECTIVE, "--yes", "--run-id", "run_fx")
    capsys.readouterr()
    cli(rt, "trace", "run_fx")
    live = capsys.readouterr().out
    out_path = tmp_path / "demo" / "run.json"

    code = cli(rt, "export-fixture", "run_fx", "--out", str(out_path))

    assert code == 0
    data = json.loads(out_path.read_text())
    assert data["schema"] == FIXTURE_SCHEMA and data["version"] == FIXTURE_VERSION == 1
    run = data["run"]
    assert run["id"] == "run_fx" and run["objective"] == OBJECTIVE and run["outcome"] == "complete"
    assert COUNT_SQL in run["report_markdown"] and run["report_kind"] == "full"
    first = data["events"][0]
    assert first["t_ms"] == 0 and "idempotency_key" not in first and "ts" not in first
    sql_result = next(e for e in data["events"] if e["payload"].get("status") == "ok")
    assert sql_result["payload"]["head"][0] == ["delivered", 3]

    # the fixture renders to the same timeline as the live run (offsets aside)
    assert cli(rt, "trace", "--fixture", str(out_path)) == 0
    replay = capsys.readouterr().out

    def strip_offsets(text: str) -> list[str]:
        return [" ".join(line.split()[:1] + line.split()[2:]) for line in text.splitlines()[2:]]

    assert strip_offsets(replay) == strip_offsets(live)


def test_export_fixture_is_scrubbed_even_if_the_sink_was_not(tmp_runtime, tmp_path: Path):
    sink = InMemoryEventSink(redactor=lambda v: v)  # a sink that stores payloads verbatim
    rt = tmp_runtime(good_model(), sink=sink)
    secret = "sk-abcdefghijklmnop1234"
    cli(rt, "run", f"Count orders (key {secret})", "--yes", "--run-id", "run_sec")
    assert secret in json.dumps([e.payload for e in sink.list_events("run_sec")])
    out_path = tmp_path / "f.json"

    assert cli(rt, "export-fixture", "run_sec", "--out", str(out_path)) == 0

    text = out_path.read_text()
    assert secret not in text and "[REDACTED]" in text


def test_export_unknown_run_and_bad_fixture(tmp_runtime, tmp_path: Path, capsys):
    rt = tmp_runtime(good_model())
    assert cli(rt, "export-fixture", "nope", "--out", str(tmp_path / "x.json")) == 1
    assert not (tmp_path / "x.json").exists()

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": FIXTURE_SCHEMA, "version": 99, "run": {}, "events": []}))
    assert cli(rt, "trace", "--fixture", str(bad)) == USAGE
    assert "unsupported fixture version" in capsys.readouterr().err
    assert cli(rt, "trace", "--fixture", str(tmp_path / "missing.json")) == USAGE


@pytest.mark.parametrize(
    ("argv", "interactive"), [(["run", "x"], True), (["run", "x", "-y"], False)]
)
def test_default_runtime_is_interactive_unless_yes(monkeypatch, argv, interactive):
    import dataworker.cli.runtime as runtime_mod
    from dataworker.cli.app import build_parser, default_runtime_factory

    seen: dict[str, object] = {}
    monkeypatch.setattr(runtime_mod, "PostgresRuntime", lambda **kw: seen.update(kw))

    default_runtime_factory(build_parser().parse_args(argv))

    assert seen["interactive"] is interactive


def test_dataset_flags_default_to_olist(monkeypatch):
    from dataworker.cli.app import build_parser

    monkeypatch.delenv("DATAWORKER_DATASET", raising=False)
    monkeypatch.delenv("NYC_TAXI_ROOT", raising=False)
    args = build_parser().parse_args(["run", "x"])
    assert args.dataset == "olist"
    assert args.data_root.parts[-3:] == ("nyc_taxi", "trips") or args.data_root.name == "trips"


def test_dataset_flags_and_env(monkeypatch):
    from dataworker.cli.app import build_parser

    args = build_parser().parse_args(["run", "x", "--dataset", "nyc_taxi", "--data-root", "/d/t"])
    assert (args.dataset, args.data_root) == ("nyc_taxi", Path("/d/t"))
    assert build_parser().parse_args(["answer", "r", "t", "--dataset", "nyc_taxi"]).dataset == (
        "nyc_taxi"
    )
    monkeypatch.setenv("DATAWORKER_DATASET", "nyc_taxi")
    monkeypatch.setenv("NYC_TAXI_ROOT", "/env/trips")
    args = build_parser().parse_args(["run", "x"])
    assert (args.dataset, args.data_root) == ("nyc_taxi", Path("/env/trips"))


def test_unknown_dataset_is_a_usage_error(tmp_runtime, capsys):
    rt = tmp_runtime(good_model())
    assert cli(rt, "run", "x", "--yes", "--dataset", "mystery") == USAGE
    assert "unknown dataset" in capsys.readouterr().err


def test_default_runtime_passes_the_dataset(monkeypatch):
    import dataworker.cli.runtime as runtime_mod
    from dataworker.cli.app import build_parser, default_runtime_factory

    seen: dict[str, object] = {}
    monkeypatch.setattr(runtime_mod, "PostgresRuntime", lambda **kw: seen.update(kw))
    argv = ["run", "x", "-y", "--dataset", "nyc_taxi", "--data-root", "/d/t"]
    default_runtime_factory(build_parser().parse_args(argv))
    assert seen["dataset"] == "nyc_taxi"
    assert seen["data_root"] == Path("/d/t")
    assert seen["pipeline_config"].scan_budget_bytes == 8 * 1024**3  # type: ignore[attr-defined]


def test_scan_budget_defaults_per_dataset(monkeypatch):
    from dataworker.cli.app import build_parser, config_from_args

    monkeypatch.delenv("PIPELINE_SCAN_BUDGET_BYTES", raising=False)
    parse = build_parser().parse_args
    assert config_from_args(parse(["run", "x"])).scan_budget_bytes == 50 * 1024**3
    assert (
        config_from_args(parse(["run", "x", "--dataset", "nyc_taxi"])).scan_budget_bytes
        == 8 * 1024**3
    )
    explicit = parse(["run", "x", "--dataset", "nyc_taxi", "--scan-budget-gib", "2"])
    assert config_from_args(explicit).scan_budget_bytes == 2 * 1024**3
    monkeypatch.setenv("PIPELINE_SCAN_BUDGET_BYTES", "12345")
    assert config_from_args(parse(["run", "x", "--dataset", "nyc_taxi"])).scan_budget_bytes == 12345
