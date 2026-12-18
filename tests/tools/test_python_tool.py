"""execute_python through the gateway: fake sandbox for logic, local sandbox end to end."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore, Provenance
from dataworker.sandbox import (
    ENV_FLAG,
    ErrorKind,
    FakeResponse,
    FakeSandbox,
    LocalSubprocessSandbox,
    Sandbox,
    SandboxLimits,
)
from dataworker.tools import (
    Agent,
    Phase,
    PolicyGateway,
    RunContext,
    ToolError,
    ToolRegistry,
    ToolResult,
)
from dataworker.tools.python_tool import (
    TOOL_NAME,
    python_call_budget,
    python_observation,
    register_python_tools,
)

RUN = "run-py"
PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x08\x08\x02\x00\x00\x00"
    b"\x00\x00\x00\x00"
)
SECRET_CODE = "SECRET_MARKER_ALGORITHM = 42"


def put(store: LocalArtifactStore, df: pl.DataFrame, run_id: str = RUN, tag: str = "x") -> str:
    prov = Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="test",
        dialect="spark",
        tables=[],
        columns=df.columns,
        started_at="2026-01-01T00:00:00Z",
        elapsed_ms=1,
        row_count=df.height,
        row_cap=1000,
        truncated=False,
        limit_enforced=None,
        executor_version="test",
        query_id=f"{run_id}-{tag}",
    )
    return store.put(df, prov).artifact_id


class Env:
    def __init__(self, tmp_path: Path, sandbox: Sandbox, **kw: object) -> None:
        self.store = LocalArtifactStore(tmp_path / "artifacts")
        self.blobs = tmp_path / "blobs"
        self.registry = ToolRegistry()
        register_python_tools(self.registry, self.store, sandbox, blob_dir=self.blobs, **kw)  # type: ignore[arg-type]
        self.sink = InMemoryEventSink()
        self.gateway = PolicyGateway(self.registry, self.sink, hooks=[python_call_budget(3)])
        self.ctx = RunContext(RUN)
        self.orders = put(self.store, pl.DataFrame({"id": [1, 2, 3], "amount": [1.0, 2.0, 3.0]}))

    def call(self, args: object, agent: str = Agent.INVESTIGATOR, phase: Phase = Phase.EXECUTE):
        return self.gateway.call(agent, phase, TOOL_NAME, args, self.ctx)

    def args(self, code: str = "pass", **kw: object) -> dict[str, object]:
        base: dict[str, object] = {
            "code": code,
            "inputs": {"orders": self.orders},
            "purpose": "compute a total",
        }
        base.update(kw)
        return base


def fake_env(tmp_path: Path, *responses: object, **kw: object) -> tuple[Env, FakeSandbox]:
    fake = FakeSandbox(*responses)  # type: ignore[arg-type]
    return Env(tmp_path, fake, **kw), fake


def test_happy_path_converts_outputs_into_artifacts(tmp_path: Path) -> None:
    resp = FakeResponse(
        stdout="total 6.0\n",
        files={
            "totals.parquet": pl.DataFrame({"total": [6.0], "n": [3]}),
            "meta.json": {"k": 1},
            "chart.png": PNG,
        },
    )
    env, fake = fake_env(tmp_path, resp)
    out = env.call(env.args(SECRET_CODE))
    assert isinstance(out, ToolResult), out
    assert fake.calls[0].inputs["orders"].artifact_id == env.orders
    assert fake.calls[0].code == SECRET_CODE
    by_name = {o["name"]: o for o in out.data["outputs"]}
    table = by_name["totals"]
    assert table["kind"] == "table" and table["row_count"] == 1
    assert [c["name"] for c in table["columns"]] == ["total", "n"]
    assert table["head"] == [[6.0, 3]]
    new_id = table["artifact_id"]
    assert env.store.read_table(new_id).to_dicts() == [{"total": 6.0, "n": 3}]
    prov = env.store.read_provenance(new_id)
    assert prov.tables == [env.orders] and prov.dialect == "python"
    assert by_name["meta"]["value"] == {"k": 1}
    assert by_name["chart"]["kind"] == "image" and "16x8" in by_name["chart"]["note"]
    assert (env.blobs / f"{by_name['chart']['artifact_id']}.png").read_bytes() == PNG
    assert out.data["stdout"].strip() == "total 6.0"
    assert new_id in out.artifact_ids and len(out.artifact_ids) == 3
    # outputs are charged to the row budget and the new artifact can feed the next call
    assert env.ctx.rows_returned == 1
    fake.enqueue(FakeResponse())
    again = env.call(env.args(inputs={"prev": new_id}))
    assert isinstance(again, ToolResult)


def test_events_redact_code_and_stdout(tmp_path: Path) -> None:
    resp = FakeResponse(stdout="PRIVATE-STDOUT 123", files={"t.parquet": pl.DataFrame({"a": [1]})})
    env, _ = fake_env(tmp_path, resp)
    out = env.call(env.args(SECRET_CODE))
    assert isinstance(out, ToolResult)
    events = env.sink.list_events(RUN)
    assert [e.event_type for e in events] == [EventType.TOOL_CALL, EventType.TOOL_RESULT]
    blob = json.dumps([e.payload for e in events])
    assert "SECRET_MARKER" not in blob and "PRIVATE-STDOUT" not in blob
    call = events[0].payload["args"]
    assert call["code_chars"] == len(SECRET_CODE) and len(call["code_sha256"]) == 64
    assert call["inputs"] == {"orders": env.orders} and call["purpose"]
    data = events[1].payload["data"]
    assert data["stdout_chars"] == len("PRIVATE-STDOUT 123")
    assert data["outputs"][0]["row_count"] == 1 and "head" not in data["outputs"][0]
    assert events[1].payload["artifact_ids"] == out.artifact_ids


def test_events_redact_errors_that_quote_code(tmp_path: Path) -> None:
    resp = FakeResponse(
        error_kind=ErrorKind.RUNTIME_ERROR,
        stderr='Traceback...\n  File "<sandbox>", line 1\n    SECRET_MARKER_ALGORITHM = 4/0\n'
        "ZeroDivisionError: division by zero",
    )
    env, _ = fake_env(tmp_path, resp)
    out = env.call(env.args(SECRET_CODE))
    assert isinstance(out, ToolError) and out.code == "python_error" and out.repairable
    assert "ZeroDivisionError" in out.message  # the model needs it to repair the code
    ev = env.sink.list_events(RUN)[-1]
    assert ev.event_type is EventType.ERROR
    assert "SECRET_MARKER" not in json.dumps(ev.payload) and "ZeroDivision" not in json.dumps(
        ev.payload
    )
    assert ev.payload["code"] == "python_error" and ev.payload["message_chars"] > 0


def test_events_redact_malformed_and_oversize_arguments(tmp_path: Path) -> None:
    env, _ = fake_env(tmp_path)
    env.call("{not json " + SECRET_CODE)
    env.call(json.dumps(env.args(SECRET_CODE + " " * 20_000)))
    blob = json.dumps([e.payload for e in env.sink.list_events(RUN)])
    assert "SECRET_MARKER" not in blob


def test_redaction_failure_fails_closed(tmp_path: Path) -> None:
    env, _ = fake_env(tmp_path, FakeResponse())
    import dataclasses

    spec = env.registry.get(TOOL_NAME)

    def boom(kind: str, payload: dict) -> dict:  # type: ignore[type-arg]
        raise RuntimeError("bug")

    env.registry._tools[TOOL_NAME] = dataclasses.replace(spec, redact_event=boom)
    env.call(env.args(SECRET_CODE))
    blob = json.dumps([e.payload for e in env.sink.list_events(RUN)])
    assert "SECRET_MARKER" not in blob and "redaction failed" in blob


@pytest.mark.parametrize(
    ("kind", "code", "retryable"),
    [
        (ErrorKind.TIMEOUT, "python_timeout", False),
        (ErrorKind.OOM, "python_oom", False),
        (ErrorKind.OUTPUT_TOO_LARGE, "python_output_too_large", False),
        (ErrorKind.POLICY_VIOLATION, "python_policy_violation", False),
        (ErrorKind.BACKEND_UNAVAILABLE, "sandbox_unavailable", True),
    ],
)
def test_sandbox_errors_map_to_tool_errors(
    tmp_path: Path, kind: ErrorKind, code: str, retryable: bool
) -> None:
    env, _ = fake_env(tmp_path, FakeResponse(error_kind=kind, error_message="detail"))
    out = env.call(env.args())
    assert isinstance(out, ToolError)
    assert out.code == code and out.retryable is retryable and out.hint
    assert env.ctx.rows_returned == 0


def test_inputs_are_resolved_by_trusted_code(tmp_path: Path) -> None:
    env, fake = fake_env(tmp_path, FakeResponse())
    # the model cannot pass paths or traversal; only artifact ids
    for bad in ("/etc/passwd", "../x", "art-../../x", "orders.parquet"):
        out = env.call(env.args(inputs={"orders": bad}))
        assert isinstance(out, ToolError) and out.code == "invalid_arguments", bad
    out = env.call(env.args(inputs={"../evil": env.orders}))
    assert isinstance(out, ToolError) and out.code == "invalid_arguments"
    # unknown artifact and another run's artifact look the same
    other = put(env.store, pl.DataFrame({"a": [1]}), run_id="run-other")
    for aid in ("art-" + "0" * 20, other):
        out = env.call(env.args(inputs={"x": aid}))
        assert isinstance(out, ToolError) and out.code == "not_found" and out.repairable
    assert fake.calls == []  # none of them reached the sandbox


def test_input_size_limit(tmp_path: Path) -> None:
    env, fake = fake_env(tmp_path, FakeResponse(), max_input_rows=2)
    out = env.call(env.args())
    assert isinstance(out, ToolError) and out.code == "input_too_large"
    assert "SQL" in (out.hint or "") and fake.calls == []


def test_argument_limits(tmp_path: Path) -> None:
    env, _ = fake_env(tmp_path)
    assert env.call(env.args("x" * 9_000)).ok is False  # type: ignore[union-attr]
    assert env.call(env.args("")).ok is False  # type: ignore[union-attr]
    assert env.call({**env.args(), "timeout_s": 999}).ok is False  # type: ignore[union-attr]
    many = {f"i{i}": env.orders for i in range(9)}
    assert env.call(env.args(inputs=many)).ok is False  # type: ignore[union-attr]


def test_phase_and_agent_allowlist(tmp_path: Path) -> None:
    env, fake = fake_env(tmp_path, FakeResponse(), FakeResponse())
    for agent, phase in (
        (Agent.INVESTIGATOR, Phase.EXPLORE),
        (Agent.INVESTIGATOR, Phase.PLAN),
        (Agent.PLANNER, Phase.EXECUTE),
        (Agent.REPORTER, Phase.REPORT),
    ):
        out = env.call(env.args(), agent, phase)
        assert isinstance(out, ToolError) and out.code == "not_allowed", (agent, phase)
    assert fake.calls == []
    assert env.call(env.args(), Agent.INVESTIGATOR, Phase.EXECUTE).ok  # type: ignore[union-attr]
    assert env.call(env.args(), Agent.VERIFIER, Phase.VERIFY).ok  # type: ignore[union-attr]
    visible = {s.name for s in env.gateway.visible_tools(Agent.PLANNER, Phase.EXECUTE)}
    assert TOOL_NAME not in visible


def test_per_run_call_budget(tmp_path: Path) -> None:
    env, fake = fake_env(tmp_path, *[FakeResponse() for _ in range(5)])
    results = [env.call(env.args()) for _ in range(5)]
    assert [r.ok for r in results] == [True, True, True, False, False]
    refused = results[3]
    assert isinstance(refused, ToolError) and refused.code == "budget_exceeded"
    assert len(fake.calls) == 3


def test_unusable_outputs_are_skipped_not_fatal(tmp_path: Path) -> None:
    resp = FakeResponse(
        files={
            "ok.parquet": pl.DataFrame({"a": list(range(10))}),
            "notes.txt": "hello",
            "bad.parquet": b"not parquet",
            "bad.json": "{nope",
            "fake.png": b"not a png",
        }
    )
    env, _ = fake_env(tmp_path, resp, max_output_rows=4)
    out = env.call(env.args())
    assert isinstance(out, ToolResult)
    [table] = [o for o in out.data["outputs"] if o["kind"] == "table"]
    assert table["row_count"] == 4 and table["truncated"] is True and "cut" in table["note"]
    assert len(out.data["skipped"]) == 4
    assert any("notes.txt" in s and "unsupported" in s for s in out.data["skipped"])


def test_large_json_is_not_inlined(tmp_path: Path) -> None:
    env, _ = fake_env(tmp_path, FakeResponse(files={"big.json": {"v": "x" * 5_000}}))
    out = env.call(env.args())
    assert isinstance(out, ToolResult)
    [o] = out.data["outputs"]
    assert o["value"] is None and "too large" in o["note"] and o["artifact_id"].startswith("file-")


def test_python_observation_is_compact(tmp_path: Path) -> None:
    resp = FakeResponse(
        stdout="done " * 200, files={"t.parquet": pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})}
    )
    env, _ = fake_env(tmp_path, resp)
    out = env.call(env.args())
    assert isinstance(out, ToolResult)
    obs = python_observation(out.data)
    text = obs.render()
    assert "execute_python" in text and out.artifact_ids[0] in text and "rows=2" in text
    assert len(text) < 1_200
    assert python_observation({"stdout": "", "outputs": [], "artifact_ids": []}).render()


# -- end to end with the development sandbox ----------------------------------------------


@pytest.fixture
def local_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    monkeypatch.setenv(ENV_FLAG, "1")
    store_dir = tmp_path / "artifacts"
    sandbox = LocalSubprocessSandbox(LocalArtifactStore(store_dir))
    return Env(tmp_path, sandbox, limits=SandboxLimits(timeout_s=10, memory_mb=256))


def test_end_to_end_with_local_sandbox(local_env: Env) -> None:
    env = local_env
    code = (
        "df = inputs['orders']\n"
        "res = df.select(pl.col('amount').sum().alias('total'), pl.len().alias('n'))\n"
        "save_table('summary', res)\n"
        "save_json('stats', {'mean': df['amount'].mean()})\n"
        "print('mean', df['amount'].mean())\n"
    )
    out = env.call(env.args(code))
    assert isinstance(out, ToolResult), out
    assert "mean 2.0" in out.data["stdout"]
    by = {o["name"]: o for o in out.data["outputs"]}
    assert env.store.read_table(by["summary"]["artifact_id"]).to_dicts() == [{"total": 6.0, "n": 3}]
    assert by["stats"]["value"] == {"mean": 2.0}


def test_end_to_end_error_and_policy(local_env: Env) -> None:
    env = local_env
    err = env.call(env.args("print(1/0)"))
    assert isinstance(err, ToolError) and err.code == "python_error"
    assert "ZeroDivisionError" in err.message
    bad = env.call(env.args("import subprocess\nsubprocess.run(['id'])"))
    assert isinstance(bad, ToolError) and bad.code == "python_policy_violation"


def test_runtime_error_without_stderr_still_explains_itself(tmp_path: Path) -> None:
    resp = FakeResponse(error_kind=ErrorKind.RUNTIME_ERROR, stderr="", error_message="exited 1")
    env, _ = fake_env(tmp_path, resp)
    out = env.call(env.args("print(1)"))
    assert isinstance(out, ToolError) and out.code == "python_error"
    assert "no error output" in out.message and "exited 1" in out.message
    assert out.message.strip() != "Your code failed."


def test_runtime_error_without_anything_names_the_cause(tmp_path: Path) -> None:
    resp = FakeResponse(error_kind=ErrorKind.RUNTIME_ERROR, stderr="  \n", stdout="partial 1\n")
    env, _ = fake_env(tmp_path, resp)
    out = env.call(env.args("print(1)"))
    assert isinstance(out, ToolError)
    assert "sandbox returned no error output" in out.message and "partial 1" in out.message
