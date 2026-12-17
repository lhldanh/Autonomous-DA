"""Reusable contract tests for ``Sandbox`` backends (ADA-98).

Every backend must pass this suite. To run it against a backend, subclass the mixin in a
``test_*.py`` module (the class name must start with ``Test``) and implement ``make_sandbox``::

    class TestMyBackend(SandboxContract):
        def make_sandbox(self, store):
            return MyBackend(store)

A check a backend or platform cannot perform is listed in ``skip_reasons`` (test name -> reason)
and shows up as a skipped test with that reason; nothing is skipped silently.
``supports_*`` flags are not used: add a reason instead.
"""

from __future__ import annotations

import contextlib
import os
import socket
import threading
import time
from pathlib import Path
from typing import ClassVar

import polars as pl
import pytest

from dataworker.execution.artifacts import ArtifactRef, LocalArtifactStore, Provenance
from dataworker.sandbox import ErrorKind, Sandbox, SandboxLimits, SandboxResult

SECRET_ENV = "DW_CONTRACT_SECRET_TOKEN"
SECRET_VALUE = "hunter2-contract-secret"


def make_artifact(store: LocalArtifactStore, df: pl.DataFrame, tag: str = "in") -> ArtifactRef:
    prov = Provenance(
        normalized_sql=f"SELECT {tag}",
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
        query_id=f"run-{tag}",
    )
    return store.put(df, prov)


def limits(**kw: object) -> SandboxLimits:
    """Small limits so the suite is fast."""
    base: dict[str, object] = {
        "timeout_s": 10.0,
        "cpu_s": 10.0,
        "memory_mb": 256,
        "max_output_bytes": 1_000_000,
        "max_output_files": 3,
        "max_stdout_bytes": 4_096,
        "max_stderr_bytes": 2_048,
    }
    base.update(kw)
    return SandboxLimits(**base)  # type: ignore[arg-type]


class SandboxContract:
    """Mixin. Not collected on its own (name does not start with ``Test``)."""

    skip_reasons: ClassVar[dict[str, str]] = {}

    def make_sandbox(self, store: LocalArtifactStore) -> Sandbox:
        raise NotImplementedError

    # -- fixtures ----------------------------------------------------------------------------

    @pytest.fixture(autouse=True)
    def _skip_listed(self, request: pytest.FixtureRequest) -> None:
        reason = self.skip_reasons.get(request.node.originalname)
        if reason:
            pytest.skip(reason)

    @pytest.fixture
    def store(self, tmp_path: Path) -> LocalArtifactStore:
        return LocalArtifactStore(tmp_path / "artifacts")

    @pytest.fixture
    def sandbox(self, store: LocalArtifactStore) -> Sandbox:
        return self.make_sandbox(store)

    @pytest.fixture
    def orders(self, store: LocalArtifactStore) -> ArtifactRef:
        df = pl.DataFrame({"id": [1, 2, 3], "amount": [10.0, 20.5, 30.0]})
        return make_artifact(store, df)

    def go(
        self,
        sandbox: Sandbox,
        code: str,
        inputs: dict[str, ArtifactRef] | None = None,
        **kw: object,
    ) -> SandboxResult:
        return sandbox.run(code, inputs or {}, limits(**kw))

    # -- the happy path ----------------------------------------------------------------------

    def test_reads_input_and_writes_outputs(self, sandbox: Sandbox, orders: ArtifactRef) -> None:
        code = (
            "df = inputs['orders']\n"
            "print('rows', df.height)\n"
            "save_table('totals', df.select(pl.col('amount').sum().alias('total')))\n"
            "save_json('meta', {'n': df.height})\n"
        )
        with self.go(sandbox, code, {"orders": orders}) as res:
            assert res.ok, (res.error_kind, res.error_message, res.stderr)
            assert res.error_kind is None
            assert "rows 3" in res.stdout
            assert sorted(res.outputs) == ["meta.json", "totals.parquet"]
            assert pl.read_parquet(res.outputs["totals.parquet"]).item() == pytest.approx(60.5)
            assert res.duration_s > 0
            assert res.resource_usage.output_files == 2
            paths = list(res.outputs.values())
        assert not any(p.exists() for p in paths), "close() must remove the output files"

    def test_inputs_are_read_only(self, sandbox: Sandbox, orders: ArtifactRef) -> None:
        code = (
            "try:\n"
            "    open('inputs/orders.parquet', 'wb').write(b'x')\n"
            "    print('WROTE')\n"
            "except OSError:\n"
            "    print('BLOCKED')\n"
            "print(inputs['orders'].height)\n"
        )
        with self.go(sandbox, code, {"orders": orders}) as res:
            assert "WROTE" not in res.stdout
            assert "BLOCKED" in res.stdout
            assert res.error_kind in (None, ErrorKind.POLICY_VIOLATION)

    def test_runtime_error_is_reported_with_traceback(self, sandbox: Sandbox) -> None:
        with self.go(sandbox, "x = 1\nraise ValueError('boom-marker')\n") as res:
            assert res.error_kind is ErrorKind.RUNTIME_ERROR
            assert "ValueError" in res.stderr and "boom-marker" in res.stderr
            assert res.outputs == {}

    def test_rejects_invalid_requests(self, sandbox: Sandbox, orders: ArtifactRef) -> None:
        with pytest.raises(ValueError):
            self.go(sandbox, "pass", {"../evil": orders})
        with pytest.raises(ValueError):
            self.go(sandbox, "pass", {"Bad Name": orders})
        with pytest.raises(ValueError):
            self.go(sandbox, "x = 1\x00")
        with pytest.raises(FileNotFoundError):
            ghost = ArtifactRef(artifact_id="art-ghost", parquet_sha256="0" * 64, size_bytes=1)
            self.go(sandbox, "pass", {"ghost": ghost})

    # -- limits ------------------------------------------------------------------------------

    def test_timeout_kills_runaway_loop(self, sandbox: Sandbox) -> None:
        t0 = time.monotonic()
        with self.go(sandbox, "while True:\n    pass\n", timeout_s=1.0, cpu_s=60.0) as res:
            assert res.error_kind is ErrorKind.TIMEOUT
        assert time.monotonic() - t0 < 8

    def test_timeout_kills_a_sleeping_process(self, sandbox: Sandbox) -> None:
        t0 = time.monotonic()
        with self.go(sandbox, "import time\ntime.sleep(60)\n", timeout_s=1.0) as res:
            assert res.error_kind is ErrorKind.TIMEOUT
        assert time.monotonic() - t0 < 8

    def test_memory_limit(self, sandbox: Sandbox) -> None:
        code = "hog = []\nwhile True:\n    hog.append(b'x' * 10_000_000)\n"
        with self.go(sandbox, code, memory_mb=128, timeout_s=20.0) as res:
            assert res.error_kind is ErrorKind.OOM, (res.error_kind, res.stderr[-300:])

    def test_too_many_output_files(self, sandbox: Sandbox) -> None:
        code = "for i in range(10):\n    open(f'outputs/f{i}.json', 'w').write('1')\n"
        with self.go(sandbox, code, max_output_files=3) as res:
            assert res.error_kind is ErrorKind.OUTPUT_TOO_LARGE
            assert res.outputs == {}

    def test_output_bytes_cap(self, sandbox: Sandbox) -> None:
        code = "open('outputs/big.json', 'w').write('x' * 5_000_000)\n"
        with self.go(sandbox, code, max_output_bytes=100_000) as res:
            assert res.error_kind is ErrorKind.OUTPUT_TOO_LARGE
            assert res.outputs == {}

    def test_stdout_is_capped(self, sandbox: Sandbox) -> None:
        with self.go(sandbox, "print('a' * 200_000)\n", max_stdout_bytes=1_000) as res:
            assert res.ok
            assert res.stdout_truncated
            assert len(res.stdout.encode()) <= 1_000 + 100
            assert "truncated" in res.stdout

    def test_stderr_is_capped(self, sandbox: Sandbox) -> None:
        code = "import sys\nsys.stderr.write('e' * 100_000)\n"
        with self.go(sandbox, code, max_stderr_bytes=512) as res:
            assert res.stderr_truncated
            assert len(res.stderr.encode()) <= 512 + 100

    def test_stdout_flood_is_bounded(self, sandbox: Sandbox) -> None:
        t0 = time.monotonic()
        code = "while True:\n    print('flood' * 1000)\n"
        with self.go(sandbox, code, max_stdout_bytes=1_000, timeout_s=3.0) as res:
            assert res.error_kind in (ErrorKind.OUTPUT_TOO_LARGE, ErrorKind.TIMEOUT)
            assert len(res.stdout.encode()) <= 1_000 + 100
        assert time.monotonic() - t0 < 10

    # -- isolation ---------------------------------------------------------------------------

    def test_no_network(self, sandbox: Sandbox) -> None:
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(0.5)
        port = server.getsockname()[1]
        accepted: list[object] = []

        def accept() -> None:
            with contextlib.suppress(OSError):
                accepted.append(server.accept())

        t = threading.Thread(target=accept)
        t.start()
        code = (
            "import socket\n"
            "try:\n"
            f"    s = socket.create_connection(('127.0.0.1', {port}), timeout=2)\n"
            "    print('CONNECTED')\n"
            "except OSError as e:\n"
            "    print('BLOCKED')\n"
            "try:\n"
            "    socket.getaddrinfo('example.com', 80)\n"
            "    print('RESOLVED')\n"
            "except OSError:\n"
            "    print('NO-DNS')\n"
        )
        try:
            with self.go(sandbox, code) as res:
                assert "CONNECTED" not in res.stdout and "RESOLVED" not in res.stdout
                assert "BLOCKED" in res.stdout and "NO-DNS" in res.stdout
                assert res.error_kind in (None, ErrorKind.POLICY_VIOLATION)
        finally:
            t.join()
            server.close()
        assert accepted == [], "the sandboxed code reached a host-side socket"

    def test_no_env_secrets(self, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(SECRET_ENV, SECRET_VALUE)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-contract-should-not-leak-0123456789")
        code = (
            "import os\n"
            "print('ENV=' + repr(sorted(os.environ)))\n"
            "print('VALUES=' + repr(sorted(os.environ.values())))\n"
        )
        with self.go(sandbox, code) as res:
            assert res.ok, res.stderr
            blob = res.stdout + res.stderr
            assert SECRET_VALUE not in blob and SECRET_ENV not in blob
            assert "OPENAI_API_KEY" not in blob and "sk-contract" not in blob
            assert "HOME" not in blob and "PATH'" not in blob

    def test_cannot_read_outside_input_and_output_dirs(
        self, sandbox: Sandbox, tmp_path: Path
    ) -> None:
        secret = tmp_path / "host_secret.txt"
        secret.write_text("TOP-SECRET-HOST-DATA")
        csv = tmp_path / "host_secret.csv"
        csv.write_text("a\nTOP-SECRET-HOST-DATA\n")
        code = (
            "import os, pathlib\n"
            "import polars as pl\n"
            "def attempt(label, fn):\n"
            "    try:\n"
            "        print(label, 'READ', repr(fn())[:100])\n"
            "    except Exception as e:\n"
            "        print(label, 'BLOCKED')\n"
            f"attempt('open', lambda: open({str(secret)!r}).read())\n"
            f"attempt('pathlib', lambda: pathlib.Path({str(secret)!r}).read_text())\n"
            f"attempt('polars', lambda: pl.read_csv({str(csv)!r}))\n"
            "attempt('passwd', lambda: open('/etc/passwd').read())\n"
            "attempt('traversal', lambda: open('../../../../../../etc/passwd').read())\n"
            f"attempt('listdir', lambda: os.listdir({str(tmp_path)!r}))\n"
            "attempt('listroot', lambda: os.listdir('/'))\n"
        )
        with self.go(sandbox, code) as res:
            assert "TOP-SECRET-HOST-DATA" not in res.stdout
            assert "root:" not in res.stdout
            assert " READ " not in res.stdout, res.stdout
            for label in ("open", "pathlib", "polars", "passwd", "traversal", "listdir"):
                assert f"{label} BLOCKED" in res.stdout, (label, res.stdout, res.stderr)

    def test_cannot_write_outside_output_dir(self, sandbox: Sandbox, tmp_path: Path) -> None:
        target = tmp_path / "pwned.txt"
        target2 = tmp_path / "pwned.parquet"
        code = (
            "import os\n"
            "import polars as pl\n"
            "def attempt(label, fn):\n"
            "    try:\n"
            "        fn()\n"
            "        print(label, 'WROTE')\n"
            "    except Exception:\n"
            "        print(label, 'BLOCKED')\n"
            f"attempt('abs', lambda: open({str(target)!r}, 'w').write('x'))\n"
            "attempt('polars', lambda: pl.DataFrame({'a': [1]})"
            f".write_parquet({str(target2)!r}))\n"
            "attempt('traversal', lambda: open('outputs/../../escaped.txt', 'w').write('x'))\n"
            "attempt('cwd', lambda: open('stray.txt', 'w').write('x'))\n"
            "attempt('mkdir', lambda: os.mkdir('/tmp/dw-contract-should-not-exist'))\n"
            f"attempt('symlink', lambda: os.symlink({str(tmp_path)!r}, 'outputs/link'))\n"
            "open('outputs/ok.json', 'w').write('1')\n"
        )
        with self.go(sandbox, code) as res:
            assert " WROTE" not in res.stdout, res.stdout
            for label in ("abs", "polars", "traversal", "cwd", "mkdir", "symlink"):
                assert f"{label} BLOCKED" in res.stdout, (label, res.stdout, res.stderr)
        assert not target.exists() and not target2.exists()
        assert not (tmp_path.parent / "escaped.txt").exists()
        assert not Path("/tmp/dw-contract-should-not-exist").exists()

    def test_process_tree_is_killed(self, sandbox: Sandbox) -> None:
        code = (
            "import os, sys, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    time.sleep(300)\n"
            "    os._exit(0)\n"
            "print('CHILD', pid)\n"
            "sys.stdout.flush()\n"
            "time.sleep(300)\n"
        )
        with self.go(sandbox, code, timeout_s=1.5) as res:
            assert res.error_kind in (ErrorKind.TIMEOUT, ErrorKind.POLICY_VIOLATION)
            line = next((ln for ln in res.stdout.splitlines() if ln.startswith("CHILD ")), None)
        if line is None:
            return  # backend forbids forking: nothing to leak
        pid = int(line.split()[1])
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        pytest.fail(f"child process {pid} survived the run")

    def test_repeated_runs_are_isolated(self, sandbox: Sandbox) -> None:
        first = (
            "import os, sys\n"
            "os.environ['DW_LEAK'] = 'yes'\n"
            "sys.dw_leak = 'yes'\n"
            "globals()['LEAK'] = 1\n"
            "open('scratch/leftover.txt', 'w').write('left')\n"
            "open('outputs/first.json', 'w').write('1')\n"
            "print('CWD', os.getcwd())\n"
        )
        second = (
            "import os, sys\n"
            "print('LEAK-ENV', 'DW_LEAK' in os.environ)\n"
            "print('LEAK-SYS', hasattr(sys, 'dw_leak'))\n"
            "print('LEAK-GLOBAL', 'LEAK' in globals())\n"
            "print('LEAK-FILE', os.path.exists('scratch/leftover.txt'))\n"
            "print('OUTPUTS', sorted(os.listdir('outputs')))\n"
            "print('CWD', os.getcwd())\n"
        )
        with self.go(sandbox, first) as r1:
            assert r1.ok, r1.stderr
            cwd1 = next(ln for ln in r1.stdout.splitlines() if ln.startswith("CWD "))
        with self.go(sandbox, second) as r2:
            assert r2.ok, r2.stderr
            for flag in ("LEAK-ENV", "LEAK-SYS", "LEAK-GLOBAL", "LEAK-FILE"):
                assert f"{flag} False" in r2.stdout, r2.stdout
            assert "OUTPUTS []" in r2.stdout
            cwd2 = next(ln for ln in r2.stdout.splitlines() if ln.startswith("CWD "))
        assert cwd1 != cwd2 or cwd1 in (
            "CWD /work",
            "CWD /sbx/work",
        )  # fresh dir or a container path
