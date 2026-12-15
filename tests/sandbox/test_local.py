"""LocalSubprocessSandbox: contract suite plus backend specific checks."""

from __future__ import annotations

import sys
import time

import pytest

from dataworker.execution.artifacts import LocalArtifactStore
from dataworker.sandbox import (
    ENV_FLAG,
    ErrorKind,
    LocalSubprocessSandbox,
    UnsafeBackendDisabledError,
)
from tests.sandbox.contract import SandboxContract, limits


@pytest.fixture(autouse=True)
def _allow_unsafe_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_FLAG, "1")


class TestLocalSubprocessContract(SandboxContract):
    skip_reasons = {} if sys.platform != "win32" else {"test_process_tree_is_killed": "no fork"}

    def make_sandbox(self, store: LocalArtifactStore) -> LocalSubprocessSandbox:
        return LocalSubprocessSandbox(store)


def test_refuses_to_start_without_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory
) -> None:
    store = LocalArtifactStore(str(tmp_path) + "/a")
    monkeypatch.delenv(ENV_FLAG, raising=False)
    with pytest.raises(UnsafeBackendDisabledError, match="NOT isolation"):
        LocalSubprocessSandbox(store)
    monkeypatch.setenv(ENV_FLAG, "0")
    with pytest.raises(UnsafeBackendDisabledError):
        LocalSubprocessSandbox(store)


def test_cpu_limit_is_enforced(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    t0 = time.monotonic()
    with sb.run("while True:\n    pass\n", {}, limits(cpu_s=1.0, timeout_s=30.0)) as res:
        assert res.error_kind is ErrorKind.TIMEOUT
        assert "CPU" in res.error_message
    assert time.monotonic() - t0 < 15


def test_denied_imports_and_calls_are_policy_violations(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    for code in (
        "import subprocess\nsubprocess.run(['echo', 'hi'])\n",
        "import os\nos.system('echo hi')\n",
        "import ctypes\n",
        "import os\nos.execv('/bin/echo', ['echo'])\n",
    ):
        with sb.run(code, {}, limits()) as res:
            assert res.error_kind is ErrorKind.POLICY_VIOLATION, (code, res.stderr)
            assert "dw-policy" in res.stderr or res.error_message


def test_caught_violation_still_fails_the_run(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    code = "try:\n    import ctypes\nexcept Exception:\n    print('swallowed')\n"
    with sb.run(code, {}, limits()) as res:
        assert res.error_kind is ErrorKind.POLICY_VIOLATION


def test_backend_unavailable_when_python_is_missing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"), python="/nonexistent/python")
    with sb.run("pass", {}, limits()) as res:
        assert res.error_kind is ErrorKind.BACKEND_UNAVAILABLE


def test_resource_usage_is_reported(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    with sb.run("print(sum(range(10**6)))", {}, limits()) as res:
        assert res.ok
        assert res.resource_usage.cpu_user_s > 0
        assert res.resource_usage.max_rss_bytes > 1_000_000
