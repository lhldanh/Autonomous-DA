"""A cancel that lands before the daemon has created the container must still kill it: with a
fake docker client (no daemon needed) `docker kill` fails until the container exists."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from dataworker.execution.artifacts import LocalArtifactStore
from dataworker.execution.cancel import CancelReason, CancelToken, cancel_scope
from dataworker.sandbox import docker as docker_mod
from dataworker.sandbox.base import ErrorKind
from tests.sandbox.contract import limits


class _Pipe:
    def __init__(self) -> None:
        self.r, self.w = os.pipe()
        os.close(self.w)  # EOF at once: the capture threads end

    def fileno(self) -> int:
        return self.r

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.r)


class _FakeClient:
    """`docker run` client: runs until its container is killed."""

    pid = 2**22 + 12345  # not a real process group
    returncode: int | None = None

    def __init__(self) -> None:
        self.stdout, self.stderr = _Pipe(), _Pipe()
        self.exited = threading.Event()

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if not self.exited.is_set():
            raise subprocess.TimeoutExpired("docker", timeout or 0)
        assert self.returncode is not None
        return self.returncode

    def exit(self, code: int) -> None:
        self.returncode = code
        self.exited.set()


def test_kill_is_repeated_until_the_container_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeClient()
    kills: list[int] = []
    killpg: list[int] = []

    def fake_docker(*args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
        if args[0] == "kill":
            kills.append(1)
            if len(kills) == 1:  # the container is not there yet; it is by the next attempt
                return subprocess.CompletedProcess(args, 1, "", "Error: No such container")
            client.exit(137)
        return subprocess.CompletedProcess(args, 0, "false", "")

    monkeypatch.setattr(docker_mod.subprocess, "Popen", lambda *a, **k: client)
    monkeypatch.setattr(docker_mod, "_docker", fake_docker)
    monkeypatch.setattr(docker_mod.os, "killpg", lambda pid, sig: killpg.append(pid))

    token = CancelToken()
    token.cancel(CancelReason.REPLAN)  # cancelled between admission and the container start
    sb = docker_mod.DockerSandbox(LocalArtifactStore(tmp_path / "a"))
    result: Any
    with cancel_scope(token):
        result = sb.run("print(1)", {}, limits())
    assert result.error_kind is ErrorKind.CANCELLED
    assert len(kills) >= 2, "the one failed `docker kill` was never repeated"
    assert killpg == [], "the client was given up on while its container was still starting"
