"""``FakeSandbox``: an in-process, scripted backend for unit tests. It runs no code.

Queue :class:`FakeResponse` objects (or callables that build one from the :class:`FakeCall`);
each ``run`` pops the next one, records the call, and writes the scripted output files to a
temporary directory so callers see real paths. Stdout/stderr are capped like a real backend's.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from dataworker.execution.artifacts import ArtifactRef
from dataworker.sandbox.base import (
    ErrorKind,
    ResourceUsage,
    SandboxLimits,
    SandboxResult,
    SandboxStatus,
    cap_text,
    check_request,
)


@dataclass(slots=True)
class FakeCall:
    code: str
    inputs: dict[str, ArtifactRef]
    limits: SandboxLimits


@dataclass(slots=True)
class FakeResponse:
    stdout: str = ""
    stderr: str = ""
    # file name -> bytes | str | polars DataFrame (Parquet) | other (JSON)
    files: dict[str, Any] = field(default_factory=dict)
    error_kind: ErrorKind | None = None
    error_message: str = ""
    duration_s: float = 0.01


Script = FakeResponse | Callable[[FakeCall], FakeResponse]


class FakeSandbox:
    def __init__(self, *responses: Script) -> None:
        self._queue: deque[Script] = deque(responses)
        self.calls: list[FakeCall] = []

    def enqueue(self, *responses: Script) -> None:
        self._queue.extend(responses)

    def run(
        self, code: str, inputs: Mapping[str, ArtifactRef], limits: SandboxLimits
    ) -> SandboxResult:
        check_request(code, inputs)
        call = FakeCall(code, dict(inputs), limits)
        self.calls.append(call)
        if not self._queue:
            raise AssertionError("FakeSandbox has no scripted response left")
        script = self._queue.popleft()
        resp = script(call) if callable(script) else script
        stdout, out_cut = cap_text(resp.stdout.encode(), limits.max_stdout_bytes)
        stderr, err_cut = cap_text(resp.stderr.encode(), limits.max_stderr_bytes)
        status = SandboxStatus.ERROR if resp.error_kind else SandboxStatus.OK
        common: dict[str, Any] = {
            "stdout": stdout,
            "stderr": stderr,
            "duration_s": resp.duration_s,
            "error_kind": resp.error_kind,
            "error_message": resp.error_message,
            "stdout_truncated": out_cut,
            "stderr_truncated": err_cut,
        }
        if resp.error_kind is not None:
            return SandboxResult(status, **common)
        root = Path(tempfile.mkdtemp(prefix="dw-fake-sbx-"))
        outputs: dict[str, Path] = {}
        total = 0
        for name, content in resp.files.items():
            path = root / name
            if isinstance(content, pl.DataFrame):
                content.write_parquet(path)
            elif isinstance(content, bytes):
                path.write_bytes(content)
            elif isinstance(content, str):
                path.write_text(content)
            else:
                path.write_text(json.dumps(content))
            total += path.stat().st_size
            outputs[name] = path
        if len(outputs) > limits.max_output_files or total > limits.max_output_bytes:
            shutil.rmtree(root, ignore_errors=True)
            common.update(error_kind=ErrorKind.OUTPUT_TOO_LARGE, error_message="outputs too large")
            return SandboxResult(SandboxStatus.ERROR, **common)
        return SandboxResult(
            status,
            outputs=outputs,
            resource_usage=ResourceUsage(output_bytes=total, output_files=len(outputs)),
            _cleanup=lambda: shutil.rmtree(root, ignore_errors=True),
            **common,
        )
