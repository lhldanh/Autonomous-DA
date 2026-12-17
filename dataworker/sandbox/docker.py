"""``DockerSandbox``: the real isolation boundary for ``execute_python`` (ADA-102).

Each run is one short-lived container from ``dataworker-sandbox`` (``infra/sandbox/Dockerfile``)
started with: no network, read-only root file system, all capabilities dropped,
``no-new-privileges``, a non-root user, a PID cap, memory and CPU caps, and only three mounts,
none of them the host's: the run's ``meta`` (code and config, read-only), its staged ``inputs``
(Parquet, read-only) and its ``outputs``. There is no Docker socket, no host path and no
environment inside. The in-process guard rails of the local runner still run inside the
container as a second layer.

The container is killed on timeout, output flooding or oversize outputs; ``OOMKilled`` from the
daemon maps to ``oom``. Containers are always removed, whatever the outcome.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

from dataworker.execution.artifacts import ArtifactRef, ArtifactStore
from dataworker.execution.cancel import Cancelled, current_token
from dataworker.sandbox.base import (
    ErrorKind,
    ResourceUsage,
    SandboxLimits,
    SandboxResult,
    SandboxStatus,
    cap_text,
    check_request,
    stage_inputs,
)
from dataworker.sandbox.local import (
    EXIT_POLICY,
    POLL_S,
    _Capture,
    _check_outputs,
    _dir_usage,
    _rmtree,
)

log = logging.getLogger(__name__)

DEFAULT_IMAGE = "dataworker-sandbox:latest"
PIDS_LIMIT = 64
KILL_RETRY_S = 0.25
SCRATCH_MB = 64
_CPU_SIGNAL_EXIT = 128 + signal.SIGXCPU
_KILL_EXIT = 128 + signal.SIGKILL


def docker_args(
    name: str, image: str, root: Path, limits: SandboxLimits, *, user: str | None = None
) -> list[str]:
    """The exact ``docker run`` command line (kept separate so tests can assert on it)."""
    work = root / "work"
    memory = f"{limits.memory_mb}m"
    return [
        "docker",
        "run",
        "--pull",
        "never",  # a missing image is an error, never a registry fetch
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        user or f"{os.getuid()}:{os.getgid()}",
        "--pids-limit",
        str(PIDS_LIMIT),
        "--memory",
        memory,
        "--memory-swap",
        memory,  # no swap: hitting the cap is an OOM kill, not a slowdown
        "--cpus",
        "1",
        "--ulimit",
        f"nofile={limits.max_open_files}:{limits.max_open_files}",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={SCRATCH_MB}m",
        "--tmpfs",
        f"/sbx/work/scratch:rw,noexec,nosuid,size={SCRATCH_MB}m",
        "--mount",
        f"type=bind,source={root / 'meta'},target=/sbx/meta,readonly",
        "--mount",
        f"type=bind,source={work / 'inputs'},target=/sbx/work/inputs,readonly",
        "--mount",
        f"type=bind,source={work / 'outputs'},target=/sbx/work/outputs",
        "--workdir",
        "/sbx/work",
        image,
    ]


def _docker(*args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


class DockerSandbox:
    def __init__(self, store: ArtifactStore, *, image: str = DEFAULT_IMAGE) -> None:
        self.store = store
        self.image = image

    def run(
        self, code: str, inputs: Mapping[str, ArtifactRef], limits: SandboxLimits
    ) -> SandboxResult:
        check_request(code, inputs)
        root = Path(tempfile.mkdtemp(prefix="dw-dsbx-")).resolve()
        try:
            root.chmod(0o755)  # the container user is the caller's uid; mounts are explicit
            work, meta = root / "work", root / "meta"
            for d in (work / "outputs", meta):
                d.mkdir(parents=True)
            stage_inputs(self.store, inputs, work / "inputs")
            (meta / "code.py").write_text(code, encoding="utf-8")
            (meta / "config.json").write_text(
                json.dumps(
                    {
                        "cpu_s": limits.cpu_s,
                        "memory_bytes": limits.memory_mb * 1024 * 1024,
                        "max_open_files": limits.max_open_files,
                        "max_file_bytes": limits.max_output_bytes + 1,
                        "inputs": sorted(inputs),
                    }
                )
            )
            return self._supervise(root, limits)
        except BaseException:
            _rmtree(root)
            raise

    def _supervise(self, root: Path, limits: SandboxLimits) -> SandboxResult:
        def cleanup() -> None:
            _rmtree(root)

        def unavailable(message: str) -> SandboxResult:
            cleanup()
            return SandboxResult(
                SandboxStatus.ERROR,
                error_kind=ErrorKind.BACKEND_UNAVAILABLE,
                error_message=message,
            )

        name = f"dw-sbx-{uuid.uuid4().hex[:12]}"
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                docker_args(name, self.image, root, limits),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return unavailable(f"could not start docker: {exc.strerror or exc}")
        assert proc.stdout is not None and proc.stderr is not None
        out = _Capture(proc.stdout.fileno(), limits.max_stdout_bytes)
        err = _Capture(proc.stderr.fileno(), limits.max_stderr_bytes)
        out.start()
        err.start()

        outputs_dir = root / "work" / "outputs"
        deadline = started + limits.timeout_s
        kill_reason: ErrorKind | None = None
        detail = ""

        def kill_container() -> None:
            with contextlib.suppress(subprocess.SubprocessError, OSError):
                _docker("kill", name, timeout=15)

        token = current_token()
        tracked = contextlib.ExitStack()
        if token is not None:
            try:
                tracked.enter_context(token.track("python", name, kill_container))
            except Cancelled:
                kill_reason, detail = ErrorKind.CANCELLED, "cancelled before it started"

        while proc.poll() is None:
            now = time.monotonic()
            size, files = _dir_usage(outputs_dir)
            if token is not None and token.cancelled:
                kill_reason, detail = ErrorKind.CANCELLED, "cancelled"
            elif now > deadline:
                kill_reason, detail = ErrorKind.TIMEOUT, f"wall-clock limit of {limits.timeout_s}s"
            elif out.flooded or err.flooded:
                kill_reason, detail = ErrorKind.OUTPUT_TOO_LARGE, "stdout or stderr flooded"
            elif size > limits.max_output_bytes or files > limits.max_output_files:
                kill_reason = ErrorKind.OUTPUT_TOO_LARGE
                detail = f"output files exceed {limits.max_output_files} files / "
                detail += f"{limits.max_output_bytes} bytes"
            if kill_reason is not None:
                # `docker kill` fails until the daemon has created the container (the client
                # may still be starting it), so repeat it until the client exits, within the
                # same bound the single attempt had.
                give_up = time.monotonic() + 20
                while True:
                    kill_container()
                    try:
                        proc.wait(timeout=KILL_RETRY_S)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= give_up:
                            break
                break
            time.sleep(POLL_S)
        tracked.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=20)
        if proc.poll() is None:  # docker client wedged: kill it
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)

        duration = time.monotonic() - started
        out.join(2)
        err.join(2)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                stream.close()

        oom = False
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            info = _docker("inspect", "-f", "{{.State.OOMKilled}}", name)
            oom = info.stdout.strip() == "true"
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            _docker("rm", "-f", name, timeout=30)  # whatever happened, nothing is left behind

        code = proc.returncode if proc.returncode is not None else -1
        stdout, out_cut = cap_text(bytes(out.buf), limits.max_stdout_bytes)
        stderr, err_cut = cap_text(bytes(err.buf), limits.max_stderr_bytes)
        size, files = _dir_usage(outputs_dir)
        usage = ResourceUsage(output_bytes=size, output_files=files)

        def fail(kind: ErrorKind, message: str) -> SandboxResult:
            cleanup()
            return SandboxResult(
                SandboxStatus.ERROR,
                stdout=stdout,
                stderr=stderr,
                duration_s=duration,
                resource_usage=usage,
                error_kind=kind,
                error_message=message,
                stdout_truncated=out_cut,
                stderr_truncated=err_cut,
            )

        if kill_reason is not None:
            return fail(kill_reason, detail)
        if token is not None and token.cancelled and code != 0:  # `docker kill` by the token
            return fail(ErrorKind.CANCELLED, "cancelled")
        if code in (125, 126, 127) and not stdout:
            cleanup()
            return SandboxResult(
                SandboxStatus.ERROR,
                error_kind=ErrorKind.BACKEND_UNAVAILABLE,
                error_message=_docker_problem(stderr, self.image),
            )
        if oom:
            return fail(ErrorKind.OOM, f"memory limit of {limits.memory_mb} MB")
        if code == _CPU_SIGNAL_EXIT or (code == _KILL_EXIT and duration >= limits.cpu_s * 0.9):
            return fail(ErrorKind.TIMEOUT, f"CPU limit of {limits.cpu_s}s")
        if code == _KILL_EXIT:
            return fail(ErrorKind.OOM, "killed (out of memory?)")
        if code == EXIT_POLICY:
            marker = [ln for ln in stderr.splitlines() if ln.startswith("dw-policy:")]
            return fail(
                ErrorKind.POLICY_VIOLATION,
                (marker[-1][len("dw-policy:") :].strip() if marker else "policy violation"),
            )
        if code != 0:
            if size > limits.max_output_bytes:
                return fail(
                    ErrorKind.OUTPUT_TOO_LARGE, f"outputs exceed {limits.max_output_bytes} bytes"
                )
            if "MemoryError" in stderr[-2000:]:
                return fail(ErrorKind.OOM, "MemoryError")
            return fail(ErrorKind.RUNTIME_ERROR, f"exited with status {code}")

        problem = _check_outputs(outputs_dir, limits)
        if problem is not None:
            return fail(*problem)
        outputs = {p.name: p for p in sorted(outputs_dir.iterdir())}
        return SandboxResult(
            SandboxStatus.OK,
            stdout=stdout,
            stderr=stderr,
            outputs=outputs,
            duration_s=duration,
            resource_usage=usage,
            stdout_truncated=out_cut,
            stderr_truncated=err_cut,
            _cleanup=cleanup,
        )


def _docker_problem(stderr: str, image: str) -> str:
    low = stderr.lower()
    if "cannot connect" in low or "is the docker daemon running" in low:
        return "the Docker daemon is not reachable"
    if "unable to find image" in low or "no such image" in low or "pull access denied" in low:
        return (
            f"image {image} not found; build it with "
            "`docker build -t dataworker-sandbox:latest -f infra/sandbox/Dockerfile .`"
        )
    return "docker could not start the sandbox container"
