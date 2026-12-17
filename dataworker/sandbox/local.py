"""``LocalSubprocessSandbox``: a development backend. It is NOT isolation.

It runs the code in a child Python process with a scrubbed (empty) environment, a temporary
working directory, ``resource`` limits, an audit-hook policy and a wall-clock / memory / output
watchdog in this process. That catches honest mistakes, runaway loops and casual misbehaviour.
It does not stop code that is trying to escape: same user, same kernel, same file system, native
extensions, interpreter internals. The Docker backend (ADA-102) is the real boundary.

Because of that it refuses to start unless ``DW_ALLOW_UNSAFE_LOCAL_SANDBOX=1`` is set. See
``docs/sandbox.md`` for the threat model.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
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

log = logging.getLogger(__name__)

ENV_FLAG = "DW_ALLOW_UNSAFE_LOCAL_SANDBOX"
EXIT_POLICY = 87
RUNNER = Path(__file__).with_name("_local_runner.py")
POLL_S = 0.02
FLOOD_FACTOR = 64  # kill a stream that wrote this many times its cap
FLOOD_MIN_BYTES = 8 * 1024 * 1024


class UnsafeBackendDisabledError(RuntimeError):
    """The local sandbox was constructed without the explicit opt-in."""


class _Capture(threading.Thread):
    """Drains one pipe, keeps the first ``cap`` bytes, counts the rest."""

    def __init__(self, fd: int, cap: int) -> None:
        super().__init__(daemon=True)
        self.fd, self.cap = fd, cap
        self.buf = bytearray()
        self.total = 0
        self.flood_limit = max(cap * FLOOD_FACTOR, FLOOD_MIN_BYTES)

    @property
    def flooded(self) -> bool:
        return self.total > self.flood_limit

    def run(self) -> None:
        while True:
            try:
                chunk = os.read(self.fd, 65536)
            except OSError:
                return
            if not chunk:
                return
            if len(self.buf) < self.cap + 1:
                self.buf += chunk[: self.cap + 1 - len(self.buf)]
            self.total += len(chunk)


def _rss_bytes(pid: int) -> int | None:
    """Resident memory of one process, or None if it cannot be read."""
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/statm") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "darwin":
        return _rss_darwin(pid)
    return None


def _rss_darwin(pid: int) -> int | None:
    import ctypes
    import ctypes.util

    try:
        libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
        buf = (ctypes.c_uint64 * 12)()  # proc_taskinfo: virtual size, resident size, ...
        got = libproc.proc_pidinfo(pid, 4, 0, ctypes.byref(buf), ctypes.sizeof(buf))
        return int(buf[1]) if got > 0 else None
    except (OSError, AttributeError):
        return None


def _dir_usage(path: Path) -> tuple[int, int]:
    total = files = 0
    try:
        with os.scandir(path) as it:
            for e in it:
                files += 1
                with contextlib.suppress(OSError):
                    total += e.stat(follow_symlinks=False).st_size
    except OSError:
        pass
    return total, files


def _rmtree(root: Path) -> None:
    def fix(func, p, _exc):  # type: ignore[no-untyped-def]
        with contextlib.suppress(OSError):
            os.chmod(os.path.dirname(p), 0o700)
            os.chmod(p, 0o700)
            func(p)

    for d in root.rglob("*"):
        with contextlib.suppress(OSError):
            if d.is_dir() and not d.is_symlink():
                d.chmod(0o700)
    shutil.rmtree(root, onexc=fix)


class LocalSubprocessSandbox:
    """Development-only backend. Construct only with ``DW_ALLOW_UNSAFE_LOCAL_SANDBOX=1``."""

    def __init__(self, store: ArtifactStore, *, python: str | None = None) -> None:
        if os.environ.get(ENV_FLAG) != "1":
            raise UnsafeBackendDisabledError(
                "LocalSubprocessSandbox is NOT isolation and is for development only. "
                f"Set {ENV_FLAG}=1 to use it; use the Docker backend for anything else."
            )
        log.warning("LocalSubprocessSandbox in use: this is not an isolation boundary")
        self.store = store
        self.python = python or sys.executable

    def run(
        self, code: str, inputs: Mapping[str, ArtifactRef], limits: SandboxLimits
    ) -> SandboxResult:
        check_request(code, inputs)
        root = Path(tempfile.mkdtemp(prefix="dw-sbx-")).resolve()
        try:
            root.chmod(0o700)
            work = root / "work"
            meta = root / "meta"
            for d in (work / "outputs", work / "scratch", meta):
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
            return self._supervise(root, work, limits)
        except BaseException:
            _rmtree(root)
            raise

    def _supervise(self, root: Path, work: Path, limits: SandboxLimits) -> SandboxResult:
        def cleanup() -> None:
            _rmtree(root)

        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                [self.python, "-I", "-u", "-B", str(RUNNER), str(root)],
                cwd=work,
                env={},  # scrubbed: nothing from the parent leaks in
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,  # own process group, so the whole tree can be killed
                close_fds=True,
            )
        except OSError as exc:
            cleanup()
            return SandboxResult(
                SandboxStatus.ERROR,
                error_kind=ErrorKind.BACKEND_UNAVAILABLE,
                error_message=f"could not start the Python subprocess: {exc.strerror or exc}",
            )
        assert proc.stdout is not None and proc.stderr is not None
        out = _Capture(proc.stdout.fileno(), limits.max_stdout_bytes)
        err = _Capture(proc.stderr.fileno(), limits.max_stderr_bytes)
        out.start()
        err.start()

        pid = proc.pid
        outputs_dir = work / "outputs"
        memory_limit = limits.memory_mb * 1024 * 1024
        deadline = started + limits.timeout_s
        kill_reason: ErrorKind | None = None
        detail = ""
        status_word = 0
        rusage = None
        peak_rss = 0
        tick = 0

        def kill_group() -> None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)

        # The investigator's cancel token kills the process group from the cancelling thread and
        # is also polled below, so a cancel is never mistaken for a crash.
        token = current_token()
        tracked = contextlib.ExitStack()
        if token is not None:
            try:
                tracked.enter_context(token.track("python", f"pid:{pid}", kill_group))
            except Cancelled:
                kill_reason, detail = ErrorKind.CANCELLED, "cancelled before it started"
                kill_group()

        while True:
            done, status_word, rusage = os.wait4(pid, os.WNOHANG)
            if done:
                break
            tick += 1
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
            elif tick % 3 == 0:
                rss = _rss_bytes(pid)
                if rss is not None:
                    peak_rss = max(peak_rss, rss)
                    if rss > memory_limit:
                        kill_reason = ErrorKind.OOM
                        detail = f"memory limit of {limits.memory_mb} MB"
            if kill_reason is not None:
                kill_group()
                _done, status_word, rusage = os.wait4(pid, 0)
                break
            time.sleep(POLL_S)

        tracked.close()
        kill_group()  # stragglers (forked children) die with the run, whatever the outcome
        duration = time.monotonic() - started
        out.join(2)
        err.join(2)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                stream.close()
        proc.returncode = os.waitstatus_to_exitcode(status_word)

        stdout, out_cut = cap_text(bytes(out.buf), limits.max_stdout_bytes)
        stderr, err_cut = cap_text(bytes(err.buf), limits.max_stderr_bytes)
        size, files = _dir_usage(outputs_dir)
        scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
        usage = ResourceUsage(
            cpu_user_s=rusage.ru_utime if rusage else 0.0,
            cpu_system_s=rusage.ru_stime if rusage else 0.0,
            max_rss_bytes=max(peak_rss, int(rusage.ru_maxrss * scale) if rusage else 0),
            output_bytes=size,
            output_files=files,
        )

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

        code = proc.returncode
        if kill_reason is not None:
            return fail(kill_reason, detail)
        if code < 0 and token is not None and token.cancelled:  # killed by the token's interrupter
            return fail(ErrorKind.CANCELLED, "cancelled")
        if code < 0:
            sig = -code
            cpu_used = usage.cpu_user_s + usage.cpu_system_s
            if sig == signal.SIGXCPU or (sig == signal.SIGKILL and cpu_used >= limits.cpu_s * 0.9):
                return fail(ErrorKind.TIMEOUT, f"CPU limit of {limits.cpu_s}s")
            if sig == signal.SIGKILL:
                return fail(ErrorKind.OOM, "killed by the operating system (out of memory?)")
            return fail(ErrorKind.RUNTIME_ERROR, f"terminated by signal {sig}")
        if code == EXIT_POLICY:
            marker = [ln for ln in stderr.splitlines() if ln.startswith("dw-policy:")]
            return fail(
                ErrorKind.POLICY_VIOLATION,
                (marker[-1][len("dw-policy:") :].strip() if marker else "policy violation"),
            )
        if code != 0:
            if size > limits.max_output_bytes:  # the file-size rlimit cut a write short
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


def _check_outputs(outputs_dir: Path, limits: SandboxLimits) -> tuple[ErrorKind, str] | None:
    total = count = 0
    for entry in os.scandir(outputs_dir):
        count += 1
        st = entry.stat(follow_symlinks=False)
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            return ErrorKind.POLICY_VIOLATION, f"output '{entry.name}' is not a regular file"
        total += st.st_size
    if count > limits.max_output_files:
        return ErrorKind.OUTPUT_TOO_LARGE, f"more than {limits.max_output_files} output files"
    if total > limits.max_output_bytes:
        return ErrorKind.OUTPUT_TOO_LARGE, f"outputs exceed {limits.max_output_bytes} bytes"
    return None
