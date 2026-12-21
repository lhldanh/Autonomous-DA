"""Sandbox interface: what every code-execution backend must offer (see ``docs/sandbox.md``).

The interface is deliberately small and backend neutral. Trusted application code calls
``Sandbox.run``; the model never sees paths, only artifact ids that trusted code resolves.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dataworker.execution.artifacts import ArtifactRef, ArtifactStore, LocalArtifactStore

INPUT_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_INPUTS = 16
MAX_CODE_BYTES = 64 * 1024
TRUNCATION_NOTE = "\n...[output truncated at {cap} bytes]"


class SandboxStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class ErrorKind(StrEnum):
    TIMEOUT = "timeout"  # wall clock or CPU limit hit; the process tree was killed
    OOM = "oom"  # memory limit hit
    OUTPUT_TOO_LARGE = "output_too_large"  # stdout flood, too many output files or bytes
    POLICY_VIOLATION = "policy_violation"  # tried something the sandbox forbids
    RUNTIME_ERROR = "runtime_error"  # the code itself raised or exited non-zero
    BACKEND_UNAVAILABLE = "backend_unavailable"  # the sandbox could not run (not the code's fault)
    CANCELLED = "cancelled"  # the investigator's cancel token was set; the process tree was killed


class SandboxLimits(BaseModel):
    """Resource limits for one run. ``network`` is always false and ``env`` always empty:
    they are fields so the contract is explicit, but they cannot be switched on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout_s: float = Field(default=10.0, gt=0, le=600, description="Wall-clock limit.")
    cpu_s: float = Field(default=10.0, gt=0, le=600, description="CPU-seconds limit.")
    memory_mb: int = Field(default=512, ge=32, le=16_384, description="Resident memory limit.")
    max_output_bytes: int = Field(default=50 * 1024 * 1024, ge=1, le=2 * 1024**3)
    max_output_files: int = Field(default=8, ge=1, le=64)
    max_stdout_bytes: int = Field(default=16_384, ge=256, le=1_048_576)
    max_stderr_bytes: int = Field(default=8_192, ge=256, le=1_048_576)
    max_open_files: int = Field(default=256, ge=32, le=4096)
    network: Literal[False] = False
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("env")
    @classmethod
    def _env_empty(cls, v: dict[str, str]) -> dict[str, str]:
        if v:
            raise ValueError("the sandbox environment is always empty")
        return v


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    cpu_user_s: float = 0.0
    cpu_system_s: float = 0.0
    max_rss_bytes: int = 0
    output_bytes: int = 0
    output_files: int = 0


@dataclass(slots=True)
class SandboxResult:
    """Outcome of one run. ``outputs`` (file name -> path) is only filled when ``status`` is ok,
    and the files live until :meth:`close` (use the result as a context manager)."""

    status: SandboxStatus
    stdout: str = ""
    stderr: str = ""
    outputs: dict[str, Path] = field(default_factory=dict)
    duration_s: float = 0.0
    resource_usage: ResourceUsage = field(default_factory=ResourceUsage)
    error_kind: ErrorKind | None = None
    error_message: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    _cleanup: Callable[[], None] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (self.status is SandboxStatus.OK) != (self.error_kind is None):
            raise ValueError("error_kind must be set exactly when status is error")

    @property
    def ok(self) -> bool:
        return self.status is SandboxStatus.OK

    def close(self) -> None:
        cleanup, self._cleanup = self._cleanup, None
        if cleanup is not None:
            cleanup()
        self.outputs = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@runtime_checkable
class Sandbox(Protocol):
    def run(
        self, code: str, inputs: Mapping[str, ArtifactRef], limits: SandboxLimits
    ) -> SandboxResult:
        """Run ``code`` with ``inputs`` (name -> artifact) available read-only.

        Never raises for failures of the code or of the limits: those come back as an error
        result with an ``error_kind``. Raises ``ValueError`` for invalid arguments (a bad input
        name, oversize code) and ``FileNotFoundError`` for an unknown artifact: both are bugs in
        the trusted caller, not model mistakes.
        """
        ...


# -- helpers shared by backends -----------------------------------------------------------


def check_request(code: str, inputs: Mapping[str, ArtifactRef]) -> None:
    if not isinstance(code, str) or "\x00" in code:
        raise ValueError("code must be a string without NUL bytes")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise ValueError(f"code exceeds {MAX_CODE_BYTES} bytes")
    if len(inputs) > MAX_INPUTS:
        raise ValueError(f"at most {MAX_INPUTS} inputs")
    for name in inputs:
        if not INPUT_NAME.fullmatch(name):
            raise ValueError(f"invalid input name {name!r}: use [a-z][a-z0-9_]{{0,39}}")


def stage_inputs(store: ArtifactStore, inputs: Mapping[str, ArtifactRef], dest: Path) -> None:
    """Write each input as ``dest/<name>.parquet``, read-only. Trusted code only.

    For a ``LocalArtifactStore`` the stored file is copied after its digest is checked against
    the reference (so a swapped file is noticed); any other store is re-serialised via polars.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for name, ref in inputs.items():
        target = dest / f"{name}.parquet"
        if isinstance(store, LocalArtifactStore):
            src = store.root / f"{ref.artifact_id}.parquet"
            if not src.is_file():
                raise FileNotFoundError(f"unknown artifact {ref.artifact_id!r}")
            if hashlib.sha256(src.read_bytes()).hexdigest() != ref.parquet_sha256:
                raise ValueError(f"artifact {ref.artifact_id!r} does not match its reference")
            shutil.copyfile(src, target)
        else:
            store.read_table(ref.artifact_id).write_parquet(target)
        target.chmod(0o444)
    dest.chmod(0o555)


def cap_text(raw: bytes, cap: int) -> tuple[str, bool]:
    """Decode at most ``cap`` bytes; mark the cut so neither a model nor a human mistakes it
    for the whole output."""
    if len(raw) <= cap:
        return raw.decode("utf-8", errors="replace"), False
    text = raw[:cap].decode("utf-8", errors="replace")
    return text + TRUNCATION_NOTE.format(cap=cap), True
