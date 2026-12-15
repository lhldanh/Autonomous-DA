"""Interface types and FakeSandbox."""

from __future__ import annotations

import polars as pl
import pytest
from pydantic import ValidationError

from dataworker.execution.artifacts import ArtifactRef
from dataworker.sandbox import (
    ErrorKind,
    FakeResponse,
    FakeSandbox,
    Sandbox,
    SandboxLimits,
    SandboxResult,
    SandboxStatus,
)


def test_limits_cannot_enable_network_or_env() -> None:
    with pytest.raises(ValidationError):
        SandboxLimits(network=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SandboxLimits(env={"A": "b"})
    with pytest.raises(ValidationError):
        SandboxLimits(timeout_s=0)
    assert SandboxLimits().network is False and SandboxLimits().env == {}


def test_result_invariant_status_matches_error_kind() -> None:
    with pytest.raises(ValueError):
        SandboxResult(SandboxStatus.OK, error_kind=ErrorKind.TIMEOUT)
    with pytest.raises(ValueError):
        SandboxResult(SandboxStatus.ERROR)


def test_fake_sandbox_is_a_sandbox_and_records_calls() -> None:
    fake = FakeSandbox(FakeResponse(stdout="hi", files={"t.parquet": pl.DataFrame({"a": [1]})}))
    assert isinstance(fake, Sandbox)
    ref = ArtifactRef(artifact_id="art-x", parquet_sha256="0" * 64, size_bytes=1)
    with fake.run("print(1)", {"x": ref}, SandboxLimits()) as res:
        assert res.ok and res.stdout == "hi"
        assert pl.read_parquet(res.outputs["t.parquet"]).height == 1
        path = res.outputs["t.parquet"]
    assert not path.exists()
    assert fake.calls[0].code == "print(1)" and fake.calls[0].inputs == {"x": ref}


def test_fake_sandbox_caps_output_and_scripts_errors() -> None:
    big = FakeResponse(stdout="a" * 10_000)
    boom = FakeResponse(error_kind=ErrorKind.OOM, stderr="MemoryError")
    fake = FakeSandbox(big, boom, lambda call: FakeResponse(stdout=call.code))
    with fake.run("x", {}, SandboxLimits(max_stdout_bytes=300)) as res:
        assert res.stdout_truncated and len(res.stdout) < 400
    with fake.run("x", {}, SandboxLimits()) as res:
        assert res.error_kind is ErrorKind.OOM and not res.ok
    with fake.run("echo", {}, SandboxLimits()) as res:
        assert res.stdout == "echo"
    with pytest.raises(AssertionError):
        fake.run("x", {}, SandboxLimits())
