import pytest
from pydantic import ValidationError

from dataworker.orchestrator import FindingRef, GraphState, NodeResult
from dataworker.orchestrator.state import (
    MAX_ERROR_LEN,
    MAX_FINDINGS,
    MAX_REPORT,
    StateSizeError,
    append_errors,
    merge_findings,
)


def test_rejects_huge_objective_and_claim():
    with pytest.raises(ValidationError):
        GraphState(objective="x" * 1_000_000)
    with pytest.raises(ValidationError):
        FindingRef(id="f1", claim="x" * 1_000_000)


def test_rejects_raw_tool_result_fields():
    with pytest.raises(ValidationError):
        GraphState(rows=[[1, 2, 3]])  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        NodeResult(tool_result={"rows": list(range(10_000))})  # type: ignore[call-arg]


def test_rejects_too_many_ids():
    with pytest.raises(ValidationError):
        NodeResult(plan_step_ids=[f"s{i}" for i in range(10_000)])


def test_large_report_and_errors_are_truncated_not_fatal():
    r = NodeResult(report="x" * 10_000_000)
    assert r.report is not None and len(r.report) == MAX_REPORT
    errs = append_errors([], ["e" * 100_000] * 3)
    assert all(len(e) <= MAX_ERROR_LEN for e in errs)
    assert len(append_errors(errs, ["x"] * 500)) == 50


def test_findings_dedupe_and_cap():
    a = FindingRef(id="f1", claim="a")
    assert merge_findings([a], [a, FindingRef(id="f2", claim="b")]) == [
        a,
        FindingRef(id="f2", claim="b"),
    ]
    many = [FindingRef(id=f"f{i}", claim="c") for i in range(MAX_FINDINGS + 1)]
    with pytest.raises(StateSizeError):
        merge_findings([], many)
