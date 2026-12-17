"""Finding status / follow-ups / usage: new optional fields, old data still loads."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from dataworker.investigator import Finding
from dataworker.investigator.ledger import FindingUsage
from tests.investigator.conftest import RUN, SQL_ARGS, Env, ai, call, script_model, tool_json

OLD_JSON = {
    "id": "f-old",
    "run_id": "r1",
    "claim": "an old finding",
    "evidence_artifact_ids": ["art-1"],
    "caveat": None,
    "confidence": "high",
    "agent": "investigator",
    "phase": "execute",
    "created_at": "2026-01-01T00:00:00Z",
}


def test_finding_stored_before_the_new_fields_still_loads_with_old_meaning() -> None:
    f = Finding.model_validate_json(json.dumps(OLD_JSON))
    assert f.status == "supported" and f.suggested_followups == [] and f.usage is None
    assert f.step_id is None
    assert Finding.model_validate(f.model_dump(mode="json")) == f  # round trip


def test_evidence_is_required_unless_inconclusive() -> None:
    with pytest.raises(ValidationError):
        Finding.model_validate({**OLD_JSON, "evidence_artifact_ids": []})
    with pytest.raises(ValidationError):
        Finding.model_validate({**OLD_JSON, "evidence_artifact_ids": [], "status": "refuted"})
    ok = Finding.model_validate({**OLD_JSON, "evidence_artifact_ids": [], "status": "inconclusive"})
    assert ok.evidence_artifact_ids == []


def test_new_fields_are_validated() -> None:
    with pytest.raises(ValidationError):
        Finding.model_validate({**OLD_JSON, "status": "maybe"})
    with pytest.raises(ValidationError):
        Finding.model_validate({**OLD_JSON, "suggested_followups": ["x"] * 6})
    f = Finding.model_validate({**OLD_JSON, "usage": {"tokens": 5, "steps": 1, "sql_calls": 2}})
    assert f.usage == FindingUsage(tokens=5, steps=1, sql_calls=2)


def _args(env: Env, **extra: Any) -> dict[str, Any]:
    model = script_model(ai(call("execute_sql", SQL_ARGS, "c1")), ai(text="end"))
    env.investigator(model).run("t", run_id=RUN)
    artifact = tool_json(model.seen[1])["data"]["artifact_id"]
    return {
        "claim": "Cancelled orders did not rise.",
        "evidence_artifact_ids": [artifact],
        "confidence": "high",
        **extra,
    }


def test_record_finding_defaults_keep_the_old_behaviour(env: Env) -> None:
    args = _args(env)
    res = env.gateway.call(
        "investigator", _phase(), "record_finding", args, env.runs.get(RUN), call_id="c9"
    )
    assert res.data["recorded"] is True and res.data["status"] == "supported"  # type: ignore[union-attr]
    [f] = env.ledger.list(RUN)
    assert f.status == "supported" and f.suggested_followups == []


def test_record_finding_takes_status_and_followups(env: Env) -> None:
    args = _args(
        env,
        status="refuted",
        suggested_followups=["check refunds", "check refunds", "split by region"],
    )
    res = env.gateway.call(
        "investigator", _phase(), "record_finding", args, env.runs.get(RUN), call_id="c9"
    )
    assert res.data["status"] == "refuted"  # type: ignore[union-attr]
    [f] = env.ledger.list(RUN)
    assert f.status == "refuted" and f.suggested_followups == ["check refunds", "split by region"]


def test_record_finding_rejects_an_unknown_status(env: Env) -> None:
    args = _args(env, status="proven")
    res = env.gateway.call(
        "investigator", _phase(), "record_finding", args, env.runs.get(RUN), call_id="c9"
    )
    assert res.code == "invalid_arguments"  # type: ignore[union-attr]
    assert env.ledger.list(RUN) == []


def _phase() -> Any:
    from dataworker.tools import Phase

    return Phase.EXECUTE
