"""Free-text and list arguments are shortened with a note, never refused for length alone."""

from __future__ import annotations

from typing import Any

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.orchestrator.phases import Phase
from dataworker.tools import Agent, PolicyGateway, RunContext, ToolError, ToolResult
from dataworker.tools.common import fit_list, fit_text, shorten_text
from dataworker.tools.orchestrator_tools import (
    CancelInvestigationResult,
    CollectFindingsResult,
    RequestClarificationResult,
)
from dataworker.tools.toolset import build_orchestrator_registry, orchestrator_budget
from tests.tools.toolset_env import Toolset

SENT = "The late share is 23.9 percent among delivered orders. "


@pytest.fixture
def ts() -> Toolset:
    return Toolset()


def test_shorten_text_prefers_a_sentence_end_then_a_word() -> None:
    out = shorten_text(SENT * 10, 300)
    assert len(out) <= 300 and out.endswith(".")
    words = shorten_text("word " * 100, 50)
    assert len(words) <= 50 and words.endswith("\u2026")
    assert shorten_text("  short   text ", 50) == "short text"


def test_fit_helpers_note_what_they_cut() -> None:
    notes: list[str] = []
    assert fit_text("a b c", 10, "x", notes) == "a b c" and notes == []
    fit_text("w" * 50 + " " + "v" * 50, 40, "caveat", notes)
    assert "caveat shortened from 101 to" in notes[0] and "limit 40" in notes[0]
    notes.clear()
    assert fit_list(["a", "b", "a", "c"], 2, "ids", notes) == ["a", "b"]
    assert any("duplicate" in n for n in notes) and any("first 2 of 3" in n for n in notes)


def test_record_finding_shortens_a_long_caveat_instead_of_failing(ts: Toolset) -> None:
    # b14_1: a 300+ character caveat failed the call and the investigator ran out of budget
    aid = ts.sql()
    caveat = "Payment rows with a missing method were excluded from the totals. " * 10
    assert len(caveat) > 300
    spec = ts.registry.get("record_finding")
    assert spec.args_model.model_json_schema()["properties"]["caveat"]["maxLength"] == 300
    res = ts.ok(
        "record_finding",
        {
            "claim": "Credit cards carry most payment value.",
            "evidence_artifact_ids": [aid],
            "confidence": "medium",
            "caveat": caveat,
        },
    ).data
    stored = ts.ledger.list("run-t")[-1].caveat
    assert stored is not None and len(stored) <= 300 and stored.endswith(".")
    assert any(
        f"caveat shortened from {len(caveat)} to {len(stored)}" in w for w in res["warnings"]
    )
    # the cap on what is accepted at all is 1200
    bad = ts.call(
        "record_finding",
        {
            "claim": "Credit cards carry most payment value.",
            "evidence_artifact_ids": [aid],
            "confidence": "low",
            "caveat": "x" * 1300,
        },
    )
    assert isinstance(bad, ToolError)


def test_record_finding_blank_caveat_is_none_and_lists_are_trimmed(ts: Toolset) -> None:
    aid = ts.sql()
    res = ts.ok(
        "record_finding",
        {
            "claim": "Six orders exist in the table.",
            "evidence_artifact_ids": [aid] * 14,
            "confidence": "low",
            "caveat": "   ",
            "memory_ids": [f"m{i}" for i in range(9)],
        },
    ).data
    assert ts.ledger.list("run-t")[-1].caveat is None
    assert ts.ledger.list("run-t")[-1].evidence_artifact_ids == [aid]
    assert any("duplicate" in w for w in res["warnings"])


def test_record_finding_shortens_long_memory_suggestions(ts: Toolset) -> None:
    aid = ts.sql()
    res = ts.call(
        "record_finding",
        {
            "claim": "Six orders exist in the table.",
            "evidence_artifact_ids": [aid],
            "confidence": "low",
            "memory_suggestions": [
                {
                    "kind": "data_quirk",
                    "key": "orders delivered date is nullable for cancelled and missing orders, "
                    "filter before using it in any average or percentile calculation",
                    "content": "The delivered date is empty for cancelled orders. "
                    + " ".join(f"Table {i} is checked in step {i * 3}." for i in range(30)),
                }
            ],
        },
    )
    assert isinstance(res, ToolResult), res
    sug = ts.ledger.list("run-t")[-1].memory_suggestions
    assert len(sug) == 1 and len(sug[0].key) <= 80 and len(sug[0].content) <= 300


def test_cite_evidence_caps_long_lists_with_a_note(ts: Toolset) -> None:
    aid = ts.sql()
    out = ts.ok("cite_evidence", {"artifact_ids": [aid, aid, aid], "finding_ids": ["f1"] * 3}).data
    assert len(out["artifacts"]) == 1 and out["notes"]
    many = [f"art-{i}" for i in range(15)]
    out = ts.ok("cite_evidence", {"artifact_ids": many}).data
    assert len(out["artifacts"]) == 10 and any("first 10 of 15" in n for n in out["notes"])


def test_search_inputs_are_shortened_with_a_note(ts: Toolset) -> None:
    out = ts.ok("search_schema", {"query": "orders " * 80}).data
    assert out["note"] and "query shortened" in out["note"]
    out = ts.ok("recall_memory", {"query": "orders " * 80}).data
    assert out["note"] and "query shortened" in out["note"]


def test_execute_sql_and_explain_accept_long_or_extra_purpose(ts: Toolset) -> None:
    sql = "SELECT * FROM orders"
    assert ts.ok("execute_sql", {"sql": sql, "purpose": "List the orders. " * 40}).ok
    # b-runs: explain_query was called with `purpose` like execute_sql and was refused
    assert ts.ok("explain_query", {"sql": sql, "purpose": "check cost"}).ok
    assert isinstance(ts.call("execute_sql", {"sql": sql, "purpose": "x" * 1300}), ToolError)


def test_chart_title_is_shortened_with_a_warning(ts: Toolset) -> None:
    aid = ts.sql()
    agg = ts.ok(
        "aggregate_artifact",
        {
            "artifact_id": aid,
            "group_by": ["status"],
            "aggregations": [{"fn": "sum", "column": "amount", "alias": "total"}],
        },
    ).data["artifact_id"]
    out = ts.ok(
        "chart_spec",
        {"artifact_id": agg, "type": "bar", "x": "status", "y": "total", "title": "Sales " * 40},
    ).data
    assert len(out["spec"]["title"]) <= 120
    assert any("title shortened" in w for w in out["warnings"])


class _Backend:
    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def spawn(self, args: Any, ctx: Any) -> Any:
        raise NotImplementedError

    def collect(self, args: Any, ctx: Any) -> CollectFindingsResult:
        self.seen["handles"] = args.handles
        return CollectFindingsResult(
            investigations=[], still_running=0, pool_tokens_left=0, waited_s=0.0
        )

    def cancel(self, args: Any, ctx: Any) -> CancelInvestigationResult:
        self.seen["reason"] = args.reason
        return CancelInvestigationResult(handle=args.handle, step_id="s", cancelled=True, note="ok")

    def clarify(self, args: Any, ctx: Any) -> RequestClarificationResult:
        self.seen["question"] = args.question
        return RequestClarificationResult(status="asked", note="asked")


def _orch(tool: str, args: dict[str, Any]) -> tuple[Any, _Backend]:
    be = _Backend()
    gw = PolicyGateway(build_orchestrator_registry(be), InMemoryEventSink())  # type: ignore[arg-type]
    ctx = RunContext("run-o", budget=orchestrator_budget())
    return gw.call(Agent.ORCHESTRATOR, Phase.EXECUTE, tool, args, ctx), be


def test_orchestrator_text_and_handles_are_shortened_with_a_note() -> None:
    out, be = _orch("cancel_investigation", {"handle": "inv-1", "reason": "stuck. " * 100})
    assert isinstance(out, ToolResult) and len(be.seen["reason"]) <= 200
    assert out.data["note"].startswith("ok") and "reason shortened" in out.data["note"]
    q = "Does revenue mean gross or net? I assume net. " * 20
    out, be = _orch("request_clarification", {"question": q})
    assert isinstance(out, ToolResult) and len(be.seen["question"]) <= 300
    assert "question shortened" in out.data["note"]
    handles = [f"inv-{i}" for i in range(45)]
    out, be = _orch("collect_findings", {"handles": handles})
    assert isinstance(out, ToolResult) and len(be.seen["handles"]) == 30
    assert "first 30 of 45" in out.data["note"]
