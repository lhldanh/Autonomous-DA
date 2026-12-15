"""Export a finished run as a JSON fixture for a replay-only public demo.

The fixture is a self-contained, versioned snapshot of what the run did: its events (payloads
re-redacted, absolute timestamps replaced by offsets, internal idempotency keys dropped), plus
the objective and the final report taken from the event stream. A replay front end needs nothing
else: no database, no model, no data source.

Schema (version 1):

    {"schema": "dataworker.run_fixture", "version": 1,
     "run": {"id", "objective", "outcome", "report_kind", "report_markdown",
             "report_truncated", "duration_ms"},
     "events": [{"seq", "t_ms", "type", "node", "payload", "payload_truncated",
                 "input_tokens", "output_tokens", "duration_ms", "agent_run_id"?}, ...]}

`agent_run_id` is optional and only present on events of an agent run (trace viewer tree).

A breaking change bumps `version`; `load_fixture` refuses versions it does not know.
Result heads inside events are real rows of the queried dataset: review a fixture before
publishing it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from dataworker.cli.trace import run_outcome
from dataworker.db.models import EventType
from dataworker.events import EventRecord, default_redact

FIXTURE_SCHEMA = "dataworker.run_fixture"
FIXTURE_VERSION = 1
SUPPORTED_VERSIONS = frozenset({1})
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)  # replay clock origin; real times are not exported


class FixtureError(ValueError):
    """The file is not a fixture this version can read."""


def _final_report(events: Sequence[EventRecord]) -> dict[str, Any] | None:
    for e in reversed(events):
        if e.event_type is EventType.TOOL_RESULT and e.payload.get("kind") == "final_report":
            return e.payload
    return None


def _objective(events: Sequence[EventRecord]) -> str | None:
    for e in events:
        if e.event_type is EventType.TOOL_RESULT and e.payload.get("kind") == "run_started":
            return str(e.payload.get("objective"))
    return None


def build_fixture(events: Sequence[EventRecord]) -> dict[str, Any]:
    if not events:
        raise FixtureError("the run has no events to export")
    t0 = events[0].ts
    report = _final_report(events)
    last = events[-1].ts
    exported = [
        {
            "seq": e.seq,
            "t_ms": int((e.ts - t0).total_seconds() * 1000),
            "type": e.event_type.value,
            "node": e.node,
            "payload": default_redact(e.payload),
            "payload_truncated": e.payload_truncated,
            "input_tokens": e.input_tokens,
            "output_tokens": e.output_tokens,
            "duration_ms": e.duration_ms,
            **({"agent_run_id": e.agent_run_id} if e.agent_run_id else {}),
        }
        for e in events
    ]
    return {
        "schema": FIXTURE_SCHEMA,
        "version": FIXTURE_VERSION,
        "run": {
            "id": events[0].run_id,
            "objective": default_redact(_objective(events)),
            "outcome": run_outcome(events),
            "report_kind": report.get("report_kind") if report else None,
            "report_markdown": default_redact(report.get("markdown")) if report else None,
            "report_truncated": bool(report.get("markdown_truncated")) if report else False,
            "duration_ms": int((last - t0).total_seconds() * 1000),
        },
        "events": exported,
    }


def write_fixture(path: Path, fixture: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Fixture:
    run: dict[str, Any]
    events: list[EventRecord]


def parse_fixture(data: Any) -> Fixture:
    if not isinstance(data, dict) or data.get("schema") != FIXTURE_SCHEMA:
        raise FixtureError(f"not a {FIXTURE_SCHEMA} file")
    if data.get("version") not in SUPPORTED_VERSIONS:
        raise FixtureError(
            f"unsupported fixture version {data.get('version')!r}; "
            f"this build reads {sorted(SUPPORTED_VERSIONS)}"
        )
    run = data["run"]
    try:
        events = [
            EventRecord(
                run_id=str(run["id"]),
                seq=int(e["seq"]),
                ts=_EPOCH + timedelta(milliseconds=int(e["t_ms"])),
                event_type=EventType(e["type"]),
                node=e.get("node"),
                payload=e.get("payload") or {},
                payload_truncated=bool(e.get("payload_truncated")),
                input_tokens=e.get("input_tokens"),
                output_tokens=e.get("output_tokens"),
                duration_ms=e.get("duration_ms"),
                agent_run_id=e.get("agent_run_id"),
            )
            for e in data["events"]
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise FixtureError(f"malformed fixture: {exc}") from exc
    return Fixture(run=run, events=events)


def load_fixture(path: Path) -> Fixture:
    try:
        return parse_fixture(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc:
        raise FixtureError(f"{path} is not valid JSON: {exc}") from exc
