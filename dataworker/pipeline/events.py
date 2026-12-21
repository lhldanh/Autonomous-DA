"""Event helpers shared by the pipeline nodes. Telemetry never breaks a run."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink

PIPELINE_NODE = "pipeline"
EVENT_RUN_STARTED = "run_started"
EVENT_PIPELINE_CONFIGURED = "pipeline_configured"
EVENT_FINAL_REPORT = "final_report"
EVENT_SCHEMA_EXPLORED = "schema_explored"
EVENT_ASSUMPTION = "ambiguity_assumed"
EVENT_VERIFIED = "verified"
EVENT_VERIFICATION_SKIPPED = "verification_skipped"
EVENT_FINDING_DEDUPLICATED = "finding_deduplicated"
EVENT_SYNTHESIS_BUILT = "synthesis_built"
EVENT_SYNTHESIS_FALLBACK = "synthesis_fallback"
TOOL_RUN_SQL = "run_sql"
MAX_REPORT_IN_EVENT = 12_000  # keeps the payload under the sink's 16 KiB cap


def emit(
    sink: EventSink,
    run_id: str,
    event_type: EventType,
    node: str,
    payload: dict[str, Any],
    *,
    duration_ms: int | None = None,
    key: str | None = None,
) -> None:
    with contextlib.suppress(Exception):
        sink.emit(
            run_id,
            event_type,
            node=node,
            payload=payload,
            duration_ms=duration_ms,
            idempotency_key=key,
        )


def unique_step() -> int:
    """A per-process number for event-callback keys: unique across node executions and, in
    practice, across a resume in a new process (keys are `<node>:<step>:<kind>:<n>`)."""
    return time.time_ns() // 1_000_000
