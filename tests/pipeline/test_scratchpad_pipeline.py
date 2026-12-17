"""PIPELINE_SCRATCHPAD end to end with fakes: the notes an investigator writes never reach the
Memory Manager, a prompt of another agent or the final report, and only a count survives the
agent run (in the `agent_run` span)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from dataworker.eval.offline import SimModel
from dataworker.observability.tracing import init_tracing, shutdown_tracing
from tests.pipeline.test_all_flags_on import CASE, RUN, WS, Env, all_on

MARK = "SCRATCH-ONLY-MARKER"
NOTE_TEXT = "z" * 90 + MARK  # the marker sits past the 80-char event preview


class NotingSim(SimModel):
    """Investigators that write a working note next to their first query."""

    def _investigate(self, messages: list[Any]) -> AIMessage:
        msg = super()._investigate(messages)
        if not any(isinstance(m, ToolMessage) for m in messages):
            note = {
                "name": "note",
                "args": {"kind": "fact", "text": NOTE_TEXT, "refs": []},
                "id": "cn",
                "type": "tool_call",
            }
            return msg.model_copy(update={"tool_calls": [note, *msg.tool_calls]})
        return msg


@pytest.fixture
def spans() -> Any:
    exporter = InMemorySpanExporter()
    init_tracing(exporter)
    yield exporter
    shutdown_tracing()


def test_notes_never_reach_memory_prompts_report_or_events(tmp_path: Path, spans: Any) -> None:
    env = Env(tmp_path, sim=NotingSim())
    result = env.pipeline(all_on()).run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors

    # the investigators did write notes (one per investigator run), each logged with a preview
    notes = env.kinds("scratchpad_note")
    assert len(notes) >= 4
    assert all(n["note_kind"] == "fact" and len(n["preview"]) <= 80 for n in notes)

    # ... and the text went nowhere else: memory store (any field), reflect and orchestrator
    # prompts, every investigator's ledger finding, the report, every event, the agent runs
    stores = json.dumps([m.model_dump(mode="json") for m in env.store.list(WS)], default=str)
    prompts = "\n".join(
        str(m.content) for msgs in [*env.reflect.calls, *env.orchestrator.seen] for m in msgs
    )
    findings = json.dumps([f.model_dump(mode="json") for f in env.ledger.list(RUN)], default=str)
    events = json.dumps([e.payload for e in env.events()], default=str)
    runs = json.dumps([a.model_dump(mode="json") for a in env.agents.list(RUN)], default=str)
    for haystack in (stores, prompts, findings, events, runs, result.report or ""):
        assert MARK not in haystack

    # only a count is left on the agent_run span of every investigator
    runs_spans = [
        s
        for s in spans.get_finished_spans()
        if s.name == "agent_run" and s.attributes["agent"] == "investigator"
    ]
    assert runs_spans
    assert all(s.attributes["scratchpad_notes"] == 1 for s in runs_spans)
    assert all(MARK not in json.dumps(dict(s.attributes), default=str) for s in runs_spans)
