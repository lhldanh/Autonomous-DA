from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from dataworker.events import InMemoryEventSink
from dataworker.observability import init_tracing, shutdown_tracing, span, tracing_enabled
from dataworker.tools import Agent, Phase, PolicyGateway, RunContext
from tests.llm.conftest import HttpError
from tests.tools.helpers import make_registry


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    exp = InMemorySpanExporter()
    init_tracing(exp)
    yield exp
    shutdown_tracing()


def test_off_by_default_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_ENABLED", raising=False)
    assert init_tracing() is False
    assert not tracing_enabled()
    with span("x", a=1) as sp:
        sp.set(b=2)
        sp.status(False)


def test_env_flag_enables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_ENABLED", "1")
    try:
        assert init_tracing() is True and tracing_enabled()
    finally:
        shutdown_tracing()


def test_exception_marks_error_and_propagates(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(ValueError), span("boom"):
        raise ValueError("secret text")
    (s,) = exporter.get_finished_spans()
    assert s.attributes is not None and s.attributes["status"] == "error"
    assert "secret" not in str(s.attributes) and "secret" not in str(s.status.description)


def test_tool_call_span(exporter: InMemorySpanExporter) -> None:
    gw = PolicyGateway(make_registry(), InMemoryEventSink())
    ctx = RunContext("run-1")
    gw.call(Agent.INVESTIGATOR, Phase.EXPLORE, "echo", {"text": "hidden"}, ctx, call_id="c1")
    gw.call(Agent.INVESTIGATOR, Phase.EXPLORE, "nope", {}, ctx, call_id="c2")
    ok, bad = exporter.get_finished_spans()
    assert ok.name == "tool_call" and ok.attributes is not None
    assert ok.attributes["tool"] == "echo" and ok.attributes["status"] == "ok"
    assert ok.attributes["run_id"] == "run-1"
    assert "hidden" not in str(ok.attributes)
    assert bad.attributes is not None
    assert bad.attributes["status"] == "error" and "error_code" in bad.attributes


def test_llm_call_span(exporter: InMemorySpanExporter, make_model) -> None:
    m = make_model([HttpError(429, {"retry-after": "1"}), "answer"], run_id="r1", caller="planner")
    m.invoke("prompt text")
    (s,) = exporter.get_finished_spans()
    a = s.attributes
    assert s.name == "llm_call" and a is not None
    assert (a["input_tokens"], a["output_tokens"], a["attempts"]) == (10, 5, 2)
    assert a["caller"] == "planner" and a["status"] == "ok"
    assert "prompt text" not in str(a)


def test_llm_failure_span(exporter: InMemorySpanExporter, make_model) -> None:
    m = make_model([ValueError("bad")])
    with pytest.raises(ValueError):
        m.invoke("x")
    (s,) = exporter.get_finished_spans()
    assert s.attributes is not None and s.attributes["status"] == "error"
