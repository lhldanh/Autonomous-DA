import pytest

from dataworker.llm import UsageEvent
from tests.llm.conftest import HttpError


def test_records_tokens_latency_model_and_attribution(make_model, recorder, fake_time):
    m = make_model([HttpError(429, {"retry-after": "2"}), "ok"], run_id="run-1", caller="planner")
    m.invoke("hi")
    (ev,) = recorder.events
    assert (ev.run_id, ev.caller, ev.model) == ("run-1", "planner", "fake-model")
    assert (ev.input_tokens, ev.output_tokens, ev.total_tokens) == (10, 5, 15)
    assert ev.attempts == 2 and ev.success
    assert ev.latency_s == pytest.approx(2.0)  # fake clock advanced only by the backoff sleep


def test_aggregates_per_run_and_caller(make_model, recorder):
    a = make_model(["x", "y"], run_id="r1", caller="planner")
    b = a.attributed(caller="verifier")
    c = make_model(["z"], run_id="r2", caller="planner")
    a.invoke("1")
    b.invoke("2")  # shares inner script with `a`
    c.invoke("3")
    by_run = recorder.by_run()
    assert by_run["r1"].calls == 2 and by_run["r1"].total_tokens == 30
    assert by_run["r2"].calls == 1
    assert set(recorder.by_caller("r1")) == {"planner", "verifier"}
    assert recorder.totals().calls == 3


def test_missing_usage_counts_zero_and_response_metadata_fallback(make_model, recorder):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from dataworker.llm.usage import extract_token_counts

    msg = AIMessage(
        content="x", response_metadata={"token_usage": {"prompt_tokens": 3, "completion_tokens": 4}}
    )
    assert extract_token_counts(ChatResult(generations=[ChatGeneration(message=msg)])) == (3, 4)
    bare = AIMessage(content="x")
    assert extract_token_counts(ChatResult(generations=[ChatGeneration(message=bare)])) == (0, 0)


def test_custom_recorder_interface(make_model):
    seen: list[UsageEvent] = []

    class R:
        def record(self, event: UsageEvent) -> None:
            seen.append(event)

    m = make_model(["ok"]).model_copy(update={"recorder": R()})
    m.invoke("hi")
    assert len(seen) == 1
