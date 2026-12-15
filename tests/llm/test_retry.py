import pytest

from dataworker.llm import LLMRetryExhausted, RetryPolicy
from dataworker.llm.retry import is_transient, retry_after_seconds
from tests.llm.conftest import HttpError


def test_retries_transient_then_succeeds(make_model, fake_time):
    m = make_model([HttpError(429), HttpError(503), TimeoutError(), "ok"])
    assert m.invoke("hi").content == "ok"
    assert len(fake_time.sleeps) == 3
    # full jitter: delay i is within [0, min(8, 2**(i-1))]
    for i, s in enumerate(fake_time.sleeps, start=1):
        assert 0 <= s <= min(8, 2 ** (i - 1))


def test_gives_up_with_typed_error(make_model, recorder):
    m = make_model([HttpError(500)] * 4)
    with pytest.raises(LLMRetryExhausted) as ei:
        m.invoke("hi")
    assert ei.value.attempts == 4
    assert isinstance(ei.value.last_error, HttpError)
    (ev,) = recorder.events
    assert not ev.success and ev.attempts == 4


def test_non_transient_not_retried(make_model, fake_time):
    m = make_model([HttpError(400), "never"])
    with pytest.raises(HttpError):
        m.invoke("hi")
    assert fake_time.sleeps == []


def test_retry_after_honored_and_capped(make_model, fake_time):
    m = make_model(
        [HttpError(429, {"retry-after": "7"}), HttpError(429, {"Retry-After": "999"}), "ok"]
    )
    m.invoke("hi")
    assert fake_time.sleeps == [7.0, 60.0]


def test_retry_after_http_date_and_garbage():
    assert retry_after_seconds(HttpError(429, {"retry-after": "soon"})) is None
    assert retry_after_seconds(HttpError(429)) is None
    past = retry_after_seconds(HttpError(429, {"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}))
    assert past == 0.0


def test_is_transient_classification():
    assert is_transient(HttpError(429))
    assert is_transient(HttpError(502))
    assert not is_transient(HttpError(401))
    assert is_transient(TimeoutError())
    assert not is_transient(ValueError("x"))

    class ReadTimeout(Exception): ...

    assert is_transient(ReadTimeout())


def test_policy_validation():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
