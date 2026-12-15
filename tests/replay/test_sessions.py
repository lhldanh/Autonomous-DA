from __future__ import annotations

import pytest

from dataworker.replay import (
    FixtureStore,
    ReplaySessions,
    SessionLimits,
    SessionRefused,
    UnknownSpeed,
)
from tests.replay.conftest import FakeClock


def fixture(store: FixtureStore):
    f = store.get("orders-by-status")
    assert f is not None
    return f


def test_ids_are_unguessable_prefixed_tokens(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(clock=clock)
    a, b = (s.create(fixture(demo_store), "1x", "ip") for _ in range(2))
    assert a.id != b.id and a.id.startswith("rp_") and len(a.id) == 3 + 24
    assert s.get(a.id) is a and s.get("rp_nope") is None
    assert s.is_session_id(a.id) and not s.is_session_id("run_abc")


def test_unknown_speed(demo_store: FixtureStore, clock: FakeClock):
    with pytest.raises(UnknownSpeed):
        ReplaySessions(clock=clock).create(fixture(demo_store), "100x", "ip")


def test_global_cap_counts_unfinished_sessions(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(SessionLimits(max_active=2, max_active_per_client=9), clock=clock)
    s.create(fixture(demo_store), "1x", "a")
    s.create(fixture(demo_store), "1x", "b")
    with pytest.raises(SessionRefused) as exc:
        s.create(fixture(demo_store), "1x", "c")
    assert exc.value.code == "replay_busy" and exc.value.retry_after > 0


def test_per_client_cap(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(SessionLimits(max_active=10, max_active_per_client=2), clock=clock)
    s.create(fixture(demo_store), "1x", "a")
    s.create(fixture(demo_store), "1x", "a")
    with pytest.raises(SessionRefused) as exc:
        s.create(fixture(demo_store), "1x", "a")
    assert exc.value.code == "too_many_sessions"
    s.create(fixture(demo_store), "1x", "b")  # another client is unaffected


def test_finished_sessions_free_their_slot_but_stay_readable(
    demo_store: FixtureStore, clock: FakeClock
):
    s = ReplaySessions(SessionLimits(max_active=1, max_active_per_client=1), clock=clock)
    first = s.create(fixture(demo_store), "1x", "a")
    clock.advance(60)  # the 17 s recording is over
    second = s.create(fixture(demo_store), "1x", "a")
    assert s.get(first.id) is first and s.get(second.id) is second


def test_cancelling_frees_the_slot(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(SessionLimits(max_active=1, max_active_per_client=1), clock=clock)
    first = s.create(fixture(demo_store), "1x", "a")
    first.engine.cancel()
    s.create(fixture(demo_store), "1x", "a")


def test_ttl_expiry(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(SessionLimits(ttl_s=100), clock=clock)
    a = s.create(fixture(demo_store), "1x", "a")
    assert s.remaining_s(a) == 100
    clock.advance(99.9)
    assert s.get(a.id) is a
    clock.advance(0.2)
    assert s.get(a.id) is None and len(s) == 0


def test_stored_sessions_are_bounded(demo_store: FixtureStore, clock: FakeClock):
    s = ReplaySessions(
        SessionLimits(max_active=50, max_active_per_client=50, max_stored=3), clock=clock
    )
    done = s.create(fixture(demo_store), "instant", "a")
    live = [s.create(fixture(demo_store), "1x", "a") for _ in range(2)]
    assert len(s) == 3
    s.create(fixture(demo_store), "1x", "a")  # evicts the finished one
    assert s.get(done.id) is None and all(s.get(x.id) for x in live)
    with pytest.raises(SessionRefused):  # nothing finished left to evict
        s.create(fixture(demo_store), "1x", "a")
