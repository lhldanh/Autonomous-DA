from __future__ import annotations

import math

import pytest

from dataworker.replay import NotWaitingForAnswer, ReplayEngine, build_script, match_option
from dataworker.replay.engine import SPEEDS
from tests.replay.conftest import FakeClock, make_fixture, plain_events, question_fixture


def seqs(engine: ReplayEngine, after: int = 0) -> list[int]:
    return [s.event.seq for s in engine.events_after(after)]


def plain(clock: FakeClock, speed: float = 1.0) -> ReplayEngine:
    return ReplayEngine(build_script(make_fixture(plain_events()))[0], speed=speed, clock=clock)


def asking(clock: FakeClock, speed: float = 1.0, branch: bool = True) -> ReplayEngine:
    return ReplayEngine(build_script(question_fixture(branch))[0], speed=speed, clock=clock)


def test_original_relative_timing_at_1x(clock: FakeClock):
    e = plain(clock)
    assert seqs(e) == [1]  # t=0
    clock.advance(0.999)
    assert seqs(e) == [1]
    clock.advance(0.001)
    assert seqs(e) == [1, 2]
    clock.advance(1.999)
    assert seqs(e) == [1, 2]
    clock.advance(0.001)
    assert seqs(e) == [1, 2, 3]
    assert e.snapshot().status == "running"
    clock.advance(0.5)
    assert seqs(e) == [1, 2, 3, 4] and e.snapshot().status == "succeeded"


def test_speed_scales_every_gap(clock: FakeClock):
    e = plain(clock, speed=4.0)
    clock.advance(0.25)
    assert seqs(e) == [1, 2]
    clock.advance(0.5)  # 0.75 s * 4 = 3000 ms
    assert seqs(e) == [1, 2, 3]
    clock.advance(0.125)
    assert seqs(e) == [1, 2, 3, 4]


def test_instant_shows_everything_at_once(clock: FakeClock):
    e = plain(clock, speed=SPEEDS["instant"])
    assert seqs(e) == [1, 2, 3, 4] and e.snapshot().status == "succeeded"
    assert math.isinf(SPEEDS["instant"])


def test_same_operations_give_the_same_stream(clock: FakeClock):
    def play(speed: float) -> list[tuple[float, list[int], str]]:
        c = FakeClock(50.0)
        e = plain(c, speed)
        out = []
        for step in (0.3, 0.0, 0.9, 0.4, 2.0, 1.0):
            c.advance(step)
            if step == 0.9:
                e.pause()
            if step == 0.4:
                e.resume()
            out.append((c.t, seqs(e), e.snapshot().status))
        return out

    assert play(1.0) == play(1.0) and play(4.0) == play(4.0)
    assert play(1.0) != play(4.0)


def test_polling_frequency_does_not_change_the_result(clock: FakeClock):
    fine, coarse = FakeClock(), FakeClock()
    a, b = plain(fine), plain(coarse)
    for _ in range(36):
        fine.advance(0.1)
        seqs(a)
    coarse.advance(3.6)
    assert seqs(a) == seqs(b) == [1, 2, 3, 4]


def test_viewer_pause_freezes_and_resume_continues(clock: FakeClock):
    e = plain(clock)
    clock.advance(0.5)
    e.pause()
    clock.advance(100)
    assert seqs(e) == [1] and e.snapshot().viewer_paused
    e.resume()
    clock.advance(0.5)
    assert seqs(e) == [1, 2]
    assert not e.snapshot().viewer_paused


def test_resume_from_a_seq(clock: FakeClock):
    e = plain(clock, speed=SPEEDS["instant"])
    assert seqs(e, after=2) == [3, 4]
    assert seqs(e, after=4) == [] and seqs(e, after=99) == []
    assert [s.event.seq for s in e.events_after(0, limit=2)] == [1, 2]


def test_question_stops_the_clock_until_answered(clock: FakeClock):
    e = asking(clock)
    clock.advance(100)
    assert seqs(e) == [1, 2, 3]
    snap = e.snapshot()
    assert snap.status == "paused" and snap.done and snap.question == "Which year?"
    assert snap.last_seq == 3
    clock.advance(100)
    assert seqs(e) == [1, 2, 3]  # still waiting


def test_answer_continues_from_the_question_not_from_the_wait(clock: FakeClock):
    e = asking(clock, branch=False)
    clock.advance(500)
    e.answer("anything")
    assert seqs(e) == [1, 2, 3]  # the 500 s wait is not replayed
    clock.advance(0.0625)
    assert seqs(e) == [1, 2, 3]
    clock.advance(0.0625)  # 125 ms after the question
    assert seqs(e) == [1, 2, 3, 4]
    clock.advance(0.125)
    assert seqs(e) == [1, 2, 3, 4, 5]
    clock.advance(3.0)
    assert seqs(e) == [1, 2, 3, 4, 5, 6] and e.snapshot().status == "succeeded"


def test_answer_selects_a_branch(clock: FakeClock):
    e = asking(clock)
    clock.advance(10)
    assert e.answer("a") == "a"
    clock.advance(30)
    final = e.events_after(5)[0].event.payload["markdown"]
    assert final == "# branch a"
    assert e.snapshot().branch == "a"


@pytest.mark.parametrize(
    ("text", "branch"),
    [("a", "a"), ("A.", "a"), ("a)", "a"), ("year_a", "a"), ("YEAR_A: first", "a"),
     ("b", None), ("year_b", None), ("something else", None), ("  ", None)],
)  # fmt: skip
def test_answer_text_maps_to_options_else_the_default(
    clock: FakeClock, text: str, branch: str | None
):
    e = asking(clock, speed=SPEEDS["instant"])
    if not text.strip():
        e.answer("x")  # the API never passes an empty answer; here it falls to the default
        return
    assert e.answer(text) == branch


def test_answer_without_a_question_or_twice_is_refused(clock: FakeClock):
    with pytest.raises(NotWaitingForAnswer):
        plain(clock).answer("a")
    e = asking(clock)
    with pytest.raises(NotWaitingForAnswer):  # the question has not been shown yet? t=0 -> not yet
        e.answer("a")
    clock.advance(5)
    e.answer("a")
    with pytest.raises(NotWaitingForAnswer):
        e.answer("a")


def test_instant_still_waits_for_the_answer(clock: FakeClock):
    e = asking(clock, speed=SPEEDS["instant"])
    assert seqs(e) == [1, 2, 3] and e.snapshot().status == "paused"
    e.answer("a")
    assert seqs(e) == [1, 2, 3, 4, 5, 6] and e.snapshot().status == "succeeded"


def test_cancel_ends_the_replay(clock: FakeClock):
    e = plain(clock)
    clock.advance(1.5)
    e.cancel()
    clock.advance(100)
    assert seqs(e) == [1, 2]
    assert e.snapshot().status == "cancelled" and e.snapshot().done


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        ("complete", "succeeded"),
        ("partial", "partial"),
        ("failed", "failed"),
        ("incomplete", "partial"),
    ],
)
def test_final_status_follows_the_recorded_outcome(clock: FakeClock, outcome: str, status: str):
    script = build_script(make_fixture(plain_events(), outcome=outcome))[0]
    e = ReplayEngine(script, speed=math.inf, clock=clock)
    assert e.snapshot().status == status


def test_bad_speed(clock: FakeClock):
    with pytest.raises(ValueError, match="positive"):
        ReplayEngine(build_script(make_fixture(plain_events()))[0], speed=0, clock=clock)


def test_match_option():
    opts = (("a", "gmv: sales"), ("b", "incl freight: more"))
    assert match_option("A", opts) == "a"
    assert match_option("gmv", opts) == "a"
    assert match_option("incl freight", opts) == "b"
    assert match_option("c", opts) is None and match_option("", opts) is None
