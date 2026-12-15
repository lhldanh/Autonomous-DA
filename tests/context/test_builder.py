from __future__ import annotations

import json
import random

import pytest

from dataworker.context import (
    ContextBuilder,
    ContextOverflow,
    Item,
    Section,
    Strategy,
    items_of,
)


class LenCounter:
    """One token per character: makes budgets exact and easy to reason about."""

    def count(self, text: str) -> int:
        return len(text)


def builder(budget: int, overhead: int = 0) -> ContextBuilder:
    return ContextBuilder(budget, counter=LenCounter(), message_overhead=overhead)


def sec(name: str, text: str, **kw: object) -> Section:
    return Section(name=name, text=text, **kw)  # type: ignore[arg-type]


def total(built, overhead: int = 0) -> int:  # type: ignore[no-untyped-def]
    return sum(len(m.content) + overhead for m in built.messages)


# --- exactness at the boundary -------------------------------------------------------------


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_budget_boundary_mandatory(delta: int) -> None:
    sections = [
        sec("a", "x" * 10, mandatory=True, role="system"),
        sec("b", "y" * 20, mandatory=True),
    ]
    need = 10 + 20 + 2 * 3  # two messages, 3 overhead each
    b = builder(need + delta, overhead=3)
    if delta < 0:
        with pytest.raises(ContextOverflow) as ei:
            b.build(sections)
        assert "a=10" in str(ei.value) and "b=20" in str(ei.value)
        assert ei.value.budget == need + delta
    else:
        built = b.build(sections)
        assert built.report.total_tokens == need
        assert built.report.compacted == () and built.report.dropped == ()


@pytest.mark.parametrize("delta", [-1, 0])
def test_boundary_optional_dropped_not_truncated(delta: int) -> None:
    sections = [sec("m", "m" * 10, mandatory=True), sec("o", "o" * 10)]
    built = builder(10 + 2 + 10 + delta).build(sections)
    assert built.report.dropped == (() if delta == 0 else ("o",))
    assert built.report.total_tokens <= 22 + delta


def test_elide_hits_target_exactly() -> None:
    text = "".join(chr(97 + i % 26) for i in range(1000))
    s = sec("t", text, strategy=Strategy.ELIDE_MIDDLE, max_tokens=300)
    built = builder(10_000).build([s])
    out = built.messages[0].content
    assert len(out) <= 300 and len(out) >= 280  # tight: marker overhead only
    assert out.startswith(text[:100]) and out.endswith(text[-100:])
    assert "chars elided" in out
    [r] = built.report.sections
    assert r.status == "compacted" and r.actions[0].kind == "elide_middle"
    assert r.actions[0].reason == "section_max"


# --- priorities, floors, order ---------------------------------------------------------------


def test_lowest_priority_shrinks_first_and_floor_is_respected() -> None:
    low = sec("low", "l" * 400, priority=10, min_tokens=150, strategy=Strategy.ELIDE_MIDDLE)
    high = sec("high", "h" * 400, priority=90, strategy=Strategy.ELIDE_MIDDLE)
    built = builder(700).build([high, low])
    r = {s.name: s for s in built.report.sections}
    assert r["high"].status == "kept"
    assert r["low"].tokens >= 150
    assert built.report.total_tokens <= 700


def test_priority_tie_shrinks_later_section_first() -> None:
    a = sec("a", "a" * 300, priority=5, strategy=Strategy.ELIDE_MIDDLE)
    b = sec("b", "b" * 300, priority=5, strategy=Strategy.ELIDE_MIDDLE)
    r = {s.name: s for s in builder(500).build([a, b]).report.sections}
    assert r["a"].status == "kept" and r["b"].status == "compacted"


def test_never_reorders_and_roles_merge() -> None:
    secs = [
        sec("s", "SYS", role="system", mandatory=True),
        sec("u1", "ONE"),
        sec("u2", "TWO", title="T"),
        sec("u3", "THREE"),
    ]
    built = builder(1000).build(secs)
    assert [m.role for m in built.messages] == ["system", "user"]
    assert built.messages[1].content == "ONE\n\n## T\nTWO\n\nTHREE"
    assert [s.name for s in built.report.sections] == ["s", "u1", "u2", "u3"]


def test_dropped_optional_keeps_order_of_rest() -> None:
    secs = [
        sec("a", "A" * 30, priority=50),
        sec("b", "B" * 30, priority=1),
        sec("c", "C" * 30, priority=50),
    ]
    built = builder(64).build(secs)
    assert built.report.dropped == ("b",)
    text = built.messages[0].content
    assert text.index("A") < text.index("C") and "B" not in text


def test_mandatory_never_dropped_overflow_is_clear() -> None:
    with pytest.raises(ContextOverflow, match="budget is 10"):
        builder(10).build([sec("big", "x" * 50, mandatory=True)])


def test_mandatory_over_own_max_with_no_strategy_overflows() -> None:
    with pytest.raises(ContextOverflow, match=r"'big'.*max is 20"):
        builder(1000).build([sec("big", "x" * 50, mandatory=True, max_tokens=20)])


def test_optional_over_own_max_with_no_strategy_is_dropped() -> None:
    built = builder(1000).build([sec("o", "x" * 50, max_tokens=20), sec("k", "k", mandatory=True)])
    assert built.report.dropped == ("o",)
    assert built.report.sections[0].actions[0].reason == "section_max"


def test_empty_sections() -> None:
    built = builder(100).build([sec("e", "  "), sec("k", "keep")])
    assert [s.status for s in built.report.sections] == ["empty", "kept"]
    with pytest.raises(ValueError, match="mandatory section 'e' is empty"):
        builder(100).build([sec("e", "", mandatory=True)])


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        builder(100).build([sec("a", "x"), sec("a", "y")])
    with pytest.raises(ValueError):
        Section("a", text="x", items=items_of(["y"]))
    with pytest.raises(ValueError):
        Section("a", text="x", min_tokens=5, max_tokens=2)
    with pytest.raises(ValueError):
        Section("a", text="x", role="tool")
    with pytest.raises(ValueError):
        Section("a", text="x", strategy=Strategy.SHRINK_OLDEST_FIRST)
    with pytest.raises(ValueError):
        ContextBuilder(0)
    with pytest.raises(ValueError):
        Item(())


# --- item strategies ---------------------------------------------------------------------------


def test_few_shot_drops_lowest_score_keeps_order() -> None:
    items = tuple(
        Item.of(f"EX{i}" + "." * 20, score=s, key=f"e{i}") for i, s in enumerate([3, 1, 2])
    )
    s = sec_items("few", items, Strategy.SHRINK_LOWEST_SCORE_FIRST, omitted_noun="examples")
    full = len("\n".join(i.variants[0] for i in items))
    built = builder(full - 1).build([s])
    body = built.messages[0].content
    assert "EX1" not in body and body.index("EX0") < body.index("EX2")
    assert body.endswith("[1 examples omitted]")
    kinds = [a.kind for a in built.report.sections[0].actions]
    assert kinds == ["drop_item"]


def sec_items(name: str, items: tuple[Item, ...], strategy: Strategy, **kw: object) -> Section:
    return Section(name=name, items=items, strategy=strategy, **kw)  # type: ignore[arg-type]


def test_findings_collapse_oldest_first_before_dropping() -> None:
    items = tuple(
        Item((f"F{i} " + "full " * 20, f"F{i} short", f"F{i}"), key=f"f{i}") for i in range(4)
    )
    s = sec_items("f", items, Strategy.SHRINK_OLDEST_FIRST)
    body_full = "\n".join(i.variants[0] for i in items)
    # a little under the full size: only the oldest finding is collapsed
    built = builder(len(body_full) - 10).build([s])
    lines = built.messages[0].content.splitlines()
    assert lines[0] == "F0 short" and lines[1].startswith("F1 full")
    assert lines[-1].startswith("F3 full")
    # everyone is collapsed one level (oldest first) before anyone goes further down
    text = builder(len("F0\nF1\nF2 short\nF3 short")).build([s]).messages[0].content
    assert text == "F0\nF1\nF2 short\nF3 short"
    # the smallest forms of everything fit before any finding is dropped
    text = builder(len("F0\nF1\nF2\nF3")).build([s]).messages[0].content
    assert text == "F0\nF1\nF2\nF3"


def test_min_items_keeps_last_item_overflow_otherwise() -> None:
    items = tuple(Item.of("x" * 30, score=i) for i in range(3))
    s = sec_items("s", items, Strategy.SHRINK_LOWEST_SCORE_FIRST, mandatory=True, min_items=2)
    with pytest.raises(ContextOverflow):
        builder(60).build([s])
    built = builder(62 + 20).build([s])
    assert "[1 items omitted]" in built.messages[0].content


def test_optional_item_section_dropped_when_last_item_cannot_go() -> None:
    items = (Item.of("x" * 30),)
    built = builder(40).build(
        [
            sec_items("s", items, Strategy.SHRINK_OLDEST_FIRST),
            sec("m", "m" * 38, mandatory=True),
        ]
    )
    assert built.report.dropped == ("s",)


# --- determinism, report, adapters ---------------------------------------------------------


def make_sections() -> list[Section]:
    return [
        sec("rules", "R" * 120, role="system", mandatory=True, priority=100),
        sec("obj", "O" * 400, mandatory=True, strategy=Strategy.ELIDE_MIDDLE, priority=90),
        sec_items(
            "f",
            tuple(Item((f"finding {i} " * 8, f"f{i}"), key=str(i)) for i in range(10)),
            Strategy.SHRINK_OLDEST_FIRST,
            priority=60,
        ),
        sec_items(
            "x",
            tuple(Item.of(f"example {i} " * 6, score=i) for i in range(5)),
            Strategy.SHRINK_LOWEST_SCORE_FIRST,
            priority=20,
        ),
    ]


def test_deterministic() -> None:
    a = builder(500, 4).build(make_sections())
    b = builder(500, 4).build(make_sections())
    assert a == b
    assert json.dumps(a.report.to_event(), sort_keys=True) == json.dumps(
        b.report.to_event(), sort_keys=True
    )


def test_report_event_is_json_and_explains() -> None:
    built = builder(500, 4).build(make_sections())
    ev = built.report.to_event()
    json.dumps(ev)
    assert ev["type"] == "context.built" and ev["budget"] == 500
    assert ev["total_tokens"] <= 500
    by = {s["name"]: s for s in ev["sections"]}
    assert by["x"]["status"] in ("compacted", "dropped")
    assert by["x"]["original_tokens"] > by["x"]["tokens"]
    assert any(a["reason"] == "total_budget" for a in by["x"]["actions"])
    assert built.report.tokens_by_section()["rules"] == 120


def test_chat_message_adapters() -> None:
    built = builder(1000).build([sec("s", "sys", role="system"), sec("u", "hi")])
    assert built.as_chat_messages() == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    lc = built.as_langchain_messages()
    assert [type(m).__name__ for m in lc] == ["SystemMessage", "HumanMessage"]


def test_unicode_counts_conservatively() -> None:
    cjk = "売上高の推移を月別に集計する" * 20
    built = ContextBuilder(100).build(
        [Section("o", text=cjk, strategy=Strategy.ELIDE_MIDDLE, mandatory=True)]
    )
    assert built.report.total_tokens <= 100
    assert "elided" in built.messages[0].content


# --- property-style: the prompt never exceeds the budget --------------------------------------


def random_sections(rng: random.Random) -> list[Section]:
    out: list[Section] = []
    roles = ["system", "user", "user"]
    for i in range(rng.randint(1, 7)):
        strat = rng.choice(list(Strategy))
        kw: dict[str, object] = {
            "role": rng.choice(roles),
            "title": rng.choice([None, "T"]),
            "priority": rng.randint(0, 100),
            "mandatory": rng.random() < 0.3,
            "min_tokens": rng.choice([0, 0, 5, 20]),
            "max_tokens": rng.choice([None, 50, 200, 1000]),
            "strategy": strat,
        }
        if strat in (Strategy.SHRINK_OLDEST_FIRST, Strategy.SHRINK_LOWEST_SCORE_FIRST):
            items = tuple(
                Item(
                    tuple("é字x" * rng.randint(1, n) for n in (30, 8, 2)),
                    score=float(rng.randint(0, 5)),
                    key=str(j),
                )
                for j in range(rng.randint(1, 8))
            )
            kw["items"] = items
            kw["min_items"] = rng.choice([0, 1])
        else:
            kw["text"] = rng.choice(["a b c ", "字 ", "SELECT 1 "]) * rng.randint(1, 120)
        if kw["max_tokens"] is not None and kw["min_tokens"] > kw["max_tokens"]:  # type: ignore[operator]
            kw["min_tokens"] = 0
        out.append(Section(name=f"s{i}", **kw))  # type: ignore[arg-type]
    return out


@pytest.mark.parametrize("seed", range(300))
def test_property_prompt_never_exceeds_budget(seed: int) -> None:
    rng = random.Random(seed)
    budget = rng.choice([30, 80, 200, 600, 2000])
    overhead = rng.choice([0, 4])
    secs = random_sections(rng)
    b = ContextBuilder(budget, message_overhead=overhead)  # default char estimator
    try:
        built = b.build(secs)
    except ContextOverflow as exc:
        assert exc.budget == budget and "tokens" in str(exc)
        return
    counter = b.counter
    real = sum(counter.count(m.content) + overhead for m in built.messages)
    assert real <= budget
    assert real == built.report.total_tokens
    kept = [s.name for s in built.report.sections if s.status in ("kept", "compacted")]
    assert all(s.name in kept for s in secs if s.mandatory)
    names = [s.name for s in secs]
    assert [s.name for s in built.report.sections] == names
    assert built.report == ContextBuilder(budget, message_overhead=overhead).build(secs).report
