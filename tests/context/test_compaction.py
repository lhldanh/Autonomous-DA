from __future__ import annotations

import math
from decimal import Decimal

import pytest

from dataworker.context import (
    HistoryTurn,
    LedgerEntry,
    Observation,
    compact_table,
    compact_text,
    compact_tool_result,
    elide_middle,
    find_artifact_ids,
    history_to_ledger,
    number_guard,
    summarize_observation,
    turn_to_entry,
)

ART = "art-0123456789abcdef0123"
ART2 = "art-fedcba9876543210fedc"


def test_table_shape_head_and_stats() -> None:
    cols = ["state", "orders", "avg_score"]
    rows = [("SP", 10, 4.5), ("RJ", None, 3.25), ("MG", 7, float("nan")), ("BA", 3, 5.0)]
    obs = compact_table(cols, rows, sql="SELECT 1", artifact_ids=[ART], head_rows=2)
    assert obs.row_count == 4 and obs.columns == tuple(cols)
    assert len(obs.head_rows) == 2
    by = {s.name: s for s in obs.stats}
    assert (by["orders"].nulls, by["orders"].min, by["orders"].max) == (1, "3", "10")
    assert (by["avg_score"].nulls, by["avg_score"].min, by["avg_score"].max) == (1, "3.25", "5")
    assert by["state"].distinct == 4 and by["state"].min is None
    text = obs.render()
    assert ART in text and "rows=4" in text and "sql: SELECT 1" in text and "NULL" in text


def test_mixed_and_special_columns() -> None:
    obs = compact_table(
        ["a", "b", "c"],
        [(1, "x", True), (Decimal("2.50"), 3, False), (float("inf"), None, True)],
    )
    by = {s.name: s for s in obs.stats}
    assert by["a"].min == "1" and by["a"].max == "2.50"  # inf is ignored, not a bound
    assert by["b"].distinct == 2  # mixed str/int: not numeric
    assert by["c"].distinct == 2  # bool is not a number
    assert compact_table(["a"], []).stats[0].distinct == 0


def test_total_rows_marks_partial_stats() -> None:
    obs = compact_table(["n"], [(1,), (2,)], total_rows=1_000_000, artifact_ids=[ART])
    assert obs.row_count == 1_000_000
    assert "stats over the first 2 of 1000000 rows" in obs.render()


def test_large_result_is_bounded_and_fast() -> None:
    rows = [(i, f"name-{i}", i * 0.5) for i in range(200_000)]
    obs = compact_table(["id", "name", "v"], rows, artifact_ids=[ART])
    assert len(obs.render()) < 1500
    assert obs.row_count == 200_000
    assert obs.stats[0].max == "199999"


def test_wide_table_caps_stats_and_long_cells() -> None:
    cols = [f"c{i}" for i in range(40)]
    obs = compact_table(cols, [tuple("é" * 500 for _ in cols)])
    assert len(obs.stats) == 12
    assert max(len(c) for c in obs.head_rows[0]) <= 60


def test_unicode_cells_and_text() -> None:
    obs = compact_table(["市"], [("東京",), ("大阪",)], artifact_ids=[ART])
    assert "東京" in obs.render() and obs.stats[0].distinct == 2
    out = compact_text("é" * 5000, max_chars=100)
    assert out.text is not None and len(out.text) <= 100 and "elided" in out.text


@pytest.mark.parametrize(
    ("text", "limit"), [("short", 100), ("x" * 1000, 100), ("x" * 100, 100), ("日" * 99, 98)]
)
def test_elide_middle_bounds(text: str, limit: int) -> None:
    out = elide_middle(text, limit)
    assert len(out) <= limit
    assert (out == text) == (len(text) <= limit)


def test_elide_tiny_limits() -> None:
    assert elide_middle("abcdef", 0) == ""
    assert len(elide_middle("abcdef", 3)) <= 3


def test_every_variant_keeps_every_artifact_id() -> None:
    obs = compact_table(["a"], [(1,)] * 50, sql="SELECT " + "x" * 900, artifact_ids=[ART, ART2])
    variants = obs.variants()
    assert len(variants) >= 3
    for v in variants:
        assert ART in v and ART2 in v
    assert [len(v) for v in variants] == sorted((len(v) for v in variants), reverse=True)
    item = obs.as_item(score=2.0)
    assert item.variants == variants and item.score == 2.0


def test_text_keeps_ids_that_fall_in_the_elided_middle() -> None:
    text = "start " + "z" * 2000 + f" see {ART} " + "z" * 2000 + " end"
    obs = compact_text(text, tool="notes", max_chars=200)
    assert obs.text is not None and ART not in obs.text
    assert ART in obs.artifact_ids
    assert all(ART in v for v in obs.variants())


def test_find_artifact_ids() -> None:
    assert find_artifact_ids(f"{ART} x {ART2} {ART} art-short") == (ART, ART2)


@pytest.mark.parametrize(
    "raw",
    [
        {"columns": ["a", "b"], "rows": [[1, 2], [3, 4]], "artifact_ids": [ART], "row_count": 9},
        {"columns": [{"name": "a"}], "rows": [[1]], "sql": "SELECT 1"},
        {"note": "no table", "artifact_ids": [ART]},
        "plain text " * 200,
        f"error: boom {ART}",
    ],
)
def test_compact_is_idempotent(raw: object) -> None:
    once = compact_tool_result(raw, tool="t")  # type: ignore[arg-type]
    assert compact_tool_result(once) is once
    # rendered text fed back in is stable too (no further loss, no growth)
    again = compact_tool_result(once.render(), tool="t")
    assert again.render() == once.render()
    assert set(again.artifact_ids) == set(once.artifact_ids)


def test_mapping_result_variants() -> None:
    obs = compact_tool_result(
        {"columns": ["a"], "rows": [[1]], "artifact_ids": [ART], "row_count": 5},
        artifact_ids=[ART2],
    )
    assert obs.artifact_ids == (ART2, ART) and obs.row_count == 5
    assert compact_tool_result({"x": 1}, tool="t").kind == "text"


# --- number guard and summarizer --------------------------------------------------------------


@pytest.mark.parametrize(
    ("summary", "source", "ok"),
    [
        ("revenue was 1,234.50", "total=1234.5", True),
        ("revenue was 1234", "total=1,234", True),
        ("revenue was 1235", "total=1234", False),
        ("no numbers at all", "total=1234", True),
        ("0.50 share", "share 0.5", True),
        ("-3 change", "delta=-3", True),
        ("-3 change", "delta=3", False),
        ("rounded to 1.2k", "1234", False),
        ("about 007", "7", True),
        ("2024-01-05", "date 2024-01-05", True),
        ("売上 12", "売上 12 円", True),
        ("売上 13", "売上 12 円", False),
    ],
)
def test_number_guard_table(summary: str, source: str, ok: bool) -> None:
    assert number_guard(summary, source).ok is ok


def test_number_guard_reports_unknown() -> None:
    g = number_guard("1 and 99 and 100", "1 and 100")
    assert not g.ok and g.unknown_numbers == ("99",)


class FakeSummarizer:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, int]] = []

    def summarize(self, text: str, *, max_chars: int) -> str:
        self.calls.append((text, max_chars))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def table_obs() -> Observation:
    return compact_table(["n"], [(10,), (20,)], artifact_ids=[ART])


def test_summarizer_off_by_default_and_none_is_noop() -> None:
    obs = table_obs()
    assert obs.summary is None
    assert summarize_observation(obs, None) is obs


def test_summary_accepted_when_numbers_come_from_source() -> None:
    fake = FakeSummarizer("Two rows, n between 10 and 20.")
    out = summarize_observation(table_obs(), fake)
    assert out.summary and out.summary_rejected is None
    assert "summary: Two rows" in out.render() and ART in out.render()
    assert fake.calls[0][0] == table_obs().render()
    assert summarize_observation(out, fake) is out  # idempotent: no second call
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("Average is 15 over 2 rows", "numbers not in source: 15"),
        ("", "empty summary"),
        (RuntimeError("boom"), "summarizer failed: RuntimeError"),
    ],
)
def test_summary_rejected(reply: str | Exception, reason: str) -> None:
    obs = table_obs()
    out = summarize_observation(obs, FakeSummarizer(reply))
    assert out.summary is None and out.summary_rejected == reason
    assert out.variants() == obs.variants()  # deterministic content untouched


# --- history -> ledger -----------------------------------------------------------------------


def test_history_to_ledger_keeps_ids_and_is_idempotent() -> None:
    history = [
        HistoryTurn("assistant", "Looking at late orders.\nNext, group by state.", step=1),
        HistoryTurn("tool", f"rows=27 artifact {ART}", tool="sql", artifact_ids=(ART2,), step=2),
        HistoryTurn("tool", compact_table(["a"], [(1,)], artifact_ids=[ART]).render(), step=3),
    ]
    entries = history_to_ledger(history)
    assert [e.step for e in entries] == [1, 2, 3]
    assert set(entries[1].evidence_ids) == {ART, ART2}
    assert entries[2].evidence_ids == (ART,)
    assert history_to_ledger(entries) == entries
    assert history_to_ledger([*entries, *entries]) == entries
    mixed = history_to_ledger([entries[0], history[1]])
    assert mixed[0] is entries[0]


def test_turn_to_entry_clips_claim_and_handles_empty() -> None:
    e = turn_to_entry(HistoryTurn("assistant", "word " * 500), max_claim=80)
    assert len(e.claim) <= 80
    assert turn_to_entry(HistoryTurn("assistant", "  ")).claim == "(empty turn)"
    e = turn_to_entry(HistoryTurn("assistant", "y" * 100 + f" found {ART}"), max_claim=50)
    assert ART not in e.claim and e.evidence_ids == (ART,)  # claim clipped, id still kept


def test_ledger_entry_variants_never_drop_evidence() -> None:
    e = LedgerEntry(
        claim="Late deliveries rose sharply in 2018 " * 8,
        evidence_ids=(ART, ART2),
        caveat="only delivered orders",
        confidence="medium",
        id="f-1",
    )
    vs = e.variants()
    assert len(vs) == 3 and "caveat: only delivered orders" in vs[0]
    assert all(ART in v and ART2 in v for v in vs)
    assert LedgerEntry("short", (ART,)).variants() == ("- short [evidence: " + ART + "]",)


def test_ledger_entry_from_finding() -> None:
    from dataworker.investigator.ledger import Finding

    f = Finding(
        id="f-9",
        run_id="r",
        claim="c",
        evidence_artifact_ids=[ART],
        caveat="cv",
        confidence="high",
        agent="a",
        phase="execute",
    )
    e = LedgerEntry.from_finding(f)
    assert e.evidence_ids == (ART,) and e.id == "f-9" and e.confidence == "high"
    assert math.isfinite(len(e.render()))
