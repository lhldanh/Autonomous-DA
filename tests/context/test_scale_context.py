"""Scale lines in the schema section of the context (ADA-165)."""

from __future__ import annotations

from dataworker.connectors import ColumnScale, TableScale
from dataworker.context import ContextBuilder, standard_sections
from dataworker.context.adapters import (
    humanize_bytes,
    humanize_count,
    scale_note,
    schema_items,
    text2sql_inputs,
)
from dataworker.context.sections import Section, Strategy
from dataworker.text2sql.linking import SchemaSlice, SliceColumn, SliceTable

BIG = TableScale(
    table="trips",
    row_count=1_250_000_000,
    file_count=480,
    size_bytes=310 * 1024**3,
    partition_columns=["year"],
    columns=[
        ColumnScale(
            name="pickup", data_type="timestamp[us]", min="2020-01-01", max="2024-12-31",
            has_stats=True,
        ),
        ColumnScale(name="fare", data_type="double", min=0.0, max=900.5, has_stats=True),
        ColumnScale(name="note", data_type="string", min="a", max="z", has_stats=True),
        ColumnScale(name="nostats", data_type="int64"),
    ],
)  # fmt: skip
SMALL = TableScale(table="zones", row_count=265, file_count=1, size_bytes=4096)


def _slice() -> SchemaSlice:
    cols = [SliceColumn(name="pickup", type="timestamp"), SliceColumn(name="fare", type="double")]
    return SchemaSlice(
        tables=[
            SliceTable(name="trips", score=2.0, columns=cols),
            SliceTable(name="zones", score=1.0, columns=cols[:1]),
        ]
    )


def test_humanize() -> None:
    assert humanize_count(265) == "265"
    assert humanize_count(1_250_000_000) == "1.2B"
    assert humanize_count(12_000) == "12K"
    assert humanize_bytes(4096) == "4 KB"
    assert humanize_bytes(310 * 1024**3) == "310 GB"


def test_note_has_rows_size_partitions_and_useful_ranges_only() -> None:
    note = scale_note(BIG)
    assert note.startswith("-- scale: 1.2B rows; 480 files, 310 GB; partitioned by year")
    assert "pickup 2020-01-01..2024-12-31" in note and "fare 0.0..900.5" in note
    assert "note a..z" not in note and "nostats" not in note  # text / no-stats columns skipped
    assert "large" in note  # a warning only for big tables
    assert "large" not in scale_note(SMALL)
    assert scale_note(BIG, ranges=False).count("..") == 0


def test_unknown_row_count_and_extrapolated_counts_are_marked() -> None:
    csv = TableScale(table="t", file_count=2, size_bytes=10)
    assert "rows" not in scale_note(csv)
    est = TableScale(table="t", row_count=5000, file_count=9, size_bytes=1, exact=False)
    assert "~5K rows" in scale_note(est)


def test_schema_items_carry_the_note_in_every_variant_but_keep_order_of_shrinking() -> None:
    items = {i.key: i for i in schema_items(_slice(), {"trips": BIG, "zones": SMALL})}
    trips = items["trips"].variants
    assert "-- scale:" in trips[0] and "CREATE TABLE trips" in trips[0]
    assert all("rows" in v for v in trips)  # the size survives down to the names-only form
    assert trips[-1].startswith("trips(") and trips[-1].endswith("~1.2B rows")
    plain = {i.key: i for i in schema_items(_slice())}
    assert "scale" not in "".join(plain["trips"].variants)


def test_scale_reaches_the_built_prompt_and_survives_a_tight_budget() -> None:
    inputs = text2sql_inputs("trips by year", _slice(), scales={"trips": BIG, "zones": SMALL})
    roomy = ContextBuilder(50_000).build(standard_sections(inputs))
    user = roomy.as_chat_messages()[-1]["content"]
    assert "1.2B rows" in user and "265 rows" in user


def test_scale_survives_the_smaller_variants_when_the_schema_shrinks() -> None:
    items = tuple(schema_items(_slice(), {"trips": BIG, "zones": SMALL}))
    section = Section(
        name="schema", items=items, strategy=Strategy.SHRINK_LOWEST_SCORE_FIRST, min_items=2
    )
    roomy = ContextBuilder(5_000).build([section])
    tight = ContextBuilder(roomy.report.total_tokens - 30).build([section])
    assert tight.report.compacted == ("schema",)
    text = tight.as_chat_messages()[-1]["content"]
    assert "-- trips" not in text and "pickup 2020" not in text  # shrunk to a smaller variant ...
    assert "1.2B rows" in text and "265 rows" in text  # ... which still states the size
