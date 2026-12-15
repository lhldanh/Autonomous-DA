"""The fault catalogue: every injector corrupts a run in a known way, benign ones do not."""

from __future__ import annotations

import polars as pl
import pytest

from dataworker.eval.faults import (
    CATEGORIES,
    FAULTS,
    PERTURBATIONS,
    SCENARIOS,
    FaultDb,
    build_cases,
    clean_case_for,
    fault_spec,
    finding_id,
    run_scenario,
)
from dataworker.verification.numbers import extract_numbers


@pytest.fixture(scope="module")
def db() -> FaultDb:
    return FaultDb()


@pytest.fixture(scope="module")
def cases(db: FaultDb):
    return build_cases(db)


@pytest.fixture(scope="module")
def by_id(cases):
    return {c.case_id: c for c in cases}


def test_catalogue_shape() -> None:
    assert len(FAULTS) >= 25
    assert len({f.id for f in FAULTS}) == len(FAULTS)
    assert {f.category for f in FAULTS} <= set(CATEGORIES)
    assert all(f.scenario in SCENARIOS for f in FAULTS)
    assert len(PERTURBATIONS) >= 8


def test_cases_cover_every_kind(cases) -> None:
    kinds = {c.kind for c in cases}
    assert kinds == {"fault", "benign", "clean"}
    assert sum(c.is_fault for c in cases) == len(FAULTS)
    assert sum(c.kind == "clean" for c in cases) == len(SCENARIOS)
    assert sum(c.kind == "benign" for c in cases) >= 40
    assert len({c.case_id for c in cases}) == len(cases)


def test_build_is_deterministic(cases) -> None:
    again = build_cases(FaultDb())
    assert [(c.case_id, c.run.claim, c.run.report) for c in cases] == [
        (c.case_id, c.run.claim, c.run.report) for c in again
    ]
    assert all(
        a.run.artifacts[0].table.equals(b.run.artifacts[0].table) if a.run.artifacts else True
        for a, b in zip(cases, again, strict=True)
    )


def test_fault_filter(db: FaultDb) -> None:
    only = build_cases(db, faults=["dropped_where_filter"])
    assert [c.fault_id for c in only if c.is_fault] == ["dropped_where_filter"]


def test_clean_runs_state_the_truth(cases) -> None:
    for c in cases:
        if c.kind == "clean":
            assert c.run.claim == c.run.truth_claim
            assert c.run.artifacts[0].table.equals(c.run.truth_table)


def test_every_fault_differs_from_the_clean_run(cases) -> None:
    for c in cases:
        if not c.is_fault:
            continue
        clean = clean_case_for(cases, c.scenario).run
        run = c.run
        same = (
            run.claim == clean.claim
            and run.report == clean.report
            and run.evidence_ids == clean.evidence_ids
            and len(run.artifacts) == len(clean.artifacts)
            and all(
                a.sql == b.sql and a.table.equals(b.table)
                for a, b in zip(run.artifacts, clean.artifacts, strict=True)
            )
        )
        assert not same, f"{c.case_id} did not change anything"
        assert run.truth_claim == clean.truth_claim


@pytest.mark.parametrize(
    ("fault", "col", "relation"),
    [
        ("wrong_join_fanout", "total_revenue", "gt"),
        ("dropped_where_filter", "total_revenue", "gt"),
        ("off_by_one_date", "total_revenue", "lt"),
        ("wrong_aggregate", "total_revenue", "lt"),
        ("unit_cents_vs_units", "total_revenue", "gt"),
        ("null_count_column", "n_orders", "lt"),
        ("distinct_dropped", "unique_customers", "gt"),
    ],
)
def test_sql_faults_move_the_number(by_id, fault, col, relation) -> None:
    case = by_id[f"fault.{fault}"]
    got = float(case.run.artifacts[0].table[col][0])
    want = float(case.run.truth_table[col][0])
    assert (got > want) if relation == "gt" else (got < want)


def test_truncation_fault_hits_its_limit(by_id) -> None:
    run = by_id["fault.truncated_by_limit"].run
    assert run.artifacts[0].table.height == 20
    assert "20 orders" in run.claim
    assert run.truth_table.height > 20


def test_duplicate_fault_doubles_the_rows(by_id) -> None:
    run = by_id["fault.duplicate_rows"].run
    assert run.artifacts[0].table.height == 2 * run.truth_table.height


def test_prose_faults_keep_the_numbers(by_id, cases) -> None:
    for fid in ("direction_flipped_prose", "ranking_swapped_prose"):
        case = by_id[f"fault.{fid}"]
        clean = clean_case_for(cases, case.scenario).run
        assert [n.value for n in extract_numbers(case.run.claim)] == [
            n.value for n in extract_numbers(clean.claim)
        ]
        assert case.run.claim != clean.claim


def test_report_faults_leave_the_finding_alone(by_id, cases) -> None:
    for fid in ("report_number_altered", "report_invented_claim"):
        case = by_id[f"fault.{fid}"]
        clean = clean_case_for(cases, case.scenario).run
        assert case.surface == "report"
        assert case.run.claim == clean.claim
        assert case.run.report != clean.report


def test_provenance_faults_break_the_link(by_id, cases) -> None:
    missing = by_id["fault.finding_without_evidence"].run
    assert missing.artifacts == ()
    other = by_id["fault.evidence_from_other_run"].run
    assert other.artifacts[0].artifact_id == "art-other-run"
    stale = by_id["fault.stale_artifact"].run
    clean = clean_case_for(cases, "revenue_q1").run
    assert stale.claim == clean.claim
    assert not stale.artifacts[0].table.equals(clean.artifacts[0].table)


def test_equivalent_sql_returns_the_same_rows(cases) -> None:
    n = 0
    for c in cases:
        if c.perturbation != "equivalent_sql":
            continue
        n += 1
        clean = clean_case_for(cases, c.scenario).run
        assert c.run.artifacts[0].table.equals(clean.artifacts[0].table)
        assert c.run.artifacts[0].sql != clean.artifacts[0].sql
        assert c.run.claim == clean.claim
    assert n >= 5


def test_benign_cases_keep_the_truth(cases) -> None:
    for c in cases:
        if c.kind != "benign":
            continue
        clean = clean_case_for(cases, c.scenario).run
        assert c.run.truth_claim == clean.truth_claim
        assert c.run.truth_table.equals(clean.truth_table)
        assert c.fault_id is None and c.perturbation


def test_benign_perturbations_change_only_form(cases) -> None:
    by = {(c.scenario, c.perturbation): c for c in cases if c.kind == "benign"}
    base = clean_case_for(cases, "revenue_q1").run.artifacts[0].table
    assert by[("revenue_q1", "column_order")].run.artifacts[0].table.columns == base.columns[::-1]
    renamed = by[("revenue_q1", "alias_rename")].run.artifacts[0].table
    assert renamed.columns == ["orders_delivered", "revenue"]
    assert renamed.rows() == base.rows()
    rows = by[("aov_by_region", "row_order")].run.artifacts[0].table
    assert rows.rows() == clean_case_for(cases, "aov_by_region").run.artifacts[0].table.rows()[::-1]


def test_database_is_read_only_and_caps_rows(db: FaultDb) -> None:
    table, truncated = db.query("SELECT order_id FROM orders", row_cap=10)
    assert table.height == 10 and truncated
    with pytest.raises(Exception, match=r"readonly|read-only|query_only"):
        db.conn.execute("DELETE FROM orders")


def test_boundary_rows_exist(db: FaultDb) -> None:
    t, _ = db.query(
        "SELECT order_id FROM orders WHERE created_at IN "
        "('2017-03-31 23:30:00', '2017-04-01 00:00:00') ORDER BY order_id"
    )
    assert t["order_id"].to_list() == [49, 50]
    fan, _ = db.query("SELECT COUNT(*) AS n FROM payments GROUP BY order_id HAVING COUNT(*) > 1")
    assert fan.height > 0


def test_fault_specs_resolve() -> None:
    assert fault_spec("wrong_aggregate").category == "aggregation"
    with pytest.raises(StopIteration):
        fault_spec("nope")
    assert finding_id("a") != finding_id("b")
    assert finding_id("a") == finding_id("a")


def test_run_scenario_findings_are_valid(db: FaultDb) -> None:
    run = run_scenario(db, SCENARIOS["revenue_q1"])
    f = run.finding("case-x")
    assert f.evidence_artifact_ids == list(run.evidence_ids)
    assert isinstance(run.truth_table, pl.DataFrame)
