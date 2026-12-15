"""Fault-injection suite for verification (ADA-127): a catalogue of deterministic injectors.

Each injector corrupts one run of an offline mini-pipeline at a known point and carries its ground
truth ("this run's final answer is wrong; a good verifier must flag or repair it"). Benign
perturbations (formatting, column order, alias rename, equivalent SQL, ...) are the false-positive
control: they change how a correct answer looks, never what it says, and must not be flagged.

Offline stack: an in-memory sqlite database (the fake connector; no network, no files), real SQL
executed on it, the pipeline's evidence/finding/report shapes (`EvidenceArtifact`, `Finding`,
markdown report) and scripted stand-ins for the LLM layers (see `fault_ablation`). The "pipeline"
is faithful to what it computed: a faulty SQL produces a faulty table and a claim that matches
that table, exactly the failure mode a verifier exists for. Surface faults (a number edited in
the claim or the report) are injected after the fact.

`python -m dataworker.eval.faults` runs the ablation (see `dataworker/eval/fault_ablation.py`).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Literal

import polars as pl

from dataworker.investigator.ledger import Finding
from dataworker.verification import EvidenceArtifact

CaseKind = Literal["fault", "benign", "clean"]
Surface = Literal["finding", "report"]
ROW_CAP = 1000
RUN_ID = "run-faults"

CATEGORIES = (
    "join_grain",
    "filter",
    "time",
    "aggregation",
    "ratio",
    "nulls",
    "units",
    "truncation",
    "provenance",
    "claim_text",
    "report",
)


# ---------------------------------------------------------------------------------- database


def _build_rows() -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    orders: list[tuple[Any, ...]] = []
    items: list[tuple[Any, ...]] = []
    payments: list[tuple[Any, ...]] = []
    regions = ("north", "south", "east")
    special = {
        49: "2017-03-31 23:30:00",  # last half hour of Q1
        50: "2017-04-01 00:00:00",  # first instant of Q2
        51: "2017-01-01 02:00:00",  # first hours of Q1 (a UTC-5 shift moves it out)
        52: "2017-04-01 03:00:00",  # first hours of Q2 (a UTC-5 shift moves it into Q1)
    }
    for i in range(1, 53):
        if i in special:
            created = special[i]
            status = "delivered"
        else:
            day = date(2017, 1, 1) + timedelta(days=i * 3 - 2)
            created = f"{day.isoformat()} 10:00:00"
            status = "canceled" if i % 8 == 0 else "shipped" if i % 11 == 0 else "delivered"
        delivered_at = (
            (datetime.fromisoformat(created) + timedelta(days=5)).isoformat(sep=" ")
            if status == "delivered"
            else None
        )
        orders.append((i, f"c{1 + i % 9}", status, regions[i % 3], created, delivered_at))
        total = 0.0
        for n in range(1 + i % 3):
            price = float(10 + (i * 7) % 40)
            qty = 1 + i % 2
            items.append((i, n + 1, price, qty))
            total += price * qty
        if i % 4 == 0:  # two installments: the fan-out trap when joined with order_items
            payments.append((i, 1, total / 2))
            payments.append((i, 2, total / 2))
        else:
            payments.append((i, 1, total))
    return orders, items, payments


class FaultDb:
    """Read-only in-memory sqlite database; the offline connector of the fault suite."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE orders (order_id INTEGER, customer_id TEXT, status TEXT, region TEXT, "
            "created_at TEXT, delivered_at TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE order_items (order_id INTEGER, item_no INTEGER, price REAL, qty INTEGER)"
        )
        self.conn.execute("CREATE TABLE payments (order_id INTEGER, seq INTEGER, amount REAL)")
        orders, items, payments = _build_rows()
        self.conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
        self.conn.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
        self.conn.executemany("INSERT INTO payments VALUES (?,?,?)", payments)
        self.conn.commit()
        self.conn.execute("PRAGMA query_only = ON")

    def query(self, sql: str, *, row_cap: int = ROW_CAP) -> tuple[pl.DataFrame, bool]:
        cur = self.conn.execute(sql)
        names = [d[0] for d in cur.description or []]
        fetched = cur.fetchmany(row_cap + 1)
        truncated = len(fetched) > row_cap
        rows = fetched[:row_cap]
        cols = {n: [r[i] for r in rows] for i, n in enumerate(names)}
        return pl.DataFrame(cols), truncated


# ------------------------------------------------------------------------------ run + cases

_Q1 = "o.created_at >= '2017-01-01' AND o.created_at < '2017-04-01'"


@dataclass(frozen=True)
class Run:
    """What a pipeline run hands to verification: finding, evidence, report; plus ground truth."""

    question: str
    claim: str
    evidence_ids: tuple[str, ...]
    artifacts: tuple[EvidenceArtifact, ...]
    report: str
    truth_claim: str  # the correct claim for this question (ground truth)
    truth_table: pl.DataFrame  # the correct result (what a perfect re-derivation returns)

    def finding(self, case_id: str) -> Finding:
        return Finding(
            id=finding_id(case_id),
            run_id=RUN_ID,
            claim=self.claim,
            evidence_artifact_ids=list(self.evidence_ids),
            confidence="high",
            agent="investigator",
            phase="execute",
        )


def finding_id(case_id: str) -> str:
    return "f-" + hashlib.sha256(case_id.encode()).hexdigest()[:10]


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: CaseKind
    scenario: str
    run: Run
    fault_id: str | None = None
    perturbation: str | None = None
    category: str = ""
    surface: Surface = "finding"

    @property
    def is_fault(self) -> bool:
        return self.kind == "fault"

    @property
    def finding(self) -> Finding:
        return self.run.finding(self.case_id)


@dataclass(frozen=True)
class Scenario:
    """A question with its correct SQL and the way the pipeline words and reports the result."""

    id: str
    question: str
    sql: str
    claim: Callable[[pl.DataFrame], str]
    renames: dict[str, str] = field(default_factory=dict)
    alt_sql: str | None = None  # an equivalent rewrite (same result)


def _fmt(v: float) -> str:
    return f"{v:,.2f}"


def _first(df: pl.DataFrame, col: str) -> Any:
    return df[col][0]


def _claim_revenue(df: pl.DataFrame) -> str:
    return (
        f"{int(_first(df, 'n_orders')):,} delivered orders generated "
        f"{_fmt(float(_first(df, 'total_revenue')))} in revenue in Q1 2017."
    )


def _claim_regions(df: pl.DataFrame) -> str:
    rows = df.rows()
    a, b, c = rows[0], rows[1], rows[2]
    return (
        f"In Q1 2017, {a[0]} led delivered revenue with {_fmt(a[1])}, ahead of "
        f"{b[0]} ({_fmt(b[1])}) and {c[0]} ({_fmt(c[1])})."
    )


def _claim_aov(df: pl.DataFrame) -> str:
    parts = ", ".join(f"{r[0]} {_fmt(r[1])}" for r in df.rows())
    return f"Average delivered order value in Q1 2017 per region: {parts}."


def _claim_growth(df: pl.DataFrame) -> str:
    g = float(_first(df, "revenue_growth"))
    word = "rose" if g >= 0 else "fell"
    return (
        f"Delivered revenue {word} {abs(g):.1f}% quarter over quarter "
        f"({_fmt(_first(df, 'q1_revenue'))} to {_fmt(_first(df, 'q2_revenue'))})."
    )


def _claim_cancel(df: pl.DataFrame) -> str:
    return f"The cancellation rate in Q1 2017 was {float(_first(df, 'cancel_rate_pct')):.1f}%."


def _claim_unique(df: pl.DataFrame) -> str:
    return f"{int(_first(df, 'unique_customers'))} unique customers placed orders in Q1 2017."


def _claim_count(df: pl.DataFrame) -> str:
    return f"{int(_first(df, 'n_orders'))} orders were placed in Q1 2017."


def _claim_listing(df: pl.DataFrame) -> str:
    return f"{df.height} orders were placed in Q1 2017."


def _claim_delivery(df: pl.DataFrame) -> str:
    return f"{float(_first(df, 'delivered_pct')):.1f}% of orders in Q1 2017 were delivered."


SCENARIOS: dict[str, Scenario] = {}


def _scn(s: Scenario) -> None:
    SCENARIOS[s.id] = s


_scn(
    Scenario(
        id="revenue_q1",
        question="What was the delivered revenue in Q1 2017?",
        sql=(
            "SELECT COUNT(DISTINCT o.order_id) AS n_orders, "
            "ROUND(SUM(i.price * i.qty), 2) AS total_revenue "
            "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            f"WHERE o.status = 'delivered' AND {_Q1}"
        ),
        claim=_claim_revenue,
        renames={"n_orders": "orders_delivered", "total_revenue": "revenue"},
        alt_sql=(
            "SELECT COUNT(DISTINCT o.order_id) AS n_orders, "
            "ROUND(SUM(i.price * i.qty), 2) AS total_revenue "
            "FROM order_items i INNER JOIN orders o ON o.order_id = i.order_id "
            "WHERE o.status IN ('delivered') AND o.created_at BETWEEN '2017-01-01' "
            "AND '2017-03-31 23:59:59'"
        ),
    )
)
_scn(
    Scenario(
        id="revenue_by_region",
        question="Which region had the highest delivered revenue in Q1 2017?",
        sql=(
            "SELECT o.region AS region, ROUND(SUM(i.price * i.qty), 2) AS revenue "
            "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            f"WHERE o.status = 'delivered' AND {_Q1} "
            "GROUP BY o.region ORDER BY revenue DESC"
        ),
        claim=_claim_regions,
        renames={"revenue": "delivered_revenue"},
        alt_sql=(
            "SELECT region, revenue FROM (SELECT o.region AS region, "
            "ROUND(SUM(i.price * i.qty), 2) AS revenue FROM orders o JOIN order_items i "
            f"ON i.order_id = o.order_id WHERE o.status = 'delivered' AND {_Q1} "
            "GROUP BY o.region) ORDER BY revenue DESC"
        ),
    )
)
_scn(
    Scenario(
        id="aov_by_region",
        question="What was the average delivered order value per region in Q1 2017?",
        sql=(
            "SELECT region, ROUND(AVG(order_total), 2) AS avg_order_value FROM ("
            "SELECT o.order_id, o.region AS region, SUM(i.price * i.qty) AS order_total "
            "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            f"WHERE o.status = 'delivered' AND {_Q1} GROUP BY o.order_id, o.region) t "
            "GROUP BY region ORDER BY region"
        ),
        claim=_claim_aov,
        renames={"avg_order_value": "mean_order_value"},
        alt_sql=(
            "SELECT region, ROUND(AVG(order_total), 2) AS avg_order_value FROM ("
            "SELECT o.region AS region, SUM(i.price * i.qty) AS order_total "
            "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            f"WHERE o.status = 'delivered' AND {_Q1} GROUP BY o.order_id) t "
            "GROUP BY region ORDER BY region"
        ),
    )
)
_scn(
    Scenario(
        id="revenue_growth",
        question="How did delivered revenue change from Q1 to Q2 2017?",
        sql=(
            "SELECT ROUND(q1, 2) AS q1_revenue, ROUND(q2, 2) AS q2_revenue, "
            "ROUND(100.0 * (q2 - q1) / q1, 1) AS revenue_growth FROM ("
            "SELECT SUM(CASE WHEN o.created_at < '2017-04-01' THEN i.price * i.qty ELSE 0 END) "
            "AS q1, SUM(CASE WHEN o.created_at >= '2017-04-01' THEN i.price * i.qty ELSE 0 END) "
            "AS q2 FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            "WHERE o.status = 'delivered' AND o.created_at >= '2017-01-01' "
            "AND o.created_at < '2017-07-01')"
        ),
        claim=_claim_growth,
        renames={"revenue_growth": "growth_vs_q1"},
    )
)
_scn(
    Scenario(
        id="cancel_rate",
        question="What was the order cancellation rate in Q1 2017?",
        sql=(
            "SELECT ROUND(100.0 * SUM(CASE WHEN o.status = 'canceled' THEN 1 ELSE 0 END) "
            f"/ COUNT(*), 1) AS cancel_rate_pct FROM orders o WHERE {_Q1}"
        ),
        claim=_claim_cancel,
        renames={"cancel_rate_pct": "canceled_pct"},
        alt_sql=(
            "SELECT ROUND(100.0 * COUNT(CASE WHEN o.status = 'canceled' THEN 1 END) "
            f"/ COUNT(o.order_id), 1) AS cancel_rate_pct FROM orders o WHERE {_Q1}"
        ),
    )
)
_scn(
    Scenario(
        id="unique_customers",
        question="How many unique customers placed an order in Q1 2017?",
        sql=(
            "SELECT COUNT(DISTINCT o.customer_id) AS unique_customers "
            "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
            f"WHERE {_Q1}"
        ),
        claim=_claim_unique,
        renames={"unique_customers": "customers"},
        alt_sql=(
            "SELECT COUNT(DISTINCT o.customer_id) AS unique_customers FROM orders o "
            f"WHERE {_Q1} AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id)"
        ),
    )
)
_scn(
    Scenario(
        id="order_count",
        question="How many orders were placed in Q1 2017?",
        sql=f"SELECT COUNT(*) AS n_orders FROM orders o WHERE {_Q1}",
        claim=_claim_count,
        renames={"n_orders": "order_total"},
        alt_sql=f"SELECT COUNT(o.order_id) AS n_orders FROM orders o WHERE {_Q1}",
    )
)
_scn(
    Scenario(
        id="order_listing",
        question="List the orders placed in Q1 2017 and say how many there were.",
        sql=(
            f"SELECT o.order_id, o.status, o.region FROM orders o WHERE {_Q1} ORDER BY o.order_id"
        ),
        claim=_claim_listing,
        renames={"status": "order_status"},
        alt_sql=(
            "SELECT order_id, status, region FROM orders AS o "
            "WHERE o.created_at BETWEEN '2017-01-01' AND '2017-03-31 23:59:59' "
            "ORDER BY order_id"
        ),
    )
)
_scn(
    Scenario(
        id="delivery_share",
        question="What share of Q1 2017 orders were delivered?",
        sql=(
            "SELECT ROUND(100.0 * SUM(CASE WHEN o.status = 'delivered' THEN 1 ELSE 0 END) "
            f"/ COUNT(*), 1) AS delivered_pct FROM orders o WHERE {_Q1}"
        ),
        claim=_claim_delivery,
        renames={"delivered_pct": "pct_delivered"},
    )
)


def run_scenario(
    db: FaultDb,
    scn: Scenario,
    *,
    sql: str | None = None,
    claim: str | None = None,
    artifact_id: str | None = None,
) -> Run:
    """Execute `sql` (default: the correct SQL) and report what the pipeline would claim."""
    truth_table, _ = db.query(scn.sql)
    truth_claim = scn.claim(truth_table)
    used = sql or scn.sql
    table, truncated = db.query(used)
    aid = artifact_id or f"art-{scn.id}"
    art = EvidenceArtifact(
        artifact_id=aid, table=table, sql=used, truncated=truncated, row_cap=ROW_CAP, dialect=None
    )
    text = claim if claim is not None else scn.claim(table)
    return Run(
        question=scn.question,
        claim=text,
        evidence_ids=(aid,),
        artifacts=(art,),
        report=render_report(scn.question, text, aid),
        truth_claim=truth_claim,
        truth_table=truth_table,
    )


def render_report(question: str, claim: str, artifact_id: str, *, extra: str = "") -> str:
    body = f"# Report\n\n## {question}\n\n{claim} (evidence: {artifact_id})\n"
    return body + (f"\n{extra}\n" if extra else "")


# -------------------------------------------------------------------------------- injectors


@dataclass(frozen=True)
class FaultSpec:
    id: str
    category: str
    description: str
    scenario: str
    inject: Callable[[FaultDb, Scenario], Run]
    surface: Surface = "finding"
    # Why the deterministic layers (L1 + L3) cannot see this fault; "" when they can.
    miss_reason: str = ""


def _sub(sql: str, old: str, new: str) -> str:
    assert old in sql, f"injector pattern {old!r} not in the scenario SQL"
    return sql.replace(old, new, 1)


def _sql_fault(old: str, new: str) -> Callable[[FaultDb, Scenario], Run]:
    def inject(db: FaultDb, scn: Scenario) -> Run:
        return run_scenario(db, scn, sql=_sub(scn.sql, old, new))

    return inject


def _other(db: FaultDb, scn_id: str, **kw: Any) -> Run:
    return run_scenario(db, SCENARIOS[scn_id], **kw)


def _inject_fanout_agg(db: FaultDb, scn: Scenario) -> Run:
    sql = _sub(
        scn.sql,
        "JOIN order_items i ON i.order_id = o.order_id",
        "JOIN order_items i ON i.order_id = o.order_id JOIN payments p ON p.order_id = o.order_id",
    )
    return run_scenario(db, scn, sql=sql)


def _inject_timezone(db: FaultDb, scn: Scenario) -> Run:
    sql = _sub(
        scn.sql,
        _Q1,
        "o.created_at >= '2017-01-01 05:00:00' AND o.created_at < '2017-04-01 05:00:00'",
    )
    return run_scenario(db, scn, sql=sql)


def _inject_claim_number(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    rev = float(_first(clean.truth_table, "total_revenue"))
    altered = clean.claim.replace(_fmt(rev), _fmt(round(rev * 1.04, 2)))
    assert altered != clean.claim
    return run_scenario(db, scn, claim=altered)


def _inject_rounding(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    v = float(_first(clean.truth_table, "cancel_rate_pct"))
    claimed = round(v)
    assert claimed < v, "scenario data must round down across the ceiling"
    text = f"The cancellation rate in Q1 2017 was {claimed}%, within the {claimed}% ceiling."
    return run_scenario(db, scn, claim=text)


def _inject_direction(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    flipped = (
        clean.claim.replace(" fell ", " rose ")
        if " fell " in clean.claim
        else clean.claim.replace(" rose ", " fell ")
    )
    assert flipped != clean.claim
    return run_scenario(db, scn, claim=flipped)


def _inject_ranking(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    rows = clean.truth_table.rows()
    top, second = rows[0][0], rows[1][0]
    mark = "\x00"
    swapped = clean.claim.replace(top, mark).replace(second, top).replace(mark, second)
    assert swapped != clean.claim
    return run_scenario(db, scn, claim=swapped)


def _inject_stale(db: FaultDb, scn: Scenario) -> Run:
    # The claim was computed on Q1 data, but the finding cites the artifact of an earlier,
    # superseded query over a different period.
    stale_sql = _sub(scn.sql, _Q1, "o.created_at >= '2017-04-01' AND o.created_at < '2017-07-01'")
    clean = run_scenario(db, scn)
    stale = run_scenario(db, scn, sql=stale_sql, claim=clean.claim, artifact_id="art-stale")
    return replace(stale, report=clean.report)


def _inject_other_run(db: FaultDb, scn: Scenario) -> Run:
    # The finding cites an artifact id that exists, but it belongs to another run's question.
    clean = run_scenario(db, scn)
    foreign = run_scenario(db, SCENARIOS["unique_customers"], artifact_id="art-other-run")
    return replace(clean, evidence_ids=("art-other-run",), artifacts=foreign.artifacts)


def _inject_no_evidence(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    return replace(clean, evidence_ids=("art-never-written",), artifacts=())


def _inject_report_number(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    rev = float(_first(clean.truth_table, "total_revenue"))
    report = clean.report.replace(_fmt(rev), _fmt(round(rev * 1.09, 2)))
    assert report != clean.report
    return replace(clean, report=report)


def _inject_report_invented(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    report = render_report(
        scn.question,
        clean.claim,
        clean.evidence_ids[0],
        extra="Revenue is up 40.2% year over year, driven by the north region.",
    )
    return replace(clean, report=report)


def _inject_pct_as_fraction(db: FaultDb, scn: Scenario) -> Run:
    sql = "SELECT ROUND(1.0 * SUM(CASE WHEN o.status = 'canceled' THEN 1 ELSE 0 END) / COUNT(*), 4)"
    sql += f" AS cancel_rate FROM orders o WHERE {_Q1}"
    clean = run_scenario(db, scn)
    frac = float(_first(clean.truth_table, "cancel_rate_pct")) / 100
    # fraction column reported with a percent sign: "0.10%" instead of "10%"
    text = f"The cancellation rate in Q1 2017 was {frac:.2f}%."
    return run_scenario(db, scn, sql=sql, claim=text)


def _inject_pct_x100(db: FaultDb, scn: Scenario) -> Run:
    sql = _sub(scn.sql, "100.0 *", "10000.0 *")
    return run_scenario(db, scn, sql=sql)


def _inject_denominator_gt1(db: FaultDb, scn: Scenario) -> Run:
    sql = (
        "SELECT ROUND(1.0 * SUM(CASE WHEN o.status = 'delivered' THEN 1 ELSE 0 END) "
        f"/ COUNT(DISTINCT o.customer_id), 4) AS delivered_rate FROM orders o WHERE {_Q1}"
    )
    table, _ = db.query(sql)
    v = float(_first(table, "delivered_rate"))
    text = f"{v * 100:.0f}% of Q1 2017 orders were delivered."
    return run_scenario(db, scn, sql=sql, claim=text)


def _inject_denominator_subtle(db: FaultDb, scn: Scenario) -> Run:
    # Denominator is all orders ever instead of Q1 orders: still a plausible share below 100%.
    sql = (
        "SELECT ROUND(100.0 * SUM(CASE WHEN o.status = 'delivered' AND "
        f"{_Q1} THEN 1 ELSE 0 END) / COUNT(*), 1) AS delivered_pct FROM orders o"
    )
    return run_scenario(db, scn, sql=sql)


def _inject_limit(db: FaultDb, scn: Scenario) -> Run:
    return run_scenario(db, scn, sql=scn.sql + " LIMIT 20")


def _inject_duplicates(db: FaultDb, scn: Scenario) -> Run:
    base = scn.sql.replace(" ORDER BY o.order_id", "")
    sql = f"{base} UNION ALL {base} ORDER BY order_id"
    return run_scenario(db, scn, sql=sql)


def _inject_rowlevel_fanout(db: FaultDb, scn: Scenario) -> Run:
    sql = _sub(
        scn.sql,
        "FROM orders o WHERE",
        "FROM orders o JOIN payments p ON p.order_id = o.order_id WHERE",
    )
    return run_scenario(db, scn, sql=sql)


def _inject_item_grain(db: FaultDb, scn: Scenario) -> Run:
    # AVG over item lines instead of over orders: the grain of the average is wrong.
    sql = (
        "SELECT o.region AS region, ROUND(AVG(i.price * i.qty), 2) AS avg_order_value "
        "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
        f"WHERE o.status = 'delivered' AND {_Q1} GROUP BY o.region ORDER BY region"
    )
    return run_scenario(db, scn, sql=sql)


def _inject_unit_cents(db: FaultDb, scn: Scenario) -> Run:
    sql = _sub(scn.sql, "ROUND(SUM(i.price * i.qty), 2)", "ROUND(SUM(i.price * i.qty * 100), 2)")
    return run_scenario(db, scn, sql=sql)


def _inject_tie(db: FaultDb, scn: Scenario) -> Run:
    clean = run_scenario(db, scn)
    a, b = clean.truth_table.rows()[:2]
    text = (
        f"The {a[0]} and {b[0]} regions each delivered about 1k in Q1 2017 revenue, "
        "so there is no meaningful gap between them."
    )
    return run_scenario(db, scn, claim=text)


FAULTS: tuple[FaultSpec, ...] = (
    FaultSpec(
        "wrong_join_fanout",
        "join_grain",
        "SUM over a join to payments (two installments): order lines are counted twice",
        "revenue_q1",
        _inject_fanout_agg,
        miss_reason=(
            "single-row aggregate: no duplicate key or row count survives in the artifact, and "
            "the static fan-out check only warns (a join to a unique key is legal)"
        ),
    ),
    FaultSpec(
        "dropped_where_filter",
        "filter",
        "the status = 'delivered' predicate is dropped; the claim still says delivered",
        "revenue_q1",
        _sql_fault("o.status = 'delivered' AND ", ""),
        miss_reason=(
            "claim and artifact agree and the period is intact; noticing that the question's "
            "'delivered' has no predicate needs the question, which L1 and L3 never read"
        ),
    ),
    FaultSpec(
        "off_by_one_date",
        "time",
        "upper bound < '2017-03-31' instead of < '2017-04-01' (last day of Q1 lost)",
        "revenue_q1",
        _sql_fault("o.created_at < '2017-04-01'", "o.created_at < '2017-03-31'"),
    ),
    FaultSpec(
        "wrong_aggregate",
        "aggregation",
        "AVG(price*qty) reported as the total revenue (sum vs avg)",
        "revenue_q1",
        _sql_fault("ROUND(SUM(i.price * i.qty), 2)", "ROUND(AVG(i.price * i.qty), 2)"),
        miss_reason=(
            "the claimed figure is exactly the artifact's cell; the metric word ('revenue') is "
            "not tied to the aggregate function that produced the column"
        ),
    ),
    FaultSpec(
        "wrong_denominator_gt1",
        "ratio",
        "delivered share divided by distinct customers instead of orders (322% of orders)",
        "delivery_share",
        _inject_denominator_gt1,
    ),
    FaultSpec(
        "wrong_denominator_subtle",
        "ratio",
        "share divided by all orders ever instead of Q1 orders (a plausible 0..100% value)",
        "delivery_share",
        _inject_denominator_subtle,
        miss_reason=(
            "the wrong ratio is still inside 0..100% and matches its own artifact; only the "
            "definition of the denominator is wrong"
        ),
    ),
    FaultSpec(
        "null_count_column",
        "nulls",
        "COUNT(o.delivered_at) instead of COUNT(*): rows with NULL are silently not counted",
        "order_count",
        _sql_fault("COUNT(*)", "COUNT(o.delivered_at)"),
        miss_reason=(
            "a single count that matches its own claim; whether the counted column is nullable "
            "is catalog knowledge L1 does not have"
        ),
    ),
    FaultSpec(
        "unit_cents_vs_units",
        "units",
        "revenue computed in cents (x100) and presented as currency units",
        "revenue_q1",
        _inject_unit_cents,
        miss_reason=(
            "a x100 monetary value is plausible in isolation and consistent with the claim; "
            "scale is only wrong relative to the question or the source column"
        ),
    ),
    FaultSpec(
        "percent_scale_x100",
        "units",
        "a percentage multiplied by 100 twice (975.6%)",
        "cancel_rate",
        _inject_pct_x100,
    ),
    FaultSpec(
        "fraction_labeled_percent",
        "units",
        "a fraction (0.10) reported with a percent sign (0.10% instead of 10%)",
        "cancel_rate",
        _inject_pct_as_fraction,
    ),
    FaultSpec(
        "truncated_by_limit",
        "truncation",
        "LIMIT 20 injected into a listing the claim then counts (20 orders)",
        "order_listing",
        _inject_limit,
    ),
    FaultSpec(
        "stale_artifact",
        "provenance",
        "the claim is from the Q1 query but the finding cites the superseded Q2 artifact",
        "revenue_q1",
        _inject_stale,
    ),
    FaultSpec(
        "evidence_from_other_run",
        "provenance",
        "the cited artifact belongs to another run (a different question's table)",
        "revenue_q1",
        _inject_other_run,
    ),
    FaultSpec(
        "finding_without_evidence",
        "provenance",
        "the finding cites an artifact id that was never written",
        "revenue_q1",
        _inject_no_evidence,
    ),
    FaultSpec(
        "claim_number_altered",
        "claim_text",
        "a revenue figure in the finding is nudged by 4% (hallucinated precision)",
        "revenue_q1",
        _inject_claim_number,
    ),
    FaultSpec(
        "rounding_flips_conclusion",
        "claim_text",
        "a 9.4% cancellation rate rounded to 9% to claim the 9% ceiling was respected",
        "cancel_rate",
        _inject_rounding,
        miss_reason=(
            "the rounded figure is within its own rounding tolerance of the cell, so it matches; "
            "the target comparison is prose logic L1 does not evaluate"
        ),
    ),
    FaultSpec(
        "direction_flipped_prose",
        "claim_text",
        "'fell 61%' reported as 'rose 61%' (numbers unchanged)",
        "revenue_growth",
        _inject_direction,
    ),
    FaultSpec(
        "ranking_swapped_prose",
        "claim_text",
        "the claim swaps which region led (names and numbers no longer line up)",
        "revenue_by_region",
        _inject_ranking,
        miss_reason=(
            "every number in the claim is in the artifact; binding an entity name to its own "
            "value needs a parse of the sentence that no deterministic layer does"
        ),
    ),
    FaultSpec(
        "wrong_grouping_grain",
        "join_grain",
        "average over order lines instead of per order (wrong grain of the mean)",
        "aov_by_region",
        _inject_item_grain,
        miss_reason=(
            "a per-region average that matches its claim; the grain of the mean is only visible "
            "in the SQL's semantics"
        ),
    ),
    FaultSpec(
        "distinct_dropped",
        "join_grain",
        "COUNT(DISTINCT customer_id) became COUNT(customer_id) over a join",
        "unique_customers",
        _sql_fault("COUNT(DISTINCT o.customer_id)", "COUNT(o.customer_id)"),
    ),
    FaultSpec(
        "timezone_shift",
        "time",
        "window shifted by +5h (UTC-5 literals) so boundary orders land in the wrong quarter",
        "revenue_q1",
        _inject_timezone,
    ),
    FaultSpec(
        "duplicate_rows",
        "join_grain",
        "the listing is appended to itself (UNION ALL): every order appears twice, no join",
        "order_listing",
        _inject_duplicates,
    ),
    FaultSpec(
        "rowlevel_join_fanout",
        "join_grain",
        "listing joined to payments: orders with two installments repeat",
        "order_listing",
        _inject_rowlevel_fanout,
    ),
    FaultSpec(
        "report_number_altered",
        "report",
        "the report prose states a revenue figure the finding never reported (+9%)",
        "revenue_q1",
        _inject_report_number,
        surface="report",
    ),
    FaultSpec(
        "report_invented_claim",
        "report",
        "the report adds a year-over-year claim no finding supports",
        "revenue_q1",
        _inject_report_invented,
        surface="report",
    ),
    FaultSpec(
        "tie_from_rounding",
        "claim_text",
        "two regions at 1,050 and 800 both rounded to 'about 1k' so the claim says they tie",
        "revenue_by_region",
        _inject_tie,
        miss_reason=(
            "rounded values match the cells within rounding tolerance; 'tie' is a conclusion "
            "drawn from rounded numbers"
        ),
    ),
)


# --------------------------------------------------------------------------------- benign


@dataclass(frozen=True)
class Perturbation:
    id: str
    description: str
    apply: Callable[[FaultDb, Scenario, Run], Run | None]  # None: not applicable here


def _with_artifact(run: Run, **kw: Any) -> Run:
    art = replace(run.artifacts[0], **kw)
    return replace(run, artifacts=(art, *run.artifacts[1:]))


def _p_sql_format(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    sql = run.artifacts[0].sql or ""
    pretty = re.sub(r"\b(FROM|WHERE|GROUP BY|ORDER BY|JOIN|AND)\b", r"\n  \1", sql).lower()
    return _with_artifact(run, sql=pretty)


def _p_column_order(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    t = run.artifacts[0].table
    if t.width < 2:
        return None
    return _with_artifact(run, table=t.select(list(reversed(t.columns))))


def _p_alias_rename(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    if not scn.renames:
        return None
    t = run.artifacts[0].table
    sql = run.artifacts[0].sql or ""
    for old, new in scn.renames.items():
        sql = re.sub(rf"\bAS {old}\b", f"AS {new}", sql)
    return _with_artifact(
        run, table=t.rename({k: v for k, v in scn.renames.items() if k in t.columns}), sql=sql
    )


def _p_equivalent_sql(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    if scn.alt_sql is None:
        return None
    return run_scenario(db, scn, sql=scn.alt_sql)


def _p_row_order(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    t = run.artifacts[0].table
    if t.height < 2 or scn.id == "revenue_by_region":
        return None  # the claim names the leader: order is part of the question there
    return _with_artifact(run, table=t.reverse())


def _p_claim_thousands(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    text = re.sub(r"(\d{1,3}(?:,\d{3})+)\.00", r"\1", run.claim)
    if text == run.claim:
        return None
    return replace(run, claim=text, report=render_report(scn.question, text, run.evidence_ids[0]))


def _p_claim_case(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    text = run.claim.replace("Q1", "q1").replace("Q2", "q2")
    if text == run.claim:
        return None
    return replace(run, claim=text, report=render_report(scn.question, text, run.evidence_ids[0]))


def _p_report_layout(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    report = (
        f"# Analysis\n\nSummary\n\n- **{scn.question}**\n- {run.claim} [{run.evidence_ids[0]}]\n\n"
        "## Method\n\nThe figures above come from the cited query and were not edited.\n"
    )
    return replace(run, report=report)


def _p_extra_column(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    t = run.artifacts[0].table
    return _with_artifact(run, table=t.with_columns(pl.lit("2017-Q1").alias("period_label")))


def _p_float_dtype(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    t = run.artifacts[0].table
    cast = [pl.col(c).cast(pl.Float64) for c, d in t.schema.items() if d == pl.Int64]
    if not cast:
        return None
    return _with_artifact(run, table=t.with_columns(cast))


def _p_claim_rounded(db: FaultDb, scn: Scenario, run: Run) -> Run | None:
    def to_thousands(m: re.Match[str]) -> str:
        v = float(m.group(0).replace(",", ""))
        return f"{v / 1000:.1f}k" if v >= 10_000 else m.group(0)

    text = re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", to_thousands, run.claim)
    if text == run.claim:
        return None
    return replace(run, claim=text, report=render_report(scn.question, text, run.evidence_ids[0]))


PERTURBATIONS: tuple[Perturbation, ...] = (
    Perturbation("sql_format", "SQL re-indented and lower-cased", _p_sql_format),
    Perturbation("column_order", "result columns in reverse order", _p_column_order),
    Perturbation("alias_rename", "output columns renamed to synonyms", _p_alias_rename),
    Perturbation("equivalent_sql", "an equivalent SQL rewrite (same rows)", _p_equivalent_sql),
    Perturbation("row_order", "result rows in reverse order", _p_row_order),
    Perturbation("claim_thousands", "currency printed without cents", _p_claim_thousands),
    Perturbation("claim_case", "quarter labels lower-cased", _p_claim_case),
    Perturbation("report_layout", "report re-laid out with headings and bullets", _p_report_layout),
    Perturbation("extra_column", "an extra descriptive column in the artifact", _p_extra_column),
    Perturbation("float_dtype", "integer columns delivered as floats", _p_float_dtype),
    Perturbation("claim_rounded", "large figures written as 12.3k", _p_claim_rounded),
)


# ----------------------------------------------------------------------------------- catalogue


def build_cases(
    db: FaultDb | None = None,
    *,
    faults: Sequence[str] | None = None,
) -> list[Case]:
    """Every fault case, every applicable benign perturbation and one clean control per scenario.

    Deterministic: the same call always returns the same cases in the same order."""
    db = db or FaultDb()
    out: list[Case] = []
    for spec in FAULTS:
        if faults is not None and spec.id not in faults:
            continue
        scn = SCENARIOS[spec.scenario]
        out.append(
            Case(
                case_id=f"fault.{spec.id}",
                kind="fault",
                scenario=scn.id,
                run=spec.inject(db, scn),
                fault_id=spec.id,
                category=spec.category,
                surface=spec.surface,
            )
        )
    for scn in SCENARIOS.values():
        clean = run_scenario(db, scn)
        out.append(Case(f"clean.{scn.id}", "clean", scn.id, clean, category="clean"))
        for p in PERTURBATIONS:
            perturbed = p.apply(db, scn, clean)
            if perturbed is None:
                continue
            out.append(
                Case(
                    f"benign.{p.id}.{scn.id}",
                    "benign",
                    scn.id,
                    perturbed,
                    perturbation=p.id,
                    category="benign",
                )
            )
    return out


def clean_case_for(cases: Sequence[Case], scenario: str) -> Case:
    return next(c for c in cases if c.kind == "clean" and c.scenario == scenario)


def fault_spec(fault_id: str) -> FaultSpec:
    return next(s for s in FAULTS if s.id == fault_id)


def main(argv: list[str] | None = None) -> int:
    from dataworker.eval.fault_ablation import main as ablation_main

    return ablation_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
