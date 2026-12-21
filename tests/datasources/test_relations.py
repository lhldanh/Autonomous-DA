from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.catalog.relationships import JoinCandidate, Relationships
from dataworker.datasources import DataSourceRegistry
from dataworker.datasources.registry import DataSourceNotFound

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def cand(left: str, right: str, conf: float, source: str = "inferred") -> JoinCandidate:
    lt, lc = left.split(".")
    rt, rc = right.split(".")
    return JoinCandidate(
        left_table=lt,
        left_columns=[lc],
        right_table=rt,
        right_columns=[rc],
        source=source,  # type: ignore[arg-type]
        confidence=conf,
        cardinality="many_to_one",
        fan_out_risk="none",
    )


@pytest.fixture
def reg_and_id(tmp_path: Path):
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(SAMPLES / "no_fk_demo.sqlite", "x.sqlite")
    reg.save_relationships(
        ds.id,
        Relationships(
            created_at="2026-01-01T00:00:00Z",
            source_hashes={},
            candidates=[
                cand("ord.cust_id", "cust.cust_id", 0.9),
                cand("ord_line.prod_id", "prod.prod_id", 0.5),
                cand("ord_line.ord_id", "ord.ord_id", 0.95, source="declared"),
            ],
        ),
    )
    return reg, ds.id


def joins(reg: DataSourceRegistry, sid: str) -> set[str]:
    return {f"{j.left}->{j.right}" for j in reg.descriptions(sid).soft_joins}


def test_high_confidence_is_used_low_is_only_suggested(reg_and_id) -> None:
    reg, sid = reg_and_id
    views = {v.left: v for v in reg.relationship_views(sid)}
    assert set(views) == {"ord.cust_id", "ord_line.prod_id"}  # declared joins need no review
    assert views["ord.cust_id"].used and not views["ord_line.prod_id"].used
    assert joins(reg, sid) == {"ord.cust_id->cust.cust_id"}
    assert "not a declared foreign key" in reg.descriptions(sid).soft_joins[0].note


def test_user_decisions_override_confidence(reg_and_id) -> None:
    reg, sid = reg_and_id
    reg.decide(sid, "ord_line.prod_id->prod.prod_id", "accepted")
    reg.decide(sid, "ord.cust_id->cust.cust_id", "rejected")
    assert joins(reg, sid) == {"ord_line.prod_id->prod.prod_id"}
    reg.decide(sid, "ord.cust_id->cust.cust_id", None)  # cleared: back to the confidence rule
    assert "ord.cust_id->cust.cust_id" in joins(reg, sid)
    with pytest.raises(DataSourceNotFound):
        reg.decide(sid, "nope.a->nope.b", "accepted")


def test_no_relationships_yet_changes_nothing(tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(SAMPLES / "shop_demo.sqlite", "s.sqlite")
    assert reg.relationships(ds.id) is None
    assert reg.relationship_views(ds.id) == []
    assert reg.descriptions(ds.id).soft_joins == []
