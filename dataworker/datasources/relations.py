"""Join inference for uploaded data sources, and the user's decisions on it.

Declared foreign keys (SQLite) come from ingestion. For everything else the existing
``discover_relationships`` (name, key uniqueness and measured value overlap) proposes join
candidates. They are stored per source, shown for review, and merged into the schema the model
sees as *soft joins* (never as foreign keys, they are inferred): a candidate is used when its
confidence reaches ``AUTO_ACCEPT`` or the user accepted it, and never once the user rejected it.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from dataworker.catalog.profile import ProfileError, profile_table
from dataworker.catalog.relationships import JoinCandidate, Relationships, discover_relationships
from dataworker.connectors.base import Connector
from dataworker.sql import SchemaCatalog
from dataworker.text2sql.linking import CatalogDescriptions, SoftJoin

log = logging.getLogger(__name__)

AUTO_ACCEPT = 0.7
Decision = Literal["accepted", "rejected"]


class RelationshipView(BaseModel):
    key: str
    left: str  # "table.column"
    right: str
    confidence: float
    cardinality: str
    fan_out_risk: str
    value_overlap: float | None
    evidence: list[str]
    status: Literal["suggested", "accepted", "rejected"]
    used: bool  # does the model see this join


def candidate_key(c: JoinCandidate) -> str:
    left = ",".join(c.left_columns)
    right = ",".join(c.right_columns)
    return f"{c.left_table}.{left}->{c.right_table}.{right}"


def infer(connector: Connector, descriptions: CatalogDescriptions) -> Relationships:
    """Profile every table with bounded read-only SQL, then propose joins (needs a connector)."""
    schema = SchemaCatalog.from_connector(connector)
    profiles = []
    for table in connector.list_tables():
        try:
            profiles.append(profile_table(connector, table, catalog=schema))
        except ProfileError:
            log.warning("could not profile %s", table, exc_info=True)
    return discover_relationships(
        profiles, descriptions, connector=connector, schema_catalog=schema
    )


def _status(
    c: JoinCandidate, decisions: dict[str, Decision]
) -> Literal["suggested", "accepted", "rejected"]:
    return decisions.get(candidate_key(c), "suggested")  # type: ignore[return-value]


def _used(c: JoinCandidate, status: str) -> bool:
    if c.source != "inferred" or len(c.left_columns) != 1 or status == "rejected":
        return False
    return status == "accepted" or c.confidence >= AUTO_ACCEPT


def views(rel: Relationships | None, decisions: dict[str, Decision]) -> list[RelationshipView]:
    out = []
    for c in rel.candidates if rel else []:
        if c.source != "inferred":
            continue  # declared keys need no review
        status = _status(c, decisions)
        out.append(
            RelationshipView(
                key=candidate_key(c),
                left=f"{c.left_table}.{','.join(c.left_columns)}",
                right=f"{c.right_table}.{','.join(c.right_columns)}",
                confidence=round(c.confidence, 2),
                cardinality=c.cardinality,
                fan_out_risk=c.fan_out_risk,
                value_overlap=c.value_overlap,
                evidence=c.evidence,
                status=status,
                used=_used(c, status),
            )
        )
    return sorted(out, key=lambda v: -v.confidence)


def merge(
    descriptions: CatalogDescriptions, rel: Relationships | None, decisions: dict[str, Decision]
) -> CatalogDescriptions:
    """``descriptions`` plus the inferred joins that are in use, as soft joins."""
    joins = list(descriptions.soft_joins)
    have = {(j.left.lower(), j.right.lower()) for j in joins}
    for c in rel.candidates if rel else []:
        if not _used(c, _status(c, decisions)):
            continue
        left = f"{c.left_table}.{c.left_columns[0]}"
        right = f"{c.right_table}.{c.right_columns[0]}"
        if (left.lower(), right.lower()) in have or (right.lower(), left.lower()) in have:
            continue
        note = (
            f"inferred join (confidence {c.confidence:.2f}, {c.cardinality}, "
            f"fan-out risk {c.fan_out_risk}); not a declared foreign key"
        )
        joins.append(SoftJoin(left=left, right=right, note=note))
    return descriptions.model_copy(update={"soft_joins": joins})
