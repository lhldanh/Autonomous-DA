"""Join discovery (ADA-134): declared foreign keys plus name/type/value-overlap heuristics.

``discover_relationships(profiles, catalog)`` returns :class:`JoinCandidate`s, each with

* ``source``: ``declared`` (a foreign key in the descriptions catalog), ``soft_join`` (a known
  useful non-FK join) or ``inferred``;
* ``confidence`` in [0, 1]. Inferred scores add up evidence: matching/FK-pattern names (up to
  0.4), a unique parent-side key (0.2) and, when a connector is given, measured value overlap
  (up to 0.4; an overlap below 5% divides the score by 3). Without an overlap check an inferred
  candidate cannot exceed 0.6;
* ``cardinality`` and ``fan_out_risk`` estimated from the distinct ratios in the profiles. A side
  counts as unique when its distinct ratio is >= 0.98. ``one_to_many``/``many_to_one`` rows
  multiply when a parent-level measure is aggregated after the join (risk ``moderate``);
  ``many_to_many`` joins multiply on both sides (risk ``high``). Ratios computed on a sample are
  lower bounds, so a sampled many-side can look unique: ``notes`` say when this applies.

Overlap checks are read-only, validated, ``LIMIT``-bounded queries (at most
``max_overlap_checks``); they are skipped when no connector is passed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dataworker.catalog.profile import (
    ColumnStats,
    CorruptProfileError,
    ProfileError,
    ProfileLimits,
    TableProfile,
    _q,
    _qt,
    _Runner,
    is_key_like,
    is_primary_key_candidate,
    read_envelope,
    write_envelope,
)
from dataworker.connectors.base import Connector
from dataworker.sql import SchemaCatalog
from dataworker.text2sql.linking import CatalogDescriptions

RELATIONSHIPS_FORMAT_VERSION = 1
UNIQUE_RATIO = 0.98
GENERIC_NAMES = frozenset(
    {"id", "name", "type", "status", "date", "description", "created_at", "updated_at", "value"}
)

Cardinality = Literal["one_to_one", "one_to_many", "many_to_one", "many_to_many", "unknown"]
FanOut = Literal["none", "moderate", "high", "unknown"]


class JoinCandidate(BaseModel):
    """``left`` joins ``right``; cardinality is read left -> right (``many_to_one``: many left
    rows per right row, i.e. ``right`` is the parent)."""

    left_table: str
    left_columns: list[str]
    right_table: str
    right_columns: list[str]
    source: Literal["declared", "soft_join", "inferred"]
    confidence: float
    cardinality: Cardinality = "unknown"
    fan_out_risk: FanOut = "unknown"
    avg_rows_per_key_left: float | None = None
    avg_rows_per_key_right: float | None = None
    value_overlap: float | None = None  # share of sampled left values found in right
    evidence: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def join_sql(self) -> str:
        on = " AND ".join(
            f"l.{a} = r.{b}" for a, b in zip(self.left_columns, self.right_columns, strict=True)
        )
        return f"{self.left_table} l JOIN {self.right_table} r ON {on}"


class Relationships(BaseModel):
    format_version: int = RELATIONSHIPS_FORMAT_VERSION
    created_at: str
    source_hashes: dict[str, str]  # table -> TableProfile.content_hash it was derived from
    candidates: list[JoinCandidate]
    content_hash: str = ""

    def compute_hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"created_at", "content_hash"})
        blob = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode()).hexdigest()


def _unique(c: ColumnStats) -> bool:
    return c.distinct_ratio >= UNIQUE_RATIO


def _rows_per_key(p: TableProfile, c: ColumnStats) -> float | None:
    nn = p.row_count * (1.0 - c.null_rate)
    return round(nn / c.distinct_estimate, 2) if c.distinct_estimate else None


def classify(
    lp: TableProfile, lc: ColumnStats, rp: TableProfile, rc: ColumnStats
) -> tuple[Cardinality, FanOut, list[str]]:
    lu, ru = _unique(lc), _unique(rc)
    notes: list[str] = []
    if (lp.sampled and not lc.distinct_is_exact) or (rp.sampled and not rc.distinct_is_exact):
        notes.append("distinct ratios come from a sample: uniqueness is a lower bound estimate")
    if lu and ru:
        return "one_to_one", "none", notes
    if ru:
        return "many_to_one", "moderate", notes
    if lu:
        return "one_to_many", "moderate", notes
    return "many_to_many", "high", notes


def _tokens(name: str) -> set[str]:
    return {t for t in name.lower().split("_") if t}


def _name_score(lt: str, lcn: str, rt: str, rcn: str) -> tuple[float, str]:
    a, b = lcn.lower(), rcn.lower()
    if a == b and a not in GENERIC_NAMES:
        return 0.4, f"same column name '{lcn}'"
    for t, col, other in ((rt, a, b), (lt, b, a)):
        stem = {t.lower(), _stem(t)}
        if (
            col.removesuffix("_id") in stem
            and col.endswith("_id")
            and (other == "id" or other == col or is_primary_key_candidate(t, other))
        ):
            return 0.4, f"'{col}' follows the foreign-key pattern for table '{t}'"
    shared = (_tokens(a) & _tokens(b)) - {"id", "key"}
    if shared and is_key_like(a) and is_key_like(b):
        return 0.25, f"key columns share name part(s) {sorted(shared)}"
    return 0.0, ""


def _stem(table: str) -> str:
    t = table.lower()
    if t.endswith("ies"):
        return t[:-3] + "y"
    return t[:-1] if t.endswith("s") and not t.endswith("ss") else t


def _declared(
    profiles: Mapping[str, TableProfile], catalog: CatalogDescriptions
) -> list[JoinCandidate]:
    out: list[JoinCandidate] = []

    def find(table: str) -> TableProfile | None:
        return profiles.get(table.lower())

    def build(
        lt: str,
        lcols: list[str],
        rt: str,
        rcols: list[str],
        source: Literal["declared", "soft_join"],
        confidence: float,
        evidence: str,
    ) -> JoinCandidate:
        cand = JoinCandidate(
            left_table=lt,
            left_columns=lcols,
            right_table=rt,
            right_columns=rcols,
            source=source,
            confidence=confidence,
            evidence=[evidence],
        )
        lp, rp = find(lt), find(rt)
        if lp and rp and len(lcols) == 1:
            lc, rc = lp.column(lcols[0]), rp.column(rcols[0])
            if lc and rc:
                cand.cardinality, cand.fan_out_risk, cand.notes = classify(lp, lc, rp, rc)
                cand.avg_rows_per_key_left = _rows_per_key(lp, lc)
                cand.avg_rows_per_key_right = _rows_per_key(rp, rc)
        return cand

    for t, desc in catalog.tables.items():
        for fk in desc.foreign_keys:
            out.append(
                build(
                    t,
                    fk.columns,
                    fk.ref_table,
                    fk.ref_columns,
                    "declared",
                    1.0,
                    "declared foreign key",
                )
            )
    for sj in catalog.soft_joins:
        (lt, _, lc), (rt, _, rc) = sj.left.partition("."), sj.right.partition(".")
        out.append(build(lt, [lc], rt, [rc], "soft_join", 0.8, sj.note or "documented soft join"))
    return out


def _overlap(
    run: _Runner,
    lp: TableProfile,
    lc: ColumnStats,
    rp: TableProfile,
    rc: ColumnStats,
    sample_rows: int,
) -> float | None:
    lq, rq = _q(lc.name), _q(rc.name)
    sql = (
        f"SELECT COUNT(DISTINCT a.v) AS n, COUNT(DISTINCT b.v) AS hit "
        f"FROM (SELECT {lq} AS v FROM {_qt(lp.table)} WHERE {lq} IS NOT NULL "
        f"LIMIT {sample_rows}) AS a "
        f"LEFT JOIN (SELECT DISTINCT {rq} AS v FROM {_qt(rp.table)} WHERE {rq} IS NOT NULL "
        f"LIMIT {sample_rows * 10}) AS b ON a.v = b.v"
    )
    try:
        row = run.run(sql, 1).rows[0]
    except ProfileError:
        return None
    n, hit = int(row[0] or 0), int(row[1] or 0)
    return round(hit / n, 4) if n else None


def discover_relationships(
    profiles: Sequence[TableProfile],
    catalog: CatalogDescriptions | None = None,
    *,
    connector: Connector | None = None,
    schema_catalog: SchemaCatalog | None = None,
    min_confidence: float = 0.4,
    max_overlap_checks: int = 20,
    overlap_sample_rows: int = 1_000,
    timeout_s: float = 20.0,
    now: dt.datetime | None = None,
) -> Relationships:
    """Propose join candidates (see the module docstring). Offline unless ``connector`` is given."""
    by_name = {p.table.lower(): p for p in profiles}
    declared = _declared(by_name, catalog) if catalog else []
    known = {
        (
            c.left_table.lower(),
            tuple(x.lower() for x in c.left_columns),
            c.right_table.lower(),
            tuple(x.lower() for x in c.right_columns),
        )
        for c in declared
    }
    seen_pairs = {frozenset({(k[0], k[1]), (k[2], k[3])}) for k in known}

    proposals: list[
        tuple[float, JoinCandidate, TableProfile, ColumnStats, TableProfile, ColumnStats]
    ] = []
    tables = sorted(by_name.values(), key=lambda p: p.table)
    for i, ap in enumerate(tables):
        for bp in tables[i + 1 :]:
            for ac in ap.columns:
                for bc in bp.columns:
                    if ac.type_class != bc.type_class or ac.type_class not in {"numeric", "string"}:
                        continue
                    if ac.type_class == "numeric" and (
                        "double" in ac.data_type.lower()
                        or "float" in ac.data_type.lower()
                        or "double" in bc.data_type.lower()
                        or "float" in bc.data_type.lower()
                    ):
                        continue
                    base, why = _name_score(ap.table, ac.name, bp.table, bc.name)
                    if base == 0.0 or ac.distinct_estimate < 2 or bc.distinct_estimate < 2:
                        continue
                    pair = frozenset(
                        {
                            (ap.table.lower(), (ac.name.lower(),)),
                            (bp.table.lower(), (bc.name.lower(),)),
                        }
                    )
                    if pair in seen_pairs:
                        continue
                    # parent side = the unique one (ties: the primary-key-named column)
                    a_parent = _unique(ac) and (
                        not _unique(bc) or is_primary_key_candidate(ap.table, ac.name)
                    )
                    lp, lc, rp, rc = (bp, bc, ap, ac) if a_parent else (ap, ac, bp, bc)
                    score = base
                    ev = [why]
                    if _unique(rc):
                        score += 0.2
                        ev.append(
                            f"'{rp.table}.{rc.name}' is unique (distinct ratio "
                            f"{rc.distinct_ratio:.2f})"
                        )
                    elif not _unique(lc):
                        score -= 0.1
                        ev.append("neither side is unique")
                    cand = JoinCandidate(
                        left_table=lp.table,
                        left_columns=[lc.name],
                        right_table=rp.table,
                        right_columns=[rc.name],
                        source="inferred",
                        confidence=0.0,
                        evidence=ev,
                    )
                    cand.cardinality, cand.fan_out_risk, cand.notes = classify(lp, lc, rp, rc)
                    cand.avg_rows_per_key_left = _rows_per_key(lp, lc)
                    cand.avg_rows_per_key_right = _rows_per_key(rp, rc)
                    proposals.append((score, cand, lp, lc, rp, rc))

    run: _Runner | None = None
    if connector is not None:
        run = _Runner(
            connector,
            schema_catalog or SchemaCatalog.from_connector(connector),
            ProfileLimits(timeout_s=timeout_s),
        )
    proposals.sort(key=lambda p: (-p[0], p[1].left_table, p[1].left_columns))
    inferred: list[JoinCandidate] = []
    checks = 0
    for score, cand, lp, lc, rp, rc in proposals:
        if run is not None and checks < max_overlap_checks:
            checks += 1
            ov = _overlap(run, lp, lc, rp, rc, overlap_sample_rows)
            if ov is not None:
                cand.value_overlap = ov
                cand.evidence.append(
                    f"{ov:.0%} of sampled '{lp.table}.{lc.name}' values exist in "
                    f"'{rp.table}.{rc.name}'"
                )
                score = (
                    score / 3
                    if ov < 0.05
                    else score + (0.4 if ov >= 0.9 else 0.25 if ov >= 0.5 else 0.1)
                )
        elif run is None or cand.value_overlap is None:
            score = min(score, 0.6)
        cand.confidence = round(max(0.0, min(1.0, score)), 3)
        if cand.confidence >= min_confidence:
            inferred.append(cand)
    allc = declared + inferred
    allc.sort(key=lambda c: (-c.confidence, c.left_table, c.right_table, c.left_columns))
    rel = Relationships(
        created_at=(now or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        source_hashes={p.table: p.content_hash for p in profiles},
        candidates=allc,
    )
    rel.content_hash = rel.compute_hash()
    return rel


def render_relationships_for_prompt(
    rel: Relationships, *, min_confidence: float = 0.5, max_items: int = 15
) -> str:
    """Compact join hints with the fan-out warning the SQL writer needs."""
    lines = []
    for c in [c for c in rel.candidates if c.confidence >= min_confidence][:max_items]:
        warn = {
            "high": " FAN-OUT HIGH: many-to-many, dedupe or pre-aggregate before joining",
            "moderate": " fan-out: do not aggregate parent-level measures after this join",
        }.get(c.fan_out_risk, "")
        lines.append(f"- {c.join_sql} [{c.source}, conf {c.confidence:.2f}, {c.cardinality}]{warn}")
    return "\n".join(["JOINS:", *lines]) if lines else ""


def save_relationships(root: str | Path, rel: Relationships) -> Path:
    rel = rel.model_copy(update={"content_hash": rel.compute_hash()})
    path = Path(root) / "relationships.json"
    write_envelope(
        path,
        "relationships",
        RELATIONSHIPS_FORMAT_VERSION,
        rel.model_dump(mode="json"),
        rel.content_hash,
    )
    return path


def load_relationships(root: str | Path) -> Relationships | None:
    path = Path(root) / "relationships.json"
    if not path.exists():
        return None
    payload, digest = read_envelope(path, "relationships", RELATIONSHIPS_FORMAT_VERSION)
    rel = Relationships.model_validate(payload)
    if rel.compute_hash() != digest or rel.content_hash != digest:
        raise CorruptProfileError(f"{path.name}: content hash mismatch (edited or damaged)")
    return rel


def relationships_stale_for(rel: Relationships, profiles: Sequence[TableProfile]) -> list[str]:
    """Tables whose profile changed (or appeared/disappeared) since ``rel`` was derived."""
    now: dict[str, Any] = {p.table: p.content_hash for p in profiles}
    changed = [t for t in now if rel.source_hashes.get(t) != now[t]]
    changed += [t for t in rel.source_hashes if t not in now]
    return sorted(set(changed))
