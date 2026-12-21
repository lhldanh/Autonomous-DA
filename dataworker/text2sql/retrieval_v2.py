"""Schema retrieval v2 (ADA-146): profile-aware scoring and relationship expansion.

Drop-in for the v1 ``SchemaLinker`` (same ``link()`` -> ``SchemaSlice`` contract, see
:func:`make_linker`). Offline and deterministic: lexical BM25 only, no embeddings, no network.
What changes compared with v1 (``linking.py``, untouched):

1. **Scoring.** Five BM25 fields instead of one blob per table/column: table name, table
   description, column name, column description and *column values* (``top_values`` of a
   ``TableProfile``, so ``'delivered'``, ``'SP'`` or ``'gold'`` in a question points at the column
   that holds it). A table's evidence for a query term is the best of its fields; a table's score
   is the weighted sum over terms.
2. **Query terms.** Stopwords and aggregation words (``average``, ``total``, ``top`` ...) are
   dropped; quoted/backticked/snake_case identifiers that name a table or column are *pinned*;
   numbers, ISO dates, quarters, month names and "last N days" add a time cue that scores date
   columns (event-like names preferred); synonyms (generic + optional domain table) count less.
3. **Ambiguity.** A term that several tables match equally (``state``, ``city``) is scored
   with the tables that are *close to the anchors* (tables chosen by the unambiguous terms) at
   full strength and the others damped, using confident relationships as the distance.
4. **Selection.** Greedy weighted coverage: a table is added only if it explains query terms the
   already chosen tables do not, so near-duplicate tables (``sellers.state`` next to
   ``customers.state``) are not both added just because they match the same word.
5. **Relationship expansion.** Seed tables are connected through the discovered relationships
   (declared FKs, then soft joins, then inferred; ``catalog.relationships``): the cheapest path
   (cost = ``-ln(confidence)`` plus a source penalty) between seeds within ``max_hops`` adds the
   bridge tables, bounded by a total table cap. Every rendered join carries its source, cardinality
   and fan-out caveat, and the slice warns when several one-to-many children hang off one parent.
6. **Column pruning.** Per table at most ``max_columns_per_table`` scored columns, a global cap,
   and always: the keys of the joins that were kept, the time column when the question has a time
   cue, and the columns whose values/identifiers the question names.

When no profile is available, :func:`structural_profiles` derives one from the descriptions
catalog alone (key-ness from declared keys, types from the declared column types), so relationship
discovery and fan-out flags still work without touching a database. It carries no data
statistics: pass real ``TableProfile`` objects (``catalog.profile``) for value matching and real
cardinalities.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from dataworker.catalog.profile import (
    ColumnStats,
    TableProfile,
    ValueCount,
    classify_type,
)
from dataworker.catalog.relationships import (
    JoinCandidate,
    Relationships,
    discover_relationships,
)
from dataworker.retrieval.hybrid import reciprocal_rank_fusion
from dataworker.retrieval.schema import SchemaVectorRanker
from dataworker.sql.catalog import SchemaCatalog
from dataworker.text2sql.linking import (
    DEFAULT_SYNONYMS,
    CatalogDescriptions,
    JoinHint,
    LinkerConfig,
    SchemaLinker,
    SchemaSlice,
    SliceColumn,
    SliceTable,
    TableDesc,
)
from dataworker.text2sql.semantic import MetricDef, SemanticLayer, default_layer
from dataworker.text2sql.text import BM25, Retriever, split_identifier, stem, tokenize

# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------


class V2Config(BaseModel):
    k_tables: int = Field(default=4, ge=1)  # seed tables (selected by coverage)
    max_bridges: int = Field(default=2, ge=0)  # extra tables added only to connect seeds
    max_hops: int = Field(default=3, ge=1)  # relationship hops allowed between two seeds
    max_path_cost: float = Field(default=2.5, gt=0)
    min_edge_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    min_gain_frac: float = Field(default=0.5, ge=0.0, le=1.0)  # marginal coverage to add a table
    k_columns: int = Field(default=12, ge=1)  # scored (non-key) columns across the slice
    max_columns_per_table: int = Field(default=4, ge=1)
    col_rel_score: float = Field(default=0.3, ge=0.0, le=1.0)  # vs best column of the slice
    keep_primary_keys: bool = False  # PKs of seed tables (join keys are always kept)
    ambiguity_damp: float = Field(default=0.35, ge=0.0, le=1.0)
    # recall layers (all deterministic, see ``SchemaLinkerV2._augment``)
    use_entities: bool = True  # plural / person nouns name an entity table -> seed it
    use_metrics: bool = True  # semantic-layer metrics seed their tables and columns
    widen_low_signal: bool = True  # few terms or a small margin: widen via metrics / neighbours
    max_extra_tables: int = Field(default=3, ge=0)  # augmentation seeds beyond ``k_tables``
    low_signal_terms: int = Field(default=3, ge=1)  # <= this many core terms: low signal
    low_signal_margin: float = Field(default=0.15, ge=0.0, le=1.0)  # top-2 table score gap


# Field weights for the evidence of a (term, table) pair.
W_TABLE_NAME = 1.0
W_TABLE_DESC = 0.5
W_COL_NAME = 1.0
W_COL_DESC = 0.5
W_COL_VALUE = 0.9
FK_NAME_FACTOR = 0.4
VALUE_FILTER_MIN = 0.3  # BM25 of a value hit worth keeping the column for (idf guard)
TABLE_NAME_BOOST = 1.25  # naming a table is the strongest evidence for it
PIN_BONUS = 4.0  # quoted identifier naming a table/column exactly
TIME_BONUS = 1.6  # scale for a date column when the question carries a time cue
SYNONYM_WEIGHT = 0.6
QUOTED_VALUE_WEIGHT = 1.5

# Hits worth less than this are noise (BM25 idf of a term present in almost every document).
_EPS = 1e-6

SOURCE_PENALTY = {"declared": 0.0, "soft_join": 0.15, "inferred": 0.4}
HOP_COST = 0.05

# ---------------------------------------------------------------------------------------------
# Query analysis
# ---------------------------------------------------------------------------------------------

# Words about the *shape* of the answer, not about schema concepts.
QUERY_NOISE = frozenset(
    {
        "average",
        "avg",
        "mean",
        "median",
        "sum",
        "total",
        "count",
        "number",
        "top",
        "bottom",
        "highest",
        "lowest",
        "most",
        "least",
        "largest",
        "smallest",
        "biggest",
        "best",
        "worst",
        "rank",
        "ranking",
        "percentage",
        "percent",
        "share",
        "rate",
        "ratio",
        "proportion",
        "first",
        "last",
        "maximum",
        "minimum",
        "max",
        "min",
        "second",
        "third",
        "one",
        "two",
        "three",
        "four",
        "five",
        "ten",
        "compare",
        "comparison",
        "versus",
        "vs",
        "each",
        "per",
        "without",
        "including",
        "excluding",
    }
)

# Domain-agnostic expansions: question word -> words that name the schema concepts behind it.
GENERIC_SYNONYMS: dict[str, str] = {
    "revenue": "price amount value quantity",
    "sales": "price amount quantity",
    "income": "price amount value",
    "spend": "amount price value",
    "cost": "cost price amount",
    "late": "estimated expected delivered date",
    "delay": "estimated expected delivered date",
    "overdue": "estimated expected delivered date",
    "rating": "review score",
    "salary": "salary pay",
    "pay": "salary pay",
    "payroll": "salary pay",
    "client": "customer",
    "buyer": "customer",
    "staff": "employee",
    "worker": "employee",
    "headcount": "employee",
    "tenure": "hire hired date",
    "hired": "hire date",
    "joined": "signup join date",
    "opened": "opened date",
    "location": "city region country state address",
    "nationwide": "country",
    "tier": "tier level",
    "purchase": "sale sold transaction order",
    "bought": "sale sold transaction order",
    "margin": "price cost",
    "item": "product sku",
    "merchandise": "product",
    "vendor": "supplier seller",
    "merchant": "seller",
}

OLIST_SYNONYMS: dict[str, str] = dict(DEFAULT_SYNONYMS)  # the v1 table, for like-for-like runs

# Entity nouns: words that name *the things being counted or listed* without being a table name.
# word -> singular head noun; the head noun resolves to the table whose name ends with it
# (``customer`` -> ``customers``). Person words are the ones the doc calls "customers as people".
ENTITY_ALIASES: dict[str, str] = {
    **dict.fromkeys(
        (
            "people",
            "person",
            "persons",
            "buyer",
            "buyers",
            "shopper",
            "shoppers",
            "client",
            "clients",
            "consumer",
            "consumers",
            "purchaser",
            "purchasers",
            "patron",
            "patrons",
            "user",
            "users",
        ),
        "customer",
    ),
    **dict.fromkeys(
        (
            "cashier",
            "cashiers",
            "clerk",
            "clerks",
            "associate",
            "associates",
            "manager",
            "managers",
        ),
        "employee",
    ),
    **dict.fromkeys(("merchant", "merchants", "vendor", "vendors"), "seller"),
}
# Questions that count / list the entity itself want its stable person/entity identifier.
_ENTITY_COUNT_CUES = frozenset(
    {
        "unique",
        "distinct",
        "active",
        "repeat",
        "returning",
        "cohort",
        "retention",
        "retained",
        "churn",
        "people",
        "person",
        "persons",
        "many",
        "number",
        "count",
        "new",
    }
)
_ENTITY_ID_WORDS = frozenset({"unique", "person", "people", "stable"})

_TIME_WORDS = frozenset(
    {
        "month",
        "quarter",
        "year",
        "week",
        "day",
        "daily",
        "monthly",
        "yearly",
        "weekly",
        "quarterly",
        "annual",
        "annually",
        "date",
        "when",
        "trend",
        "since",
        "until",
        "timeline",
        "hour",
        "hourly",
        "weekday",
        "weekend",
        "recent",
        "recently",
        "yesterday",
        "today",
    }
)
_MONTHS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
_QUARTER = re.compile(r"\bq[1-4]\b", re.IGNORECASE)
_RELATIVE = re.compile(
    r"\b(?:last|past|previous|prior|this|next|current)\s+(?:\d+\s+)?"
    r"(?:day|week|month|quarter|year)s?\b",
    re.IGNORECASE,
)
_QUOTED = re.compile(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'")
_SNAKE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+(?:\.[A-Za-z][A-Za-z0-9_]*)?\b"
    r"|\b[A-Za-z][A-Za-z0-9]*\.[A-Za-z][A-Za-z0-9_]*\b"
)
_EVENT_CUES = frozenset(
    {
        "purchase",
        "placed",
        "created",
        "creation",
        "sold",
        "sale",
        "order",
        "opened",
        "hired",
        "signup",
        "registered",
        "event",
        "transaction",
        "booked",
        "recorded",
        "start",
    }
)
_SECONDARY_CUES = frozenset(
    {
        "estimated",
        "expected",
        "updated",
        "modified",
        "approved",
        "answer",
        "limit",
    }
)


class QueryPlan(BaseModel):
    """What the question says, analysed once: weighted terms, pins, literals and time cue."""

    terms: dict[str, float] = Field(default_factory=dict)  # stemmed term -> weight
    pinned_tables: list[str] = Field(default_factory=list)
    pinned_columns: list[str] = Field(default_factory=list)  # "table.column" or bare column
    literals: list[str] = Field(default_factory=list)  # quoted non-identifier strings
    time_cue: float = 0.0  # 0, 0.6 (words) or 1.0 (numbers, dates, quarters, relative spans)


def _phrase(text: str) -> tuple[str, ...]:
    return tuple(tokenize(text, keep_stopwords=True))


def _contains(seq: Sequence[str], sub: Sequence[str]) -> bool:
    n = len(sub)
    return bool(n) and any(tuple(seq[i : i + n]) == tuple(sub) for i in range(len(seq) - n + 1))


def analyse_query(
    question: str,
    *,
    synonyms: Mapping[str, str],
    tables: Mapping[str, Sequence[str]],
) -> QueryPlan:
    """Turn a question into a :class:`QueryPlan` (``tables``: table -> column names)."""
    low_tables = {t.lower(): t for t in tables}
    col_owner: dict[str, list[str]] = defaultdict(list)
    for t, cols in tables.items():
        for c in cols:
            col_owner[c.lower()].append(t)

    plan = QueryPlan()
    consumed: list[str] = []
    candidates: list[tuple[str, bool]] = []  # (text, quoted)
    for m in _QUOTED.finditer(question):
        candidates.append((next(g for g in m.groups() if g is not None), True))
    candidates += [(m.group(0), False) for m in _SNAKE.finditer(question)]
    for text, quoted in candidates:
        key = text.strip().lower()
        qual = key.split(".", 1)
        if key in low_tables:
            plan.pinned_tables.append(low_tables[key])
        elif len(qual) == 2 and qual[0] in low_tables and qual[1] in col_owner:
            plan.pinned_columns.append(f"{low_tables[qual[0]]}.{qual[1]}")
        elif key in col_owner:
            plan.pinned_columns.extend(f"{t}.{key}" for t in col_owner[key])
        elif quoted:
            plan.literals.append(text.strip())
            continue
        else:
            continue
        consumed.append(text)
    plan.pinned_tables = sorted(set(plan.pinned_tables))
    plan.pinned_columns = sorted(set(plan.pinned_columns))

    scrubbed = question
    for text, quoted in candidates:
        if quoted or text in consumed:
            scrubbed = scrubbed.replace(text, " ")
    # quoted identifiers are consumed; quoted literals contribute their tokens, boosted.
    q_tokens = [t for t in tokenize(scrubbed) if t not in QUERY_NOISE]
    terms: dict[str, float] = {}
    for t in q_tokens:
        if not t.isdigit():
            terms[t] = 1.0
    for lit in plan.literals:
        for t in tokenize(lit):
            terms[t] = max(terms.get(t, 0.0), QUOTED_VALUE_WEIGHT)

    all_tokens = _phrase(scrubbed)
    for phrase, expansion in synonyms.items():
        pt = _phrase(phrase)
        if pt and _contains(all_tokens, pt):
            for t in tokenize(expansion):
                if t not in QUERY_NOISE:
                    terms[t] = max(terms.get(t, 0.0), SYNONYM_WEIGHT)
    plan.terms = terms

    words = {w.lower() for w in re.findall(r"[A-Za-z]+", scrubbed)}
    explicit = (
        _YEAR.search(scrubbed)
        or _ISO_DATE.search(scrubbed)
        or _QUARTER.search(scrubbed)
        or _RELATIVE.search(scrubbed)
        or (words & _MONTHS - {"may", "mar"})  # "may"/"mar" are ordinary words
    )
    if explicit:
        plan.time_cue = 1.0
    elif {stem(w) for w in words} & {stem(w) for w in _TIME_WORDS}:
        plan.time_cue = 0.6
    return plan


# ---------------------------------------------------------------------------------------------
# Structural profiles (no database): enough for relationships and key-ness
# ---------------------------------------------------------------------------------------------


def structural_profiles(
    descriptions: CatalogDescriptions,
    samples: Mapping[str, Sequence[Any]] | None = None,
    *,
    row_count: int = 10_000,
    catalog: SchemaCatalog | None = None,
) -> list[TableProfile]:
    """``TableProfile`` objects derived from the descriptions catalog, without reading data.

    A single-column primary key gets ``distinct_ratio`` 1.0; parts of a composite key and foreign
    keys 0.4 (many rows per key); other columns 0.5. ``samples`` (``"table.column"`` -> values)
    stand in for ``top_values`` of a real profile. These are *declared*, not measured, statistics:
    they make relationship cardinalities (``one_to_many`` ...) follow the declared keys.
    """
    samples = samples or {}
    out: list[TableProfile] = []
    names = list(descriptions.tables) if catalog is None else catalog.table_names
    for name in sorted(names):
        td: TableDesc = descriptions.tables.get(name) or descriptions.tables.get(
            name.lower(), TableDesc()
        )
        cols = list(td.columns) if catalog is None else (catalog.columns(name) or [])
        fk_cols = {c for fk in td.foreign_keys for c in fk.columns}
        stats: list[ColumnStats] = []
        for cn in cols:
            cd = td.columns.get(cn)
            dtype = cd.type if cd else ""
            single_pk = td.primary_key == [cn]
            ratio = 1.0 if single_pk else 0.4 if (cn in td.primary_key or cn in fk_cols) else 0.5
            vals = list(samples.get(f"{name}.{cn}", ()))
            if vals:
                ratio = min(ratio, 0.01)
            share = 1.0 / len(vals) if vals else 0.0
            stats.append(
                ColumnStats(
                    name=cn,
                    data_type=dtype,
                    type_class=classify_type(dtype),
                    null_count=0,
                    null_rate=0.0,
                    distinct_estimate=max(2, round(ratio * row_count)),
                    distinct_is_exact=True,
                    distinct_ratio=ratio,
                    top_values=[ValueCount(value=v, count=0, share=share) for v in vals],
                )
            )
        out.append(
            TableProfile(
                table=name,
                row_count=row_count,
                sample_rows=row_count,
                sampled=False,
                schema_fingerprint="structural",
                created_at="1970-01-01T00:00:00Z",
                columns=stats,
                notes=["structural profile derived from descriptions, no data read"],
            )
        )
    return out


def load_value_samples(path: Path | str) -> dict[str, list[Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------------------------


class _C:
    __slots__ = ("description", "is_fk", "is_pk", "name", "table", "type", "type_class", "values")

    def __init__(
        self,
        table: str,
        name: str,
        type_: str,
        description: str,
        type_class: str,
        is_pk: bool,
        is_fk: bool,
        values: list[str],
    ) -> None:
        self.table = table
        self.name = name
        self.type = type_
        self.description = description
        self.type_class = type_class
        self.is_pk = is_pk
        self.is_fk = is_fk
        self.values = values

    @property
    def ref(self) -> str:
        return f"{self.table}.{self.name}"


RetrieverFactory = Callable[[Sequence[Sequence[str]]], Retriever]


def _bm25_factory(docs: Sequence[Sequence[str]]) -> Retriever:
    return BM25(docs)


def _name_tokens(name: str) -> list[str]:
    return [stem(p) for p in split_identifier(name)]


class _Field:
    """One BM25 field with a per-term score cache (``score(term)`` -> one value per document)."""

    def __init__(self, docs: Sequence[Sequence[str]], factory: RetrieverFactory) -> None:
        self._r = factory(docs)
        self._cache: dict[str, list[float]] = {}

    def term(self, term: str) -> list[float]:
        got = self._cache.get(term)
        if got is None:
            got = self._r.score({term: 1.0})
            self._cache[term] = got
        return got


class EdgeInfo(BaseModel):
    """Best relationship between two tables, oriented as the discovery reported it."""

    candidate: JoinCandidate
    cost: float


def edge_cost(c: JoinCandidate) -> float:
    return -math.log(max(c.confidence, 1e-3)) + SOURCE_PENALTY[c.source] + HOP_COST


class SchemaIndexV2:
    """Fielded BM25 over a schema plus profile signals and the relationship graph."""

    def __init__(
        self,
        descriptions: CatalogDescriptions,
        profiles: Sequence[TableProfile] | None = None,
        relationships: Relationships | None = None,
        *,
        catalog: SchemaCatalog | None = None,
        retriever_factory: RetrieverFactory = _bm25_factory,
        value_samples: Mapping[str, Sequence[Any]] | None = None,
    ) -> None:
        self.descriptions = descriptions
        self.measured = profiles is not None  # False: structural profile, declared not measured
        if profiles is None:
            profiles = structural_profiles(descriptions, value_samples, catalog=catalog)
        self.profiles = {p.table.lower(): p for p in profiles}
        self.tables: dict[str, list[_C]] = {}
        self.table_desc: dict[str, str] = {}
        self._build(descriptions, catalog)
        if relationships is None:
            relationships = discover_relationships(
                list(profiles),
                descriptions,
                now=datetime(1970, 1, 1, tzinfo=UTC),
            )
        self.relationships = relationships
        self.names = sorted(self.tables)
        self._pos = {n: i for i, n in enumerate(self.names)}
        self.cols: list[_C] = [c for n in self.names for c in self.tables[n]]
        self._f_tname = _Field([_name_tokens(n) for n in self.names], retriever_factory)
        self._f_tdesc = _Field(
            [tokenize(self.table_desc[n]) for n in self.names], retriever_factory
        )
        self._f_cname = _Field([_name_tokens(c.name) for c in self.cols], retriever_factory)
        self._f_cdesc = _Field([tokenize(c.description) for c in self.cols], retriever_factory)
        self._f_cval = _Field(
            [[t for v in c.values for t in tokenize(v)] for c in self.cols], retriever_factory
        )
        self.edges: dict[str, dict[str, EdgeInfo]] = {n: {} for n in self.names}
        self._build_graph()

    # -- construction ---------------------------------------------------------------------

    def _build(self, d: CatalogDescriptions, catalog: SchemaCatalog | None) -> None:
        names = list(d.tables) if catalog is None else catalog.table_names
        for name in names:
            td = d.tables.get(name) or d.tables.get(name.lower()) or TableDesc()
            prof = self.profiles.get(name.lower())
            col_names = list(td.columns) if catalog is None else (catalog.columns(name) or [])
            if catalog is None and prof is not None:
                col_names += [c.name for c in prof.columns if c.name not in td.columns]
            fk_cols = {c for fk in td.foreign_keys for c in fk.columns}
            cols: list[_C] = []
            for cn in col_names:
                cd = td.columns.get(cn)
                stats = prof.column(cn) if prof else None
                dtype = (cd.type if cd and cd.type else stats.data_type if stats else "") or ""
                tclass = stats.type_class if stats else classify_type(dtype)
                values = [str(v.value) for v in stats.top_values] if stats else []
                cols.append(
                    _C(
                        name,
                        cn,
                        dtype,
                        cd.description if cd else "",
                        tclass,
                        cn in td.primary_key,
                        cn in fk_cols,
                        values,
                    )
                )
            self.tables[name] = cols
            self.table_desc[name] = td.description

    def _build_graph(self) -> None:
        by_pair: dict[tuple[str, str], list[JoinCandidate]] = defaultdict(list)
        for c in self.relationships.candidates:
            a, b = self._canon(c.left_table), self._canon(c.right_table)
            if a is None or b is None or a == b:
                continue
            by_pair[(a, b) if a < b else (b, a)].append(c)
        for (a, b), cands in by_pair.items():
            best = min(cands, key=lambda c: (edge_cost(c), c.left_columns, c.right_columns))
            info = EdgeInfo(candidate=best, cost=edge_cost(best))
            self.edges[a][b] = info
            self.edges[b][a] = info
        self._pair_candidates = by_pair

    def _canon(self, table: str) -> str | None:
        low = table.lower()
        return next((n for n in self.names if n.lower() == low), None)

    # -- relationship helpers ---------------------------------------------------------------

    def candidates_between(self, a: str, b: str) -> list[JoinCandidate]:
        return list(self._pair_candidates.get((a, b) if a < b else (b, a), []))

    def distances(
        self, sources: Iterable[str], *, min_conf: float, max_hops: int
    ) -> dict[str, tuple[int, float]]:
        """Fewest hops and the confidence of the best such path from any of ``sources``."""
        best: dict[str, tuple[int, float]] = {s: (0, 1.0) for s in sources}
        frontier = sorted(best)
        for hop in range(1, max_hops + 1):
            nxt: dict[str, float] = {}
            for t in frontier:
                conf_t = best[t][1]
                for n, e in self.edges[t].items():
                    if n in best or e.candidate.confidence < min_conf:
                        continue
                    nxt[n] = max(nxt.get(n, 0.0), conf_t * e.candidate.confidence)
            for n, c in nxt.items():
                best[n] = (hop, c)
            frontier = sorted(nxt)
        return best

    def shortest_path(
        self, a: str, b: str, *, min_conf: float, max_hops: int, max_cost: float
    ) -> tuple[list[str], float] | None:
        """Cheapest path ``a ... b`` (Dijkstra on edge cost; ties by table name)."""
        heap: list[tuple[float, list[str]]] = [(0.0, [a])]
        done: dict[str, float] = {}
        while heap:
            cost, path = heapq.heappop(heap)
            node = path[-1]
            if node == b:
                return path, cost
            if node in done or cost > max_cost:
                continue
            done[node] = cost
            if len(path) - 1 >= max_hops:
                continue
            for n in sorted(self.edges[node]):
                e = self.edges[node][n]
                if n in path or e.candidate.confidence < min_conf:
                    continue
                heapq.heappush(heap, (cost + e.cost, [*path, n]))
        return None

    # -- evidence ---------------------------------------------------------------------------

    def column_evidence(self, term: str) -> list[tuple[float, float, float]]:
        """Per column (in ``self.cols`` order): (name, description, value) BM25 for ``term``."""
        return list(
            zip(
                self._f_cname.term(term),
                self._f_cdesc.term(term),
                self._f_cval.term(term),
                strict=True,
            )
        )

    def table_name_score(self, term: str, table: str) -> float:
        return self._f_tname.term(term)[self._pos[table]]

    def table_desc_score(self, term: str, table: str) -> float:
        return self._f_tdesc.term(term)[self._pos[table]]


# ---------------------------------------------------------------------------------------------
# Linker
# ---------------------------------------------------------------------------------------------


class SliceV2(SchemaSlice):
    """A ``SchemaSlice`` plus the caveats the SQL writer should see (rendered at the end)."""

    warnings: list[str] = Field(default_factory=list)
    ambiguous_terms: list[str] = Field(default_factory=list)

    def render(self, *, max_table_desc: int = 220, max_column_desc: int = 120) -> str:
        text = super().render(max_table_desc=max_table_desc, max_column_desc=max_column_desc)
        if not self.warnings:
            return text
        return "\n".join([text, "-- Join cautions:", *(f"--   {w}" for w in self.warnings)])


class _Eval:
    """All per-question intermediate scores (kept for the reason strings and tests)."""

    def __init__(self) -> None:
        self.ev: dict[str, dict[str, float]] = {}  # table -> term -> evidence
        self.tpart: dict[str, dict[str, float]] = {}  # ... from table name / description
        self.cpart: dict[str, dict[str, float]] = {}  # ... from the best column
        self.named: set[str] = set()  # terms that hit a table *name* (not generic: they name it)
        self.col_score: dict[str, float] = {}  # "table.col" -> score
        self.col_why: dict[str, set[str]] = defaultdict(set)  # why a column must stay
        self.ambiguous: list[str] = []


class SchemaLinkerV2:
    """Same ``link(question) -> SchemaSlice`` contract as v1's ``SchemaLinker``."""

    def __init__(
        self,
        index: SchemaIndexV2,
        config: V2Config | None = None,
        synonyms: Mapping[str, str] | None = None,
        semantic: SemanticLayer | None = None,
        hybrid: SchemaVectorRanker | None = None,
    ) -> None:
        self.index = index
        self.hybrid = hybrid  # None: keyword evidence only, the default
        self.config = config or V2Config()
        self._synonyms = dict(GENERIC_SYNONYMS if synonyms is None else synonyms)
        self.semantic = semantic
        self._metric_terms: dict[str, set[str]] = {}
        if semantic is not None:
            known = {t.lower() for t in index.names}
            for m in semantic.metrics.values():
                if not set(map(str.lower, m.tables)) <= known:
                    continue  # a metric of another schema
                words = [m.name.replace("_", " "), *m.aliases]
                self._metric_terms[m.name] = {
                    t for w in words for t in tokenize(w) if t not in QUERY_NOISE
                }
        self._forced: dict[str, str] = {}

    # -- public API (v1-compatible) -----------------------------------------------------------

    def link(self, question: str, config: LinkerConfig | V2Config | None = None) -> SliceV2:
        cfg = self._resolve(config)
        idx = self.index
        plan = analyse_query(
            question,
            synonyms=self._synonyms,
            tables={n: [c.name for c in idx.tables[n]] for n in idx.names},
        )
        ev = self._evidence(plan, cfg)
        seeds, scores, gains = self._select(plan, ev, cfg)
        self._forced = {}
        reasons: dict[str, str] = {}
        if self.hybrid is not None:
            for n in self._hybrid_tables(question, seeds, scores, cfg):
                seeds.append(n)
                gains[n] = 0.0
                reasons[n] = "hybrid: vector similarity"
        if seeds or cfg.use_entities or cfg.use_metrics:
            extra = self._augment(question, plan, ev, seeds, scores, cfg)
            for n, why in extra.items():
                if n not in seeds:
                    seeds.append(n)
                    gains[n] = 0.0
                    reasons[n] = why
        if not seeds:
            return SliceV2(question=question)
        self._reasons = reasons
        bridges, paths, notes = self._expand(seeds, cfg)
        names = [*seeds, *bridges]
        joins, warnings = self._joins(names, paths)
        warnings = [*notes, *warnings]
        tables = self._columns(names, set(seeds), plan, ev, joins, scores, gains, cfg)
        return SliceV2(
            question=question,
            tables=tables,
            joins=[j for j, _c in joins],
            warnings=warnings,
            ambiguous_terms=ev.ambiguous,
        )

    def link_many(self, sub_questions: Sequence[str]) -> list[SchemaSlice]:
        return [self.link(q) for q in sub_questions]

    def _hybrid_tables(
        self, question: str, seeds: list[str], scores: dict[str, float], cfg: V2Config
    ) -> list[str]:
        """Tables the vector side adds to the keyword seeds: reciprocal-rank fusion of the
        keyword ranking (seeds first, then every other table with evidence) and the vector
        ranking; fused winners that are not seeds yet fill the seed slots left up to k_tables."""
        assert self.hybrid is not None
        idx = self.index
        room = cfg.k_tables - len(seeds)
        if room <= 0:
            return []
        docs = {
            n: f"table {n}: {idx.table_desc[n]} columns: "
            + ", ".join(c.name for c in idx.tables[n])
            for n in idx.names
        }
        vector = self.hybrid.rank("table", docs, question)
        if not vector:
            return []
        rest = sorted(
            (n for n in idx.names if n not in seeds and scores.get(n, 0.0) > 0),
            key=lambda n: (-scores[n], n),
        )
        c = self.hybrid.config
        fused = reciprocal_rank_fusion(
            [[*seeds, *rest], vector], k=c.rrf_k, weights=[c.keyword_weight, c.vector_weight]
        )
        top = [n for n, _s in fused[: cfg.k_tables]]
        return [n for n in top if n not in seeds][:room]

    # -- config -----------------------------------------------------------------------------

    def _resolve(self, config: LinkerConfig | V2Config | None) -> V2Config:
        if config is None:
            return self.config
        if isinstance(config, V2Config):
            return config
        return self.config.model_copy(
            update={
                "k_tables": config.k_tables,
                "k_columns": config.k_columns,
            }
        )

    # -- 1. evidence ------------------------------------------------------------------------

    def _evidence(self, plan: QueryPlan, cfg: V2Config) -> _Eval:
        idx = self.index
        out = _Eval()
        out.ev = {n: {} for n in idx.names}
        out.tpart = {n: {} for n in idx.names}
        out.cpart = {n: {} for n in idx.names}
        col_ev: dict[str, dict[str, float]] = defaultdict(dict)  # col ref -> term -> evidence
        tab_ev: dict[str, dict[str, float]] = defaultdict(dict)  # same, as seen by the table
        full_name = {
            n: sum(1 for t in set(_name_tokens(n)) if plan.terms.get(t, 0.0) >= 1.0)
            / max(len(set(_name_tokens(n))), 1)
            for n in idx.names
        }  # share of the table's name words that the question itself uses
        for term in sorted(plan.terms):
            w = plan.terms[term]
            for c, (cn, cd, cv) in zip(idx.cols, idx.column_evidence(term), strict=True):
                s = W_COL_NAME * cn + W_COL_DESC * cd + W_COL_VALUE * cv
                if s > _EPS:
                    col_ev[c.ref][term] = w * s
                    # a foreign-key column is join plumbing: for the *table* it counts less
                    # (its name and description mostly name the parent table)
                    tab_ev[c.ref][term] = w * s * (FK_NAME_FACTOR if c.is_fk else 1.0)
                    if cv > VALUE_FILTER_MIN:  # the question names a stored value: a filter column
                        out.col_why[c.ref].add("value")
            for n in idx.names:
                tn = (
                    w
                    * TABLE_NAME_BOOST
                    * W_TABLE_NAME
                    * full_name[n]
                    * idx.table_name_score(term, n)
                )
                td = w * W_TABLE_DESC * idx.table_desc_score(term, n)
                best_col = max((tab_ev[c.ref].get(term, 0.0) for c in idx.tables[n]), default=0.0)
                if tn > _EPS:
                    out.named.add(term)
                if max(tn, td) > _EPS:
                    out.tpart[n][term] = max(tn, td)
                if best_col > _EPS:
                    out.cpart[n][term] = best_col
                e = max(tn, td, best_col)
                if e > _EPS:
                    out.ev[n][term] = e
        # time cue: a pseudo-term scored by the best date column of each table (event-like
        # names preferred); the other date columns only count through their own words
        if plan.time_cue > 0:
            best_date: dict[str, tuple[float, str]] = {}
            for c in idx.cols:
                if c.type_class != "date":
                    continue
                toks = set(_name_tokens(c.name)) | set(tokenize(c.description))
                bonus = 1.0 + 0.5 * bool(toks & {stem(x) for x in _EVENT_CUES})
                bonus -= 0.4 * bool(toks & {stem(x) for x in _SECONDARY_CUES})
                s = TIME_BONUS * plan.time_cue * max(bonus, 0.3)
                if c.table not in best_date or s > best_date[c.table][0]:
                    best_date[c.table] = (s, c.ref)
            for table, (s, ref) in best_date.items():
                col_ev[ref]["<time>"] = s
                out.ev[table]["<time>"] = s
        # pins: an identifier quoted or written in snake_case that names a table / column
        for t in plan.pinned_tables:
            out.ev[t]["<pin>"] = out.ev[t].get("<pin>", 0.0) + PIN_BONUS
        for ref in plan.pinned_columns:
            t = ref.split(".", 1)[0]
            col_ev[ref]["<pin>"] = PIN_BONUS
            out.ev[t]["<pin>"] = max(out.ev[t].get("<pin>", 0.0), PIN_BONUS)
            out.col_why[ref].add("pinned")
        out.col_score = {ref: sum(m.values()) for ref, m in col_ev.items()}
        self._col_ev = col_ev
        self._disambiguate(plan, out, cfg)
        return out

    def _disambiguate(self, plan: QueryPlan, out: _Eval, cfg: V2Config) -> None:
        """Damp the tables a term matches only because the word is generic (state, city...)."""
        idx = self.index
        ambiguous: list[str] = []
        for term in sorted(plan.terms):
            if term in out.named:
                continue  # the word names a table: not generic
            vals = {n: out.cpart[n][term] for n in idx.names if term in out.cpart[n]}
            if len(vals) < 2:
                continue
            top = max(vals.values())
            near = [n for n, v in vals.items() if v >= 0.6 * top]
            if len(near) >= 2:
                ambiguous.append(term)
        if not ambiguous:
            return
        out.ambiguous = ambiguous
        amb = set(ambiguous)
        base = {n: sum(v for t, v in out.ev[n].items() if t not in amb) for n in idx.names}
        best = max(base.values(), default=0.0)
        if best <= _EPS:
            return  # nothing unambiguous to anchor on
        anchors = [
            n for n in sorted(idx.names, key=lambda x: (-base[x], x)) if base[n] >= 0.5 * best
        ]
        anchors = anchors[:2]
        dist = idx.distances(anchors, min_conf=cfg.min_edge_confidence, max_hops=2)
        for n in idx.names:
            hop_conf = dist.get(n)
            if hop_conf is None:
                factor = cfg.ambiguity_damp
            else:
                hops, conf = hop_conf
                factor = 1.0 if hops == 0 else (1.0 if conf >= 0.8 else 0.8) if hops == 1 else 0.6
            if factor >= 1.0:
                continue
            for t in ambiguous:
                if t in out.cpart[n]:
                    out.cpart[n][t] *= factor
                    out.ev[n][t] = max(out.tpart[n].get(t, 0.0), out.cpart[n][t])
            for c in idx.tables[n]:
                m = self._col_ev.get(c.ref)
                if m:
                    for t in ambiguous:
                        if t in m:
                            m[t] *= factor
                    out.col_score[c.ref] = sum(m.values())

    # -- 2. seed selection --------------------------------------------------------------------

    def _select(
        self, plan: QueryPlan, out: _Eval, cfg: V2Config
    ) -> tuple[list[str], dict[str, float], dict[str, float]]:
        idx = self.index
        weight = {t: 1.0 for t in {t for e in out.ev.values() for t in e}}  # ev has the weights
        total = {n: sum(weight[t] * v for t, v in out.ev[n].items()) for n in idx.names}
        picked: list[str] = []
        covered: dict[str, float] = defaultdict(float)
        gains: dict[str, float] = {}
        # a table must explain at least ``min_gain_frac`` of what one typical term is worth
        peaks = [weight[t] * max(out.ev[n].get(t, 0.0) for n in idx.names) for t in weight]
        floor = cfg.min_gain_frac * (sum(peaks) / len(peaks)) if peaks else 0.0
        remaining = [n for n in idx.names if total[n] > _EPS]
        while remaining and len(picked) < cfg.k_tables:

            def gain(n: str) -> float:
                return sum(weight[t] * max(0.0, v - covered[t]) for t, v in out.ev[n].items())

            best = max(remaining, key=lambda n: (gain(n) + 1e-9 * total[n], -idx.names.index(n)))
            g = gain(best)
            if g <= _EPS or (picked and g < floor):
                break
            picked.append(best)
            gains[best] = g
            remaining.remove(best)
            for t, v in out.ev[best].items():
                covered[t] = max(covered[t], v)
        return picked, total, gains

    # -- 2b. recall layers: entities, metrics, low-signal widening ---------------------------------

    def _entity_tables(self, question: str) -> dict[str, str]:
        """Tables the question names as an entity set: ``customers``, ``order items``, aliases
        (``people``, ``shoppers`` -> customers; ``cashiers`` -> employees). Only plural names
        count (a singular noun is usually a modifier: "the customer state")."""
        words = re.findall(r"[a-z]+", question.lower())
        out: dict[str, str] = {}
        for n in self.index.names:
            parts = split_identifier(n)
            if not parts or not parts[-1].endswith("s") or parts[-1].endswith("ss"):
                continue
            if _contains(words, parts):
                out[n] = f"entity: the question names {' '.join(parts)}"
        for w in words:
            head = ENTITY_ALIASES.get(w)
            if head is None:
                continue
            hits = [
                n
                for n in self.index.names
                if (p := split_identifier(n)) and stem(p[-1]) == stem(head) and p[-1].endswith("s")
            ]
            if len(hits) == 1:
                out.setdefault(hits[0], f"entity: '{w}' means {head}")
        return out

    def _metric_columns(self, m: MetricDef) -> list[str]:
        """``table.column`` references of a metric's expression and filters (aliases from joins)."""
        idx = self.index
        text = " ".join([*m.joins])
        alias: dict[str, str] = {}
        for t in m.tables:
            hit = re.search(rf"\b{re.escape(t)}\s+(?!JOIN\b|ON\b)(\w+)", text, re.IGNORECASE)
            if hit:
                alias[hit.group(1).lower()] = t
        alias.update({t.lower(): t for t in m.tables})
        out: list[str] = []
        for a, c in re.findall(
            r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", " ".join([m.expression, *m.filters])
        ):
            t = alias.get(a.lower())
            if (
                t
                and t in idx.tables
                and any(col.name.lower() == c.lower() for col in idx.tables[t])
            ):
                out.append(f"{t}.{c.lower()}")
        return out

    def _augment(
        self,
        question: str,
        plan: QueryPlan,
        ev: _Eval,
        seeds: list[str],
        scores: dict[str, float],
        cfg: V2Config,
    ) -> dict[str, str]:
        """Extra seed tables (with a reason) from the entity and metric layers.

        1. **Entities**: a plural table name or a person/role noun in the question seeds that
           table even when other tables already explain its words (``customers`` next to
           ``order_delivered_customer_date``). When the question counts or lists those people
           ("unique", "active", "repeat", "cohort"), the table's stable identifier column is kept.
        2. **Metrics**: metrics the question names (aliases) seed their tables and keep the columns
           of their expression and filters. An ambiguity-flagged term seeds its default
           interpretation, and *every* candidate interpretation in low-signal questions.
        3. **Low signal**: with few core terms or a small top-2 margin, the metrics whose
           names/aliases share the most terms with the question seed their tables; with no metric
           match the confident relationship neighbours of the top table (with their own evidence).
        """
        idx = self.index
        extra: dict[str, str] = {}
        budget = cfg.max_extra_tables

        def add(table: str, why: str) -> None:
            if table in seeds or table in extra or table not in idx.tables:
                return
            if len(extra) < budget:
                extra[table] = why

        words = set(re.findall(r"[a-z]+", question.lower()))
        if cfg.use_entities:
            ents = self._entity_tables(question)
            for n, why in ents.items():
                add(n, why)
            cue = {stem(w) for w in words} & {stem(c) for c in _ENTITY_COUNT_CUES}
            if cue:
                mentioned = set(ents) | {
                    n
                    for n in seeds
                    if any(plan.terms.get(stem(p), 0.0) >= 1.0 for p in split_identifier(n))
                }
                for n in mentioned:
                    for c in idx.tables[n]:
                        toks = set(tokenize(c.description)) | set(_name_tokens(c.name))
                        if (
                            not c.is_pk
                            and not c.is_fk
                            and toks & {stem(x) for x in _ENTITY_ID_WORDS}
                        ):
                            self._forced[c.ref] = "entity identifier"
        sem = self.semantic
        if not (cfg.use_metrics and sem is not None):
            return extra
        core = [t for t, w in plan.terms.items() if w >= 1.0]
        ranked = sorted(scores.values(), reverse=True)
        small_margin = (
            len(ranked) >= 2
            and ranked[0] > 0
            and ranked[1] >= (1.0 - cfg.low_signal_margin) * ranked[0]
        )
        low = cfg.widen_low_signal and (len(core) <= cfg.low_signal_terms or small_margin)

        def take(m: MetricDef, why: str, columns: bool = True) -> None:
            for t in m.tables:
                add(next((n for n in idx.names if n.lower() == t.lower()), t), why)
            if columns:
                for ref in self._metric_columns(m):
                    self._forced.setdefault(ref, f"metric {m.name}")

        explicit = sem.resolve_metrics(question)
        for m in explicit:
            take(m, f"metric {m.name}")
        for amb in sem.ambiguity(question):
            names = [c.name for c in amb.candidates]
            pick = amb.default if amb.default in names else names[0]
            for m in amb.candidates:
                if m.name == pick:
                    take(m, f"metric {m.name} (default for '{amb.term}')")
                elif low:
                    take(m, f"metric {m.name} (candidate for ambiguous '{amb.term}')", False)
        if low and not explicit:
            stems = set(core)
            overlap = {n: len(stems & t) for n, t in self._metric_terms.items()}
            best = max(overlap.values(), default=0)
            if best > 0:
                for n, o in sorted(overlap.items()):
                    if o == best:
                        take(sem.get(n), f"low signal: metric {n} shares terms with the question")
            elif seeds:
                top = max(seeds, key=lambda x: (scores.get(x, 0.0), x))
                near = [
                    (sum(ev.ev[n].values()), n)
                    for n, e in idx.edges[top].items()
                    if e.candidate.confidence >= 0.8 and n not in seeds
                ]
                for v, n in sorted(near, key=lambda x: (-x[0], x[1]))[:2]:
                    if v > 0:
                        add(n, f"low signal: relationship neighbour of {top}")
        return extra

    # -- 3. relationship expansion --------------------------------------------------------------

    def _expand(
        self, seeds: list[str], cfg: V2Config
    ) -> tuple[list[str], list[list[str]], list[str]]:
        idx = self.index
        notes: list[str] = []
        cap = len(seeds) + cfg.max_bridges
        found: list[tuple[float, str, list[str]]] = []
        for i, a in enumerate(seeds):
            for b in seeds[i + 1 :]:
                res = idx.shortest_path(
                    a,
                    b,
                    min_conf=cfg.min_edge_confidence,
                    max_hops=cfg.max_hops,
                    max_cost=cfg.max_path_cost,
                )
                if res is None:
                    notes.append(
                        f"no confident join path between {a} and {b} within {cfg.max_hops} hops"
                    )
                    continue
                path, cost = res
                found.append((cost, f"{a}|{b}", path))
        found.sort()
        bridges: list[str] = []
        paths: list[list[str]] = []
        present = set(seeds)
        for _cost, _k, path in found:
            mids = [m for m in path[1:-1] if m not in present]
            if (
                len(present) + len(mids) - len(seeds) > cfg.max_bridges
                or len(present) + len(mids) > cap
            ):
                notes.append(f"join path {' -> '.join(path)} dropped: table cap reached")
                continue
            for m in mids:
                bridges.append(m)
                present.add(m)
            paths.append(path)
        return bridges, paths, notes

    # -- 4. joins and fan-out caveats -------------------------------------------------------

    def _joins(
        self, names: list[str], paths: list[list[str]]
    ) -> tuple[list[tuple[JoinHint, JoinCandidate]], list[str]]:
        idx = self.index
        present = set(names)
        chosen: list[JoinCandidate] = []
        used_pairs: set[tuple[str, str]] = set()
        for i, a in enumerate(sorted(present)):
            for b in sorted(present)[i + 1 :]:
                cands = [
                    c
                    for c in idx.candidates_between(a, b)
                    if c.confidence >= self.config.min_edge_confidence
                ]
                cands.sort(key=lambda c: (-c.confidence, edge_cost(c), c.left_columns))
                if not cands:
                    continue
                top = cands[0]
                chosen.append(top)
                used_pairs.add((a, b))
                # a second declared FK between the same tables (manager_id vs store_id)
                chosen += [c for c in cands[1:] if c.source == "declared"]
        order = {n: i for i, n in enumerate(names)}
        chosen.sort(
            key=lambda c: (
                min(order[c.left_table], order[c.right_table]),
                c.left_table,
                c.right_table,
                c.left_columns,
            )
        )
        hints: list[tuple[JoinHint, JoinCandidate]] = []
        for c in chosen:
            for lc, rc in zip(c.left_columns, c.right_columns, strict=True):
                hints.append(
                    (
                        JoinHint(
                            left=f"{c.left_table}.{lc}",
                            right=f"{c.right_table}.{rc}",
                            note=self._join_note(c),
                        ),
                        c,
                    )
                )
        return hints, self._fanout_warnings(chosen)

    @staticmethod
    def _parent_child(c: JoinCandidate) -> tuple[str, str] | None:
        if c.cardinality == "many_to_one":
            return c.right_table, c.left_table
        if c.cardinality == "one_to_many":
            return c.left_table, c.right_table
        return None

    def _join_note(self, c: JoinCandidate) -> str:
        parts = [
            c.source
            if c.source == "declared"
            else f"{c.source.replace('_join', '')} join, not a declared FK (conf {c.confidence:.2f})"  # noqa: E501
        ]
        pc = self._parent_child(c)
        if pc:
            p, ch = pc
            rows = c.avg_rows_per_key_left if c.left_table == ch else c.avg_rows_per_key_right
            avg = f", ~{rows:g} rows per key" if rows and rows > 1 and self.index.measured else ""
            parts.append(f"{p}->{ch} is one-to-many{avg}: aggregate before joining other children")
        elif c.cardinality == "many_to_many":
            parts.append("many-to-many: dedupe or pre-aggregate before joining")
        elif c.cardinality == "one_to_one":
            parts.append("one-to-one")
        for n in c.notes:
            if "sample" not in n:
                parts.append(n)
        if c.source == "soft_join" and c.evidence:
            parts.append(c.evidence[0])
        return "; ".join(parts)

    def _fanout_warnings(self, chosen: list[JoinCandidate]) -> list[str]:
        children: dict[str, set[str]] = defaultdict(set)
        for c in chosen:
            pc = self._parent_child(c)
            if pc:
                children[pc[0]].add(pc[1])
        out = []
        for parent in sorted(children):
            kids = sorted(children[parent])
            if len(kids) >= 2:
                out.append(
                    f"{parent} has several one-to-many children here ({', '.join(kids)}): "
                    f"aggregate each child to the {parent} grain before joining them together, "
                    "otherwise rows multiply and sums inflate"
                )
        for c in chosen:
            if c.fan_out_risk == "high":
                out.append(
                    f"{c.left_table}.{c.left_columns[0]} = {c.right_table}.{c.right_columns[0]} "
                    "is many-to-many: dedupe or pre-aggregate one side first"
                )
        return out

    # -- 5. column pruning ------------------------------------------------------------------------

    def _columns(
        self,
        names: list[str],
        seeds: set[str],
        plan: QueryPlan,
        out: _Eval,
        joins: list[tuple[JoinHint, JoinCandidate]],
        scores: dict[str, float],
        gains: dict[str, float],
        cfg: V2Config,
    ) -> list[SliceTable]:
        idx = self.index
        join_keys: dict[str, set[str]] = defaultdict(set)
        for h, _c in joins:
            for side in (h.left, h.right):
                t, c = side.split(".", 1)
                join_keys[t].add(c)
        # scored candidates over the seeds (bridges contribute keys only)
        cand = sorted(
            (
                (out.col_score.get(c.ref, 0.0), c.ref)
                for n in names
                if n in seeds
                for c in idx.tables[n]
            ),
            key=lambda x: (-x[0], x[1]),
        )
        top = cand[0][0] if cand else 0.0
        per_table: dict[str, int] = defaultdict(int)
        kept: set[str] = set()
        for s, ref in cand:
            if len(kept) >= cfg.k_columns or s <= _EPS or s < cfg.col_rel_score * top:
                continue
            t = ref.split(".", 1)[0]
            if per_table[t] >= cfg.max_columns_per_table:
                continue
            per_table[t] += 1
            kept.add(ref)
        # always: pinned and value-matched columns, then the best time column of the slice
        for n in names:
            for c in idx.tables[n]:
                if (n in seeds and (out.col_why.get(c.ref, set()) & {"pinned", "value"})) or (
                    n in seeds and c.ref in self._forced
                ):
                    kept.add(c.ref)
        if plan.time_cue > 0:
            dates = sorted(
                (
                    (self._col_ev.get(c.ref, {}).get("<time>", 0.0), c.ref)
                    for n in names
                    if n in seeds
                    for c in idx.tables[n]
                ),
                key=lambda x: (-x[0], x[1]),
            )
            if dates and dates[0][0] > _EPS:
                kept.add(dates[0][1])

        tables: list[SliceTable] = []
        for n in names:
            is_seed = n in seeds
            keys = set(join_keys[n])
            if is_seed and cfg.keep_primary_keys:
                keys |= {c.name for c in idx.tables[n] if c.is_pk}
            cols: list[SliceColumn] = []
            for c in idx.tables[n]:
                in_scored = c.ref in kept
                if not in_scored and c.name not in keys:
                    continue
                cols.append(
                    SliceColumn(
                        name=c.name,
                        type=c.type,
                        description=c.description,
                        score=round(out.col_score.get(c.ref, 0.0), 3),
                        is_key=c.name in keys,
                    )
                )
            if not cols and is_seed:  # picked on table-level evidence only: show identifying cols
                cols = [
                    SliceColumn(name=c.name, type=c.type, description=c.description, is_key=True)
                    for c in idx.tables[n]
                    if c.is_pk
                ][:2] or [
                    SliceColumn(name=c.name, type=c.type, description=c.description)
                    for c in idx.tables[n][:2]
                ]
            matched = sorted(out.ev[n], key=lambda t: (-out.ev[n][t], t))[:6]
            tables.append(
                SliceTable(
                    name=n,
                    description=idx.table_desc[n],
                    score=round(scores.get(n, 0.0), 3),
                    reason=(
                        getattr(self, "_reasons", {}).get(n)
                        or f"coverage gain={gains[n]:.2f}; matched: {', '.join(matched)}"
                        if is_seed
                        else "relationship bridge between selected tables"
                    ),
                    columns=cols,
                    bridge=not is_seed,
                )
            )
        return tables


# ---------------------------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------------------------


class Linker(Protocol):
    """What ``evaluate_linking`` and callers need from either linker version."""

    def link(self, question: str, config: LinkerConfig | None = ...) -> SchemaSlice: ...


def make_linker(
    version: Literal["v1", "v2"] = "v1",
    *,
    descriptions: CatalogDescriptions | None = None,
    catalog: SchemaCatalog | None = None,
    profiles: Sequence[TableProfile] | None = None,
    relationships: Relationships | None = None,
    synonyms: Mapping[str, str] | None = None,
    value_samples: Mapping[str, Sequence[Any]] | None = None,
    config: LinkerConfig | V2Config | None = None,
    retriever_factory: RetrieverFactory | None = None,
    semantic: SemanticLayer | None = None,
    hybrid: SchemaVectorRanker | None = None,
) -> SchemaLinker | SchemaLinkerV2:
    """``version="v1"`` -> the BM25 ``SchemaLinker``; ``"v2"`` -> :class:`SchemaLinkerV2`.

    ``descriptions`` defaults to Olist. For v2, ``profiles``/``relationships`` default to the
    structural ones derived from the descriptions (see :func:`structural_profiles`);
    ``synonyms`` default to the generic table (pass ``OLIST_SYNONYMS`` to compare like for like
    with v1's built-in Olist table).
    """
    from dataworker.text2sql.linking import SchemaIndex  # local: keeps the import graph acyclic

    if synonyms is None and descriptions is None and version == "v2":
        synonyms = {**GENERIC_SYNONYMS, **OLIST_SYNONYMS}  # Olist default: like-for-like with v1
    d = descriptions or CatalogDescriptions.olist()
    if version == "v1":
        if isinstance(config, V2Config):
            raise ValueError("a V2Config cannot configure the v1 linker")
        return SchemaLinker(SchemaIndex(d, catalog), config, synonyms, hybrid)
    if version != "v2":
        raise ValueError(f"unknown linker version: {version!r}")
    if isinstance(config, LinkerConfig):
        config = V2Config(k_tables=config.k_tables, k_columns=config.k_columns)
    index = SchemaIndexV2(
        d,
        profiles,
        relationships,
        catalog=catalog,
        retriever_factory=retriever_factory or _bm25_factory,
        value_samples=value_samples,
    )
    if semantic is None and descriptions is None:
        semantic = default_layer()  # the Olist metric registry; other schemas pass their own
    return SchemaLinkerV2(index, config, synonyms, semantic, hybrid)


__all__ = [
    "ENTITY_ALIASES",
    "GENERIC_SYNONYMS",
    "OLIST_SYNONYMS",
    "Linker",
    "QueryPlan",
    "SchemaIndexV2",
    "SchemaLinkerV2",
    "SliceV2",
    "V2Config",
    "analyse_query",
    "load_value_samples",
    "make_linker",
    "structural_profiles",
]
