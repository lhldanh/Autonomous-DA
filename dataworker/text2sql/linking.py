"""Schema linking (ADA-47/48): pick the tables and columns a sub-question needs.

Pipeline per (sub-)question:

1. ``SchemaIndex`` holds one BM25 document per table and per column. A document is built from
   the split identifier (``order_purchase_timestamp`` -> order purchase timestamp), the type and
   the description/value hints from a ``CatalogDescriptions`` mapping.
2. The question is tokenised and expanded with a small synonym table (revenue -> price,
   payment value, freight value; late -> delivered customer date, estimated delivery date).
3. Tables are ranked (own score plus the best of their columns), the top ``k_tables`` kept.
4. Foreign-key expansion: if two kept tables are only joinable through another table, that
   bridging table is added (bounded).
5. Columns: the global top ``k_columns`` scoring columns of the kept tables, and *always* every
   primary/foreign key column of every kept table, so joins stay expressible.

The result is a ``SchemaSlice`` that renders compactly for a prompt. Everything is lexical and
offline; an embedding retriever could replace the scorer without touching the slice contract.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from dataworker.retrieval.hybrid import reciprocal_rank_fusion
from dataworker.retrieval.schema import SchemaVectorRanker
from dataworker.sql.catalog import SchemaCatalog
from dataworker.text2sql.text import BM25, split_identifier, stem, tokenize

DATA_DIR = Path(__file__).parent / "data"
OLIST_DESCRIPTIONS_PATH = DATA_DIR / "olist_descriptions.json"
NYC_TAXI_DESCRIPTIONS_PATH = DATA_DIR / "nyc_taxi_descriptions.json"

# ---------------------------------------------------------------------------------------------
# Descriptions mapping (``catalog_descriptions``)
# ---------------------------------------------------------------------------------------------


class ColumnDesc(BaseModel):
    type: str = ""
    description: str = ""


class ForeignKeyDesc(BaseModel):
    columns: list[str]
    ref_table: str
    ref_columns: list[str]


class TableDesc(BaseModel):
    description: str = ""
    primary_key: list[str] = Field(default_factory=list)
    columns: dict[str, ColumnDesc] = Field(default_factory=dict)
    foreign_keys: list[ForeignKeyDesc] = Field(default_factory=list)


class SoftJoin(BaseModel):
    """A join that is useful but not a declared foreign key (rendered with a caveat)."""

    left: str  # "table.column"
    right: str
    note: str = ""


class CatalogDescriptions(BaseModel):
    """Human descriptions, value hints and keys for a schema: the ``catalog_descriptions``."""

    dataset: str = ""
    tables: dict[str, TableDesc]
    soft_joins: list[SoftJoin] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path | str) -> CatalogDescriptions:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def olist(cls) -> CatalogDescriptions:
        return cls.load(OLIST_DESCRIPTIONS_PATH)

    @classmethod
    def nyc_taxi(cls) -> CatalogDescriptions:
        return cls.load(NYC_TAXI_DESCRIPTIONS_PATH)


# ---------------------------------------------------------------------------------------------
# Synonyms
# ---------------------------------------------------------------------------------------------

# question term or phrase -> words that name the schema concepts behind it.
DEFAULT_SYNONYMS: dict[str, str] = {
    "revenue": "price payment value freight order status",
    "sales": "price item order status",
    "gmv": "price item",
    "sold": "item price",
    "selling": "item price",
    "income": "price payment value",
    "late": "delivered customer date estimated delivery",
    "delay": "delivered customer date estimated delivery",
    "overdue": "delivered customer date estimated delivery",
    "on time": "delivered customer date estimated delivery",
    "delivery time": "purchase timestamp delivered customer date",
    "delivery": "delivered customer date",
    "delivered": "order status",
    "shipping": "freight value carrier",
    "shipped": "delivered carrier date",
    "freight": "freight value",
    "rating": "review score",
    "rated": "review score",
    "satisfaction": "review score",
    "feedback": "review comment message",
    "complaint": "review comment message score",
    "voucher": "payment type",
    "paid": "payment type value",
    "pay": "payment type",
    "payment method": "payment type",
    "credit card": "payment type",
    "installment": "payment installments",
    "category": "product category name english translation",
    "buyer": "customer",
    "merchant": "seller",
    "vendor": "seller",
    "cancel": "order status",
    "status": "order status",
    "placed": "order purchase timestamp",
    "month": "order purchase timestamp",
    "quarter": "order purchase timestamp",
    "year": "order purchase timestamp",
    "weekday": "order purchase timestamp",
    "trend": "order purchase timestamp",
    "monthly": "order purchase timestamp",
    "yearly": "order purchase timestamp",
    "daily": "order purchase timestamp",
    "weekly": "order purchase timestamp",
    "quarterly": "order purchase timestamp",
    "weight": "product weight",
    "size": "product length height width",
    "dimension": "product length height width",
    "location": "geolocation zip code lat lng",
    "latitude": "geolocation lat",
    "longitude": "geolocation lng",
    "coordinate": "geolocation lat lng",
    "zip": "zip code prefix",
    "state": "state",
    "city": "city",
}
SYNONYM_WEIGHT = 0.6
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")  # "in 2017" implies a purchase-time filter


def _phrase_tokens(text: str) -> tuple[str, ...]:
    return tuple(tokenize(text, keep_stopwords=True))


def build_query(question: str, synonyms: Mapping[str, str] | None = None) -> dict[str, float]:
    """Weighted query terms: question tokens at 1.0, synonym expansions at ``SYNONYM_WEIGHT``."""
    syn = DEFAULT_SYNONYMS if synonyms is None else synonyms
    q_tokens = tokenize(question)
    all_tokens = _phrase_tokens(question)
    query: dict[str, float] = {}
    for t in q_tokens:
        query[t] = 1.0
    if _YEAR.search(question):
        for t in tokenize(DEFAULT_SYNONYMS["year"]):
            query[t] = max(query.get(t, 0.0), SYNONYM_WEIGHT)
    for phrase, expansion in syn.items():
        pt = _phrase_tokens(phrase)
        if not pt or not _contains(all_tokens, pt):
            continue
        for t in tokenize(expansion):
            query[t] = max(query.get(t, 0.0), SYNONYM_WEIGHT)
    return query


def _contains(seq: Sequence[str], sub: Sequence[str]) -> bool:
    n = len(sub)
    return any(tuple(seq[i : i + n]) == tuple(sub) for i in range(len(seq) - n + 1))


# ---------------------------------------------------------------------------------------------
# Slice (output)
# ---------------------------------------------------------------------------------------------


class SliceColumn(BaseModel):
    name: str
    type: str = ""
    description: str = ""
    score: float = 0.0
    is_key: bool = False  # primary/foreign key kept for joins


class SliceTable(BaseModel):
    name: str
    description: str = ""
    score: float = 0.0
    reason: str = ""
    columns: list[SliceColumn] = Field(default_factory=list)
    bridge: bool = False


class JoinHint(BaseModel):
    left: str  # "table.column"
    right: str
    note: str = ""


def _trim(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:. ")
    return cut + "..."


class SchemaSlice(BaseModel):
    """The part of the schema selected for one question, ready to put in a prompt."""

    question: str = ""
    tables: list[SliceTable] = Field(default_factory=list)
    joins: list[JoinHint] = Field(default_factory=list)

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def column_refs(self) -> set[str]:
        return {f"{t.name}.{c.name}" for t in self.tables for c in t.columns}

    def render(self, *, max_table_desc: int = 220, max_column_desc: int = 120) -> str:
        """DDL-like text: one commented ``CREATE TABLE`` per table, then join hints."""
        lines: list[str] = []
        for t in self.tables:
            if t.description:
                lines.append(f"-- {t.name}: {_trim(t.description, max_table_desc)}")
            lines.append(f"CREATE TABLE {t.name} (")
            for i, c in enumerate(t.columns):
                comma = "," if i < len(t.columns) - 1 else ""
                desc = _trim(c.description, max_column_desc)
                tail = f"  -- {desc}" if desc else ""
                lines.append(f"  {c.name} {c.type}{comma}{tail}".rstrip())
            lines.append(");")
        if self.joins:
            lines.append("-- Joins:")
            for j in self.joins:
                note = f"  ({j.note})" if j.note else ""
                lines.append(f"--   {j.left} = {j.right}{note}")
        return "\n".join(lines)


def merge_slices(slices: Iterable[SchemaSlice], question: str = "") -> SchemaSlice:
    """Union of per-sub-question slices (max score per table/column, order by best score)."""
    tables: dict[str, SliceTable] = {}
    joins: dict[tuple[str, str], JoinHint] = {}
    for s in slices:
        for t in s.tables:
            cur = tables.get(t.name)
            if cur is None:
                tables[t.name] = t.model_copy(deep=True)
                continue
            cur.score = max(cur.score, t.score)
            cur.bridge = cur.bridge and t.bridge
            have = {c.name: c for c in cur.columns}
            for c in t.columns:
                if c.name in have:
                    have[c.name].score = max(have[c.name].score, c.score)
                    have[c.name].is_key = have[c.name].is_key or c.is_key
                else:
                    cur.columns.append(c.model_copy())
        for j in s.joins:
            joins.setdefault((j.left, j.right), j)
    ordered = sorted(tables.values(), key=lambda t: (t.bridge, -t.score, t.name))
    return SchemaSlice(question=question, tables=ordered, joins=list(joins.values()))


# ---------------------------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------------------------


class _Col:
    __slots__ = ("description", "is_fk", "is_pk", "name", "type")

    def __init__(self, name: str, type_: str, description: str, is_pk: bool, is_fk: bool) -> None:
        self.name = name
        self.type = type_
        self.description = description
        self.is_pk = is_pk
        self.is_fk = is_fk


class _Table:
    def __init__(self, name: str, description: str, columns: list[_Col]) -> None:
        self.name = name
        self.description = description
        self.columns = columns


class SchemaIndex:
    """BM25 index over table and column documents plus the foreign-key graph."""

    def __init__(self, descriptions: CatalogDescriptions, catalog: SchemaCatalog | None = None):
        self.descriptions = descriptions
        self._tables: dict[str, _Table] = {}
        self._fks: list[tuple[str, str, str, str]] = []  # (table, col, ref_table, ref_col)
        self._build_tables(descriptions, catalog)
        self._table_names = list(self._tables)
        self._table_bm25 = BM25([self._table_doc(t) for t in self._tables.values()])
        self._col_keys: list[tuple[str, str]] = []
        col_docs: list[list[str]] = []
        for t in self._tables.values():
            for c in t.columns:
                self._col_keys.append((t.name, c.name))
                col_docs.append(self._column_doc(t, c))
        self._col_bm25 = BM25(col_docs)
        self._graph: dict[str, set[str]] = {n: set() for n in self._tables}
        for t, _c, rt, _rc in self._fks:
            if t in self._graph and rt in self._graph:
                self._graph[t].add(rt)
                self._graph[rt].add(t)
        # a soft (undeclared) join is still how two tables connect: without it the category name
        # table is not bridged to order_items through products and the slice loses `products`
        for sj in descriptions.soft_joins:
            lt, rt = sj.left.split(".")[0], sj.right.split(".")[0]
            if lt in self._graph and rt in self._graph:
                self._graph[lt].add(rt)
                self._graph[rt].add(lt)

    # -- construction ---------------------------------------------------------------------

    def _build_tables(self, d: CatalogDescriptions, catalog: SchemaCatalog | None) -> None:
        names = list(d.tables) if catalog is None else catalog.table_names
        for name in names:
            td = d.tables.get(name) or d.tables.get(name.lower()) or TableDesc()
            col_names = list(td.columns) if catalog is None else (catalog.columns(name) or [])
            fk_cols = {c for fk in td.foreign_keys for c in fk.columns}
            cols = []
            for cn in col_names:
                cd = td.columns.get(cn, ColumnDesc())
                cols.append(_Col(cn, cd.type, cd.description, cn in td.primary_key, cn in fk_cols))
            self._tables[name] = _Table(name, td.description, cols)
            for fk in td.foreign_keys:
                for c, rc in zip(fk.columns, fk.ref_columns, strict=True):
                    self._fks.append((name, c, fk.ref_table, rc))

    @staticmethod
    def _name_tokens(name: str) -> list[str]:
        return [stem(p) for p in split_identifier(name)]

    def _table_doc(self, t: _Table) -> list[str]:
        doc = self._name_tokens(t.name) * 3 + tokenize(t.description)
        for c in t.columns:
            doc += self._name_tokens(c.name)
        return doc

    def _column_doc(self, t: _Table, c: _Col) -> list[str]:
        return (
            self._name_tokens(c.name) * 3
            + self._name_tokens(t.name)
            + tokenize(c.description)
            + tokenize(c.type)
        )

    # -- introspection --------------------------------------------------------------------

    @property
    def table_names(self) -> list[str]:
        return list(self._tables)

    def key_columns(self, table: str) -> list[str]:
        return [c.name for c in self._tables[table].columns if c.is_pk or c.is_fk]

    def neighbours(self, table: str) -> set[str]:
        return set(self._graph.get(table, ()))

    def foreign_keys(self) -> list[tuple[str, str, str, str]]:
        return list(self._fks)

    def bridge_path(self, a: str, b: str, max_intermediates: int = 2) -> list[str] | None:
        """Shortest FK path ``a ... b`` (inclusive) with at most ``max_intermediates`` between."""
        if a == b:
            return [a]
        seen = {a}
        queue: deque[list[str]] = deque([[a]])
        while queue:
            path = queue.popleft()
            if len(path) - 1 > max_intermediates + 1:
                break
            for n in sorted(self._graph.get(path[-1], ())):
                if n in seen:
                    continue
                if n == b:
                    return [*path, n]
                seen.add(n)
                queue.append([*path, n])
        return None

    # -- scoring --------------------------------------------------------------------------

    def score_tables(self, query: Mapping[str, float]) -> list[tuple[str, float, tuple[str, ...]]]:
        """Table score = own BM25 + half the best column score + quarter of the runner-up."""
        col_scores = self._col_bm25.search(query)
        per_table: dict[str, list[float]] = {n: [] for n in self._tables}
        for (tname, _c), s in zip(self._col_keys, col_scores, strict=True):
            per_table[tname].append(s.score)
        out = []
        for name, s in zip(self._table_names, self._table_bm25.search(query), strict=True):
            top = [*sorted(per_table[name], reverse=True)[:2], 0.0, 0.0]
            total = s.score + 0.5 * top[0] + 0.25 * top[1]
            out.append((name, total, s.matched))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def score_columns(
        self, query: Mapping[str, float]
    ) -> dict[tuple[str, str], tuple[float, tuple[str, ...]]]:
        res = self._col_bm25.search(query)
        return {k: (s.score, s.matched) for k, s in zip(self._col_keys, res, strict=True)}

    def table(self, name: str) -> _Table:
        return self._tables[name]


def _table_text(t: _Table) -> str:
    cols = ", ".join(c.name for c in t.columns)
    return f"table {t.name}: {t.description} columns: {cols}"


def _column_text(t: _Table, c: _Col) -> str:
    return f"column {t.name}.{c.name} ({c.type}) of table {t.name}: {c.description}"


# ---------------------------------------------------------------------------------------------
# Linker
# ---------------------------------------------------------------------------------------------


class LinkerConfig(BaseModel):
    k_tables: int = Field(default=4, ge=1)
    k_columns: int = Field(default=12, ge=1)  # non-key columns kept across the slice
    min_rel_score: float = Field(default=0.2, ge=0.0, le=1.0)  # vs. best table / column
    max_bridges: int = Field(default=2, ge=0)
    max_intermediates: int = Field(default=2, ge=0)
    # ``link_for_prompt`` keeps the whole schema (every table and column, relevance-ordered, with
    # the descriptions) when it has at most this many columns: pruning only pays off on schemas
    # too big for a prompt, and a pruned slice that misses one needed column makes the answer
    # impossible (customer_unique_id, order_status, the sellers table).
    full_schema_max_columns: int = Field(default=150, ge=0)


class SchemaLinker:
    def __init__(
        self,
        index: SchemaIndex,
        config: LinkerConfig | None = None,
        synonyms: Mapping[str, str] | None = None,
        hybrid: SchemaVectorRanker | None = None,
    ) -> None:
        self.index = index
        self.config = config or LinkerConfig()
        self._synonyms = synonyms
        self.hybrid = hybrid  # None: keyword (BM25) only, the default

    @classmethod
    def for_olist(cls, config: LinkerConfig | None = None) -> SchemaLinker:
        return cls(SchemaIndex(CatalogDescriptions.olist()), config)

    def link(self, question: str, config: LinkerConfig | None = None) -> SchemaSlice:
        cfg = config or self.config
        idx = self.index
        query = build_query(question, self._synonyms)
        ranked = [r for r in idx.score_tables(query) if r[1] > 0]
        if self.hybrid is not None:
            ranked = self._fuse_tables(question, ranked)
        if not ranked:
            return SchemaSlice(question=question)
        best = ranked[0][1]
        picked = [r for r in ranked if r[1] >= cfg.min_rel_score * best][: cfg.k_tables]
        scores = {n: s for n, s, _m in picked}
        label = "rrf" if self.hybrid is not None else "bm25"
        reasons = {
            n: f"{label}={s:{'.4f' if self.hybrid is not None else '.2f'}}; "
            f"matched: {', '.join(m[:6]) if m else 'via columns'}"
            for n, s, m in picked
        }

        bridges = self._bridges([n for n, _s, _m in picked], cfg)
        names = [n for n, _s, _m in picked] + [b for b in bridges if b not in scores]

        col_scores = idx.score_columns(query)
        if self.hybrid is not None:
            col_scores = self._fuse_columns(question, col_scores, set(scores))
        cand = [
            (s, k, m) for k, (s, m) in col_scores.items() if k[0] in scores and s > 0
        ]  # bridges contribute keys only
        cand.sort(key=lambda x: (-x[0], x[1]))
        top_col = cand[0][0] if cand else 0.0
        chosen = {
            k: (s, m) for s, k, m in cand[: cfg.k_columns] if s >= cfg.min_rel_score * top_col
        }

        soft = self._soft_join_columns(names)
        tables: list[SliceTable] = []
        for name in names:
            t = idx.table(name)
            is_bridge = name not in scores
            keys = set(idx.key_columns(name)) | soft.get(name, set())
            cols = []
            for c in t.columns:
                got = chosen.get((name, c.name))
                if got is None and c.name not in keys:
                    continue
                cols.append(
                    SliceColumn(
                        name=c.name,
                        type=c.type,
                        description=c.description,
                        score=round(got[0], 3) if got else 0.0,
                        is_key=c.name in keys,
                    )
                )
            if not any(not c.is_key for c in cols) and not is_bridge and not keys:
                # a table picked on its own score with no matching column: show a few columns
                cols = [
                    SliceColumn(name=c.name, type=c.type, description=c.description)
                    for c in t.columns[:3]
                ]
            tables.append(
                SliceTable(
                    name=name,
                    description=t.description,
                    score=round(scores.get(name, 0.0), 3),
                    reason=reasons.get(name, "fk-bridge between selected tables"),
                    columns=cols,
                    bridge=is_bridge,
                )
            )
        return SchemaSlice(question=question, tables=tables, joins=self._joins(names))

    def _fuse_tables(
        self, question: str, ranked: list[tuple[str, float, tuple[str, ...]]]
    ) -> list[tuple[str, float, tuple[str, ...]]]:
        """Reciprocal-rank fusion of the BM25 table ranking and the vector ranking."""
        assert self.hybrid is not None
        idx = self.index
        docs = {n: _table_text(idx.table(n)) for n in idx.table_names}
        vector = self.hybrid.rank("table", docs, question)
        cfg = self.hybrid.config
        fused = reciprocal_rank_fusion(
            [[n for n, _s, _m in ranked], vector],
            k=cfg.rrf_k,
            weights=[cfg.keyword_weight, cfg.vector_weight],
        )
        matched = {n: m for n, _s, m in ranked}
        return [(n, s, matched.get(n, ())) for n, s in fused]

    def _fuse_columns(
        self,
        question: str,
        col_scores: dict[tuple[str, str], tuple[float, tuple[str, ...]]],
        tables: set[str],
    ) -> dict[tuple[str, str], tuple[float, tuple[str, ...]]]:
        assert self.hybrid is not None
        idx = self.index
        docs = {
            f"{t.name}.{c.name}": _column_text(t, c)
            for t in (idx.table(n) for n in idx.table_names)
            for c in t.columns
        }
        keyword = sorted(
            (k for k, (s, _m) in col_scores.items() if s > 0 and k[0] in tables),
            key=lambda k: (-col_scores[k][0], k),
        )
        owner = {
            f"{t.name}.{c.name}": (t.name, c.name)
            for t in map(idx.table, idx.table_names)
            for c in t.columns
        }
        vector = [
            owner[ref]
            for ref in self.hybrid.rank("column", docs, question)
            if owner[ref][0] in tables
        ]
        cfg = self.hybrid.config
        fused = reciprocal_rank_fusion(
            [[f"{t}.{c}" for t, c in keyword], [f"{t}.{c}" for t, c in vector]],
            k=cfg.rrf_k,
            weights=[cfg.keyword_weight, cfg.vector_weight],
        )
        out: dict[tuple[str, str], tuple[float, tuple[str, ...]]] = {}
        for ref, s in fused:
            key = owner[ref]
            out[key] = (s, col_scores.get(key, (0.0, ()))[1])
        return out

    def link_for_prompt(self, *texts: str) -> SchemaSlice:
        """The schema to show a model that must answer all of ``texts`` (a step and its
        objective): the union of their slices, or the whole schema when it is small."""
        texts = tuple(t for t in texts if t and t.strip())
        merged = merge_slices((self.link(t) for t in texts), texts[0] if texts else "")
        idx = self.index
        n_cols = sum(len(idx.table(n).columns) for n in idx.table_names)
        if n_cols > self.config.full_schema_max_columns:
            return merged
        score = {t.name: t.score for t in merged.tables}
        tables = []
        for name in sorted(idx.table_names, key=lambda n: (-score.get(n, 0.0), n)):
            t = idx.table(name)
            keys = set(idx.key_columns(name))
            tables.append(
                SliceTable(
                    name=name,
                    description=t.description,
                    score=score.get(name, 0.0),
                    reason="complete schema",
                    columns=[
                        SliceColumn(
                            name=c.name,
                            type=c.type,
                            description=c.description,
                            is_key=c.name in keys,
                        )
                        for c in t.columns
                    ],
                )
            )
        return SchemaSlice(
            question=merged.question, tables=tables, joins=self._joins(idx.table_names)
        )

    def link_many(self, sub_questions: Sequence[str]) -> list[SchemaSlice]:
        return [self.link(q) for q in sub_questions]

    # -- helpers --------------------------------------------------------------------------

    def _bridges(self, picked: list[str], cfg: LinkerConfig) -> list[str]:
        found: list[str] = []
        for i, a in enumerate(picked):
            for b in picked[i + 1 :]:
                path = self.index.bridge_path(a, b, cfg.max_intermediates)
                if not path:
                    continue
                for mid in path[1:-1]:
                    if mid not in picked and mid not in found and len(found) < cfg.max_bridges:
                        found.append(mid)
        return found

    def _soft_join_columns(self, names: list[str]) -> dict[str, set[str]]:
        present = set(names)
        out: dict[str, set[str]] = {}
        for sj in self.index.descriptions.soft_joins:
            (lt, lc), (rt, rc) = sj.left.split(".", 1), sj.right.split(".", 1)
            if lt in present and rt in present:
                out.setdefault(lt, set()).add(lc)
                out.setdefault(rt, set()).add(rc)
        return out

    def _joins(self, names: list[str]) -> list[JoinHint]:
        present = set(names)
        joins = [
            JoinHint(left=f"{t}.{c}", right=f"{rt}.{rc}")
            for t, c, rt, rc in self.index.foreign_keys()
            if t in present and rt in present
        ]
        for sj in self.index.descriptions.soft_joins:
            lt, rt = sj.left.split(".")[0], sj.right.split(".")[0]
            if lt in present and rt in present:
                joins.append(JoinHint(left=sj.left, right=sj.right, note=sj.note))
        return joins
