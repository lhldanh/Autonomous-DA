"""Few-shot example store and similarity selection (ADA-52).

Examples are (question, Spark SQL) pairs in ``data/fewshot_olist.json`` with free ``tags`` and
one ``cluster`` (the SQL pattern family: window, dates, dedupe_fanout, ...). Selection is BM25
over question + tags + referenced tables, takes the top-N by score and keeps at most one
example per cluster, so the prompt shows different patterns instead of three near-duplicates.
Ties break on example id: selection is deterministic.

Anti-leakage rule
-----------------
Examples must NOT be copies of the gold eval tasks (``benchmarks/olist/tasks/*.json``): they
must differ in tables and query shape from every gold ``reference_sql``, otherwise the eval
measures memorisation. ``assert_no_gold_leakage`` normalises SQL (Spark dialect, case and
whitespace insensitive, via sqlglot) and reports any equal pair; it runs in the test suite
whenever a gold directory exists.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.text2sql.text import BM25, tokenize

FEWSHOT_PATH = Path(__file__).parent / "data" / "fewshot_olist.json"
GOLD_DIRS = (Path("benchmarks/olist/tasks"), Path("benchmarks/tasks"))


class FewShotExample(BaseModel):
    id: str
    question: str
    sql: str
    cluster: str
    tags: list[str] = Field(default_factory=list)

    @property
    def tables(self) -> list[str]:
        try:
            return sorted(
                {t.name for t in sqlglot.parse_one(self.sql, read="spark").find_all(exp.Table)}
            )
        except SqlglotError:
            return []

    def render(self) -> str:
        return f"Question: {self.question}\n```sql\n{self.sql}\n```"


def normalize_sql(sql: str) -> str:
    """Canonical Spark text of ``sql`` for equality checks (formatting/case insensitive)."""
    return sqlglot.parse_one(sql, read="spark").sql(dialect="spark", normalize=True)


class FewShotStore:
    def __init__(self, examples: Iterable[FewShotExample]) -> None:
        self.examples = sorted(examples, key=lambda e: e.id)
        ids = [e.id for e in self.examples]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate few-shot example ids")
        docs = [
            tokenize(e.question) + tokenize(" ".join(e.tags)) + tokenize(" ".join(e.tables))
            for e in self.examples
        ]
        self._bm25 = BM25(docs)

    @classmethod
    def load(cls, path: Path | str = FEWSHOT_PATH) -> FewShotStore:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(FewShotExample.model_validate(e) for e in data["examples"])

    def select(self, question: str, n: int = 3, *, min_score: float = 0.0) -> list[FewShotExample]:
        """Top-``n`` most similar examples, at most one per cluster, best first."""
        query = {t: 1.0 for t in tokenize(question)}
        scored = sorted(
            zip(self._bm25.score(query), self.examples, strict=True),
            key=lambda x: (-x[0], x[1].id),
        )
        out: list[FewShotExample] = []
        seen: set[str] = set()
        for score, ex in scored:
            if len(out) >= n:
                break
            if score <= min_score or ex.cluster in seen:
                continue
            seen.add(ex.cluster)
            out.append(ex)
        return out


def gold_reference_sql(directory: Path | str) -> list[tuple[str, str]]:
    """``(task id, reference_sql)`` from a gold task directory of JSON files."""
    out: list[tuple[str, str]] = []
    for f in sorted(Path(directory).glob("*.json")):
        data: Any = json.loads(f.read_text(encoding="utf-8"))
        for item in data if isinstance(data, list) else [data]:
            if isinstance(item, dict) and item.get("reference_sql"):
                out.append((str(item.get("id", f.stem)), item["reference_sql"]))
    return out


def assert_no_gold_leakage(
    examples: Sequence[FewShotExample], gold_dir: Path | str
) -> list[tuple[str, str]]:
    """Return ``(example id, gold task id)`` pairs whose normalised SQL is identical."""
    gold = {}
    for task_id, sql in gold_reference_sql(gold_dir):
        gold.setdefault(normalize_sql(sql), task_id)
    return [(e.id, gold[normalize_sql(e.sql)]) for e in examples if normalize_sql(e.sql) in gold]
