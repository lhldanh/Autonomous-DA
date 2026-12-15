"""Schema-linking quality (ADA-49): recall@K and precision@K on tasks with expected evidence.

Each item needs a ``question`` and ``expected_evidence`` with ``tables`` (names) and ``columns``
(``table.column``, or a bare column name matched in any table). This matches the gold task files
(``benchmarks/olist/tasks/*.json``), so the same function runs on the real gold set::

    python -m dataworker.text2sql.linking_eval --tasks benchmarks/olist/tasks

Definitions, for a slice produced with ``k_tables = K``:

* table recall    = |expected tables in slice| / |expected tables|
* table precision = |expected tables in slice| / |tables in slice|  (FK bridge tables count)
* column recall / precision likewise over ``table.column`` (join keys the linker always adds
  count against column precision, so column precision is intentionally low-ish).

Scores are macro-averaged over items.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dataworker.context.tokens import CharTokenCounter
from dataworker.text2sql.linking import LinkerConfig, SchemaSlice
from dataworker.text2sql.retrieval_v2 import Linker, make_linker

DEFAULT_KS: tuple[int, ...] = (2, 3, 4, 6)


def load_items(path: Path | str, split: str | None = None) -> list[dict[str, Any]]:
    """Load items from a JSON list file, or every ``*.json`` task file in a directory.

    ``split`` keeps only items whose ``"split"`` field equals it (items without one are dropped).
    """
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    items: list[dict[str, Any]] = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        batch = data if isinstance(data, list) else [data]
        items.extend(i for i in batch if isinstance(i, dict) and "expected_evidence" in i)
    if split is not None:
        items = [i for i in items if i.get("split") == split]
    return items


def _expected(item: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    ev = item["expected_evidence"]
    tables = {t.lower() for t in ev.get("tables", [])}
    columns = {c.lower() for c in ev.get("columns", [])}
    tables |= {c.split(".")[0] for c in columns if "." in c}
    return tables, columns


def _col_hit(expected: str, slice_cols: set[str]) -> bool:
    if "." in expected:
        return expected in slice_cols
    return any(c.split(".", 1)[1] == expected for c in slice_cols)


def score_slice(item: Mapping[str, Any], sl: SchemaSlice) -> dict[str, float]:
    exp_tables, exp_cols = _expected(item)
    got_tables = {t.lower() for t in sl.table_names}
    got_cols = {c.lower() for c in sl.column_refs()}
    t_hit = len(exp_tables & got_tables)
    c_hit = sum(1 for c in exp_cols if _col_hit(c, got_cols))
    c_precise = sum(1 for c in got_cols if any(_matches(e, c) for e in exp_cols))
    return {
        "table_recall": t_hit / len(exp_tables) if exp_tables else 1.0,
        "table_precision": t_hit / len(got_tables) if got_tables else 0.0,
        "column_recall": c_hit / len(exp_cols) if exp_cols else 1.0,
        "column_precision": c_precise / len(got_cols) if got_cols else 0.0,
    }


def _matches(expected: str, slice_col: str) -> bool:
    return expected == slice_col if "." in expected else slice_col.split(".", 1)[1] == expected


def evaluate_linking(
    items: Sequence[Mapping[str, Any]],
    *,
    ks: Iterable[int] = DEFAULT_KS,
    k_columns: int = 12,
    linker: Linker | None = None,
) -> dict[int, dict[str, float]]:
    """Macro-averaged recall/precision per K (``k_tables``). Returns ``{K: metrics}``."""
    base = linker or make_linker("v1")
    results: dict[int, dict[str, float]] = {}
    for k in ks:
        cfg = LinkerConfig(k_tables=k, k_columns=k_columns)
        sums: dict[str, float] = {}
        for item in items:
            for name, v in score_slice(item, base.link(item["question"], cfg)).items():
                sums[name] = sums.get(name, 0.0) + v
        n = max(len(items), 1)
        results[k] = {name: round(v / n, 4) for name, v in sums.items()} | {"n": float(len(items))}
    return results


def slice_size(sl: SchemaSlice, counter: CharTokenCounter | None = None) -> dict[str, float]:
    """Size of a slice: tables, columns and the estimated tokens of its rendered DDL."""
    return {
        "tables": float(len(sl.tables)),
        "columns": float(sum(len(t.columns) for t in sl.tables)),
        "tokens": float((counter or CharTokenCounter()).count(sl.render())),
    }


def evaluate_detailed(
    items: Sequence[Mapping[str, Any]],
    linker: Linker,
    *,
    k: int = 4,
    k_columns: int = 12,
) -> list[dict[str, Any]]:
    """Per item: metrics, slice size and what was missed / added (for failure analysis)."""
    cfg = LinkerConfig(k_tables=k, k_columns=k_columns)
    rows: list[dict[str, Any]] = []
    for item in items:
        sl = linker.link(item["question"], cfg)
        exp_tables, exp_cols = _expected(item)
        got_cols = {c.lower() for c in sl.column_refs()}
        got_tables = {t.lower() for t in sl.table_names}
        rows.append(
            {
                "question": item["question"],
                "split": item.get("split"),
                **score_slice(item, sl),
                **slice_size(sl),
                "missing_tables": sorted(exp_tables - got_tables),
                "extra_tables": sorted(got_tables - exp_tables),
                "missing_columns": sorted(c for c in exp_cols if not _col_hit(c, got_cols)),
            }
        )
    return rows


def macro(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Macro-average of the numeric fields of :func:`evaluate_detailed` rows."""
    keys = [k for k, v in rows[0].items() if isinstance(v, float)] if rows else []
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys} | {
        "n": float(len(rows))
    }


def format_table(results: Mapping[int, Mapping[str, float]]) -> str:
    head = f"{'K':>3} {'tbl_recall':>11} {'tbl_prec':>9} {'col_recall':>11} {'col_prec':>9}"
    rows = [head]
    for k, m in sorted(results.items()):
        rows.append(
            f"{k:>3} {m['table_recall']:>11.3f} {m['table_precision']:>9.3f} "
            f"{m['column_recall']:>11.3f} {m['column_precision']:>9.3f}"
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Schema linking recall@K / precision@K")
    ap.add_argument("--tasks", required=True, help="task JSON file or directory of task files")
    ap.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    ap.add_argument("--k-columns", type=int, default=12)
    args = ap.parse_args(argv)
    items = load_items(args.tasks)
    if not items:
        print(f"no items with expected_evidence under {args.tasks}")
        return 2
    results = evaluate_linking(items, ks=args.k, k_columns=args.k_columns)
    print(f"items: {len(items)}")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
