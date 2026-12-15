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

from dataworker.text2sql.linking import LinkerConfig, SchemaLinker, SchemaSlice

DEFAULT_KS: tuple[int, ...] = (2, 3, 4, 6)


def load_items(path: Path | str) -> list[dict[str, Any]]:
    """Load items from a JSON list file, or every ``*.json`` task file in a directory."""
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    items: list[dict[str, Any]] = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        batch = data if isinstance(data, list) else [data]
        items.extend(i for i in batch if isinstance(i, dict) and "expected_evidence" in i)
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
    linker: SchemaLinker | None = None,
) -> dict[int, dict[str, float]]:
    """Macro-averaged recall/precision per K (``k_tables``). Returns ``{K: metrics}``."""
    base = linker or SchemaLinker.for_olist()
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
