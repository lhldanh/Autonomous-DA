"""v1 vs v2 schema retrieval comparison (ADA-146): tables for ``docs/schema-retrieval-v2.md``.

    uv run python -m dataworker.text2sql.retrieval_eval            # markdown to stdout
    uv run python -m dataworker.text2sql.retrieval_eval --write-doc docs/schema-retrieval-v2.md

Datasets: the linking fixture (14 Olist questions), the 15 original Olist gold tasks (tuning
set), the 28 gold tasks added later (held out when v2 was first tuned; the recall work in
``docs/schema-retrieval-v2.md`` tuned on them, so they are a tuning set now), a toy retail/HR
schema (6 tables, 15 questions, split ``dev`` / ``heldout``) and two *fresh* sets written before the
recall work and never tuned on: 12 Olist questions and 8 toy questions.
Variants: v1 with its built-in Olist synonyms, v1 without synonyms, v2 with
generic synonyms only, v2 with the Olist synonym table on top.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataworker.text2sql.linking import CatalogDescriptions
from dataworker.text2sql.linking_eval import evaluate_detailed, load_items, macro
from dataworker.text2sql.retrieval_v2 import (
    GENERIC_SYNONYMS,
    OLIST_SYNONYMS,
    Linker,
    load_value_samples,
    make_linker,
)

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
OLIST_VALUES = Path(__file__).parent / "data" / "olist_value_samples.json"
MARK_START = "<!-- retrieval-eval:start -->"
MARK_END = "<!-- retrieval-eval:end -->"


FRESH_OLIST = "linking_cases_fresh.json"
FRESH_TOY = "toy_retail_cases_fresh.json"
TUNING_GOLD_IDS = re.compile(r"^t(0[1-9]|1[0-5])_")  # the original 15 tasks v2 was tuned on


def gold_items(*, held_out: bool) -> list[dict[str, Any]]:
    """Gold tasks split by id: t01..t15 (tuning set) or everything added later (held-out)."""
    items = load_items(ROOT / "benchmarks" / "olist" / "tasks")
    return [i for i in items if bool(TUNING_GOLD_IDS.match(i["id"])) != held_out]


@dataclass
class Dataset:
    name: str
    items: list[dict[str, Any]]
    linkers: dict[str, Linker]


def olist_linkers() -> dict[str, Linker]:
    vs = load_value_samples(OLIST_VALUES)
    return {
        "v1 (olist synonyms)": make_linker("v1"),
        "v1 (no synonyms)": make_linker("v1", synonyms={}),
        "v2 (generic synonyms)": make_linker("v2", synonyms=GENERIC_SYNONYMS, value_samples=vs),
        "v2 (+ olist synonyms)": make_linker(
            "v2", synonyms={**GENERIC_SYNONYMS, **OLIST_SYNONYMS}, value_samples=vs
        ),
    }


def toy_linkers() -> dict[str, Linker]:
    d = CatalogDescriptions.load(FIXTURES / "toy_retail_schema.json")
    vs = load_value_samples(FIXTURES / "toy_retail_values.json")
    return {
        "v1 (olist synonyms)": make_linker("v1", descriptions=d),
        "v1 (no synonyms)": make_linker("v1", descriptions=d, synonyms={}),
        "v2 (generic synonyms)": make_linker("v2", descriptions=d, value_samples=vs),
    }


def datasets(*, include_heldout: bool = True) -> list[Dataset]:
    ol = olist_linkers()
    toy = toy_linkers()
    toy_all = load_items(FIXTURES / "toy_retail_cases.json")
    out = [
        Dataset("olist fixture (14)", load_items(FIXTURES / "linking_cases.json"), ol),
        Dataset("gold (15, tuning set)", gold_items(held_out=False), ol),
        Dataset("toy retail/HR dev (8)", [i for i in toy_all if i["split"] == "dev"], toy),
    ]
    if include_heldout:
        out.insert(2, Dataset("gold t16-t43 (28, tuning set 2)", gold_items(held_out=True), ol))
        out.append(Dataset("fresh olist (12, untouched)", load_items(FIXTURES / FRESH_OLIST), ol))
        out.append(
            Dataset("fresh toy retail/HR (8, untouched)", load_items(FIXTURES / FRESH_TOY), toy)
        )
        out.append(
            Dataset(
                "toy retail/HR held-out (7)", [i for i in toy_all if i["split"] == "heldout"], toy
            )
        )
    return out


def metrics_table(ds: Dataset, k: int = 4) -> str:
    head = (
        "| variant | tbl recall | tbl precision | col recall | col precision "
        "| tables/slice | columns/slice | tokens/slice |\n|---|---|---|---|---|---|---|---|"
    )
    rows = [head]
    for name, linker in ds.linkers.items():
        m = macro(evaluate_detailed(ds.items, linker, k=k))
        rows.append(
            f"| {name} | {m['table_recall']:.2f} | {m['table_precision']:.2f} "
            f"| {m['column_recall']:.2f} | {m['column_precision']:.2f} "
            f"| {m['tables']:.1f} | {m['columns']:.1f} | {m['tokens']:.0f} |"
        )
    return "\n".join(rows)


def failures(ds: Dataset, variant: str, k: int = 4) -> list[str]:
    out = []
    for r in evaluate_detailed(ds.items, ds.linkers[variant], k=k):
        if r["missing_tables"] or r["missing_columns"]:
            out.append(
                f"- `{r['question'][:80]}` missing tables {r['missing_tables'] or '-'}, "
                f"columns {r['missing_columns'] or '-'}; extra tables {r['extra_tables'] or '-'}"
            )
    return out


def report(k: int = 4) -> str:
    parts = [f"All numbers at K={k} (seed tables; v2 adds at most 2 bridge tables like v1).\n"]
    for ds in datasets():
        parts += [f"### {ds.name}\n", metrics_table(ds, k), ""]
    parts.append("#### Remaining v2 misses (generic synonyms variant)\n")
    for ds in datasets():
        variant = "v2 (generic synonyms)"
        fails = failures(ds, variant, k)
        parts.append(f"{ds.name}: " + ("none" if not fails else ""))
        parts += fails
    return "\n".join(parts) + "\n"


def write_doc(path: Path, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    a, b = text.index(MARK_START) + len(MARK_START), text.index(MARK_END)
    path.write_text(text[:a] + "\n" + body + text[b:], encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Schema retrieval v1 vs v2")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--write-doc", type=Path, help="replace the marked block in this markdown")
    args = ap.parse_args(argv)
    body = report(args.k)
    if args.write_doc:
        write_doc(args.write_doc, body)
    else:
        print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
