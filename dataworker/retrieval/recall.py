"""recall@K over labelled (query -> relevant ids) pairs, for any retriever.

A retriever is `(query, k) -> ids best first`; wrap a keyword or hybrid retriever in a lambda to
compare them on the same labels."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

Retrieve = Callable[[str, int], Sequence[str]]


@dataclass(frozen=True)
class LabelledQuery:
    query: str
    relevant: frozenset[str]

    @classmethod
    def of(cls, query: str, relevant: Sequence[str]) -> LabelledQuery:
        return cls(query, frozenset(relevant))


@dataclass(frozen=True)
class RecallReport:
    k: int
    recall: float  # mean over queries that have at least one relevant id
    hit_rate: float  # share of queries with at least one relevant id in the top k
    per_query: dict[str, float] = field(default_factory=dict)
    n: int = 0


def recall_at_k(retrieve: Retrieve, labelled: Sequence[LabelledQuery], k: int) -> RecallReport:
    if k < 1:
        raise ValueError("k must be positive")
    per: dict[str, float] = {}
    hits = 0
    for item in labelled:
        if not item.relevant:
            continue
        got = set(list(retrieve(item.query, k))[:k])
        found = len(got & item.relevant)
        per[item.query] = found / len(item.relevant)
        hits += found > 0
    n = len(per)
    return RecallReport(
        k=k,
        recall=sum(per.values()) / n if n else 0.0,
        hit_rate=hits / n if n else 0.0,
        per_query=per,
        n=n,
    )


def compare_retrievers(
    retrievers: Mapping[str, Retrieve],
    labelled: Sequence[LabelledQuery],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, dict[int, RecallReport]]:
    """name -> k -> report, e.g. `{"keyword": ..., "hybrid": ...}`."""
    return {name: {k: recall_at_k(r, labelled, k) for k in ks} for name, r in retrievers.items()}


__all__ = ["LabelledQuery", "RecallReport", "Retrieve", "compare_retrievers", "recall_at_k"]
